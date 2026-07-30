#!/usr/bin/env python
# ====================================================
# Script:  trigger_watcher.py
#
# Purpose: Stage 1 of the event intelligence pipeline: watches
#          03_Recordings\ for new audio/video files and drives them through
#          Stage 2 (transcription, via transcribe.run_whisperx) and Stage 3
#          (summarisation, via summarise.run_summarise).
#
#          Detection and stability-checking run one thread per file, but
#          the actual run_whisperx() call is serialised via
#          TRANSCRIPTION_LOCK — the GPU only has capacity for one
#          transcription at a time. Summarisation is API-bound, not
#          GPU-bound, so it runs after the lock is released.
#
#          ProcessedLog tracks per-file progress via a "status" field —
#          "transcribed" and "pipeline_complete" are the two normal
#          checkpoints, so a restart after a summarisation failure resumes
#          at summarisation only, never re-running the expensive GPU
#          transcription. Two terminal statuses cover content/attempt-cap
#          cases that are not retry-eligible: "no_speech_detected" (the
#          recording had no usable transcript) and
#          "summarise_failed_permanent" (summarisation failed
#          MAX_SUMMARISE_ATTEMPTS times across restarts).
#
#          Usage:
#              python trigger_watcher.py
#
#          Stop with Ctrl+C.
#
# Author:  Dane Tipene
# Last updated: 2026-07-26
# ====================================================

import json
import logging
import time
from pathlib import Path
from threading import Lock, Thread

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from summarise import run_summarise
from transcribe import TranscriptNotProducedError, run_whisperx


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

WATCHED_FOLDER     = Path("03_Recordings")
OUTPUT_FOLDER      = WATCHED_FOLDER / "Completed"
SUMMARY_FOLDER     = Path("05_Summaries")
LOG_FOLDER         = Path("04_Logs")
PROCESSED_LOG_PATH = LOG_FOLDER / ".trigger_log.json"

WATCHED_EXTENSIONS = {".mp4", ".flac", ".mp3", ".wav", ".m4a"}

STABILITY_CHECK_INTERVAL_SECONDS = 2
STABILITY_CHECKS_REQUIRED = 3  # 3 x 2s = 6s of unchanged size before we trust it


# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

LOG_FOLDER.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FOLDER / "trigger.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("trigger_watcher")


# ──────────────────────────────────────────────────────────────────────────────
# Processed-file tracking
# ──────────────────────────────────────────────────────────────────────────────

class ProcessedLog:
    """
    Tracks each file's progress through the pipeline, so restarts and
    duplicate filesystem events resume from the right stage instead of
    re-triggering work that already succeeded — most importantly, never
    re-running the expensive GPU transcription just because a later stage
    failed.

    Statuses tracked per entry, via the "status" field:
      - "transcribed"                 — transcription succeeded;
                                         transcript_path is stored so
                                         summarisation can be retried
                                         without redoing transcription
      - "pipeline_complete"           — summarisation also succeeded;
                                         nothing left to do for this file
      - "no_speech_detected"          — terminal: transcription ran but
                                         produced no usable transcript (a
                                         content issue, not a transient
                                         failure — not retry-eligible)
      - "summarise_failed_permanent"  — terminal: summarisation failed
                                         MAX_SUMMARISE_ATTEMPTS times across
                                         restarts — not retry-eligible

    Persisted to disk as JSON so state survives a script restart.
    """

    MAX_SUMMARISE_ATTEMPTS = 4
    TERMINAL_STATUSES = {"pipeline_complete", "no_speech_detected", "summarise_failed_permanent"}

    def __init__(self, path: Path):
        self._path = path
        self._lock = Lock()
        self._processed: dict[str, dict] = self._load()

    def _load(self) -> dict:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"Could not read processed log, starting fresh: {e}")
        return {}

    def _save(self) -> None:
        self._path.write_text(json.dumps(self._processed, indent=2), encoding="utf-8")

    def is_processed(self, filepath: Path) -> bool:
        # True once this file has reached any terminal state — either
        # success ("pipeline_complete") or a state we've deliberately
        # stopped retrying ("no_speech_detected", "summarise_failed_permanent").
        # A "transcribed"-only entry is NOT terminal — it still needs
        # summarisation, so it must NOT be treated as processed here.
        with self._lock:
            entry = self._processed.get(str(filepath.resolve()))
            return entry is not None and entry.get("status") in self.TERMINAL_STATUSES

    def get_transcript_path(self, filepath: Path) -> str | None:
        # Returns the stored transcript path once transcription has
        # succeeded (status "transcribed" or later), so a restart can skip
        # straight to summarisation. None if transcription hasn't run yet.
        with self._lock:
            entry = self._processed.get(str(filepath.resolve()))
            if entry and entry.get("status") in ("transcribed", "pipeline_complete"):
                return entry.get("transcript_path")
            return None

    def mark_transcribed(self, filepath: Path, transcript_path: str) -> None:
        # Resume checkpoint: written as soon as transcription succeeds,
        # before summarisation is attempted, so a restart never redoes
        # the GPU work — it retries only summarisation.
        with self._lock:
            self._processed[str(filepath.resolve())] = {
                "detected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "size_bytes": filepath.stat().st_size,
                "status": "transcribed",
                "transcript_path": transcript_path,
                "summarise_attempts": 0,
            }
            self._save()

    def mark_summarised(self, filepath: Path) -> None:
        # Advances an existing "transcribed" entry to "pipeline_complete"
        # once summarisation succeeds.
        with self._lock:
            key = str(filepath.resolve())
            if key in self._processed:
                self._processed[key]["status"] = "pipeline_complete"
                self._processed[key]["summarised_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                self._save()

    def mark_no_speech_detected(self, filepath: Path) -> None:
        # Terminal, not retry-eligible: transcription ran to completion but
        # produced no transcript (whisperx_transcribe.py's own behaviour
        # when it detects no speech). This is a content issue with the
        # recording, not a transient failure, so it should never be
        # retried on restart.
        with self._lock:
            self._processed[str(filepath.resolve())] = {
                "detected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": "no_speech_detected",
            }
            self._save()

    def record_summarise_failure(self, filepath: Path) -> bool:
        # Increments the per-file summarisation attempt counter on an
        # existing "transcribed" entry. Once attempts reach
        # MAX_SUMMARISE_ATTEMPTS, the entry moves to the terminal
        # "summarise_failed_permanent" status so future restarts stop
        # retrying it. Returns True if this call pushed the file into that
        # permanent-failure state.
        with self._lock:
            key = str(filepath.resolve())
            entry = self._processed.get(key)
            if entry is None:
                return False
            attempts = entry.get("summarise_attempts", 0) + 1
            entry["summarise_attempts"] = attempts
            entry["last_summarise_attempt_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            if attempts >= self.MAX_SUMMARISE_ATTEMPTS:
                entry["status"] = "summarise_failed_permanent"
                self._save()
                return True
            self._save()
            return False


processed_log = ProcessedLog(PROCESSED_LOG_PATH)


# ──────────────────────────────────────────────────────────────────────────────
# In-progress tracking
# ──────────────────────────────────────────────────────────────────────────────

class InProgressTracker:
    """
    Tracks files currently mid-handoff (stability wait + handle_new_recording)
    in this process only — never persisted.

    ProcessedLog only becomes True once handling has finished, so on_created
    and on_modified firing for the same file can both pass the is_processed()
    check and spawn duplicate threads. This tracker closes that window: a
    thread must claim the file here before starting the stability wait, so
    the second event sees the claim and backs off instead of starting its
    own thread.
    """

    def __init__(self):
        self._lock = Lock()
        self._in_progress: set[str] = set()

    def try_claim(self, filepath: Path) -> bool:
        # Atomically claim filepath. Returns True if this call won the
        # claim, False if another thread already holds it.
        key = str(filepath.resolve())
        with self._lock:
            if key in self._in_progress:
                return False
            self._in_progress.add(key)
            return True

    def release(self, filepath: Path) -> None:
        key = str(filepath.resolve())
        with self._lock:
            self._in_progress.discard(key)


in_progress = InProgressTracker()

# The machine has GPU capacity for exactly one WhisperX subprocess at a
# time. Multiple files can still be detected and stability-checked in
# parallel (see InProgressTracker above) — this lock only serialises the
# actual run_whisperx() call so two stable files never hit the GPU at once.
TRANSCRIPTION_LOCK = Lock()


# ──────────────────────────────────────────────────────────────────────────────
# Stability check
# ──────────────────────────────────────────────────────────────────────────────

def wait_for_stable_file(filepath: Path) -> bool:
    """
    Polls file size until it stops changing, indicating the file has
    finished being written/copied. Returns False if the file disappears
    or becomes unreadable while we're waiting (e.g. a temp/partial file
    that gets cleaned up).
    """
    last_size = -1
    stable_count = 0

    while stable_count < STABILITY_CHECKS_REQUIRED:
        try:
            current_size = filepath.stat().st_size
        except FileNotFoundError:
            logger.warning(f"File vanished while checking stability: {filepath.name}")
            return False

        if current_size == last_size:
            stable_count += 1
        else:
            stable_count = 0
            last_size = current_size

        time.sleep(STABILITY_CHECK_INTERVAL_SECONDS)

    return True


# ──────────────────────────────────────────────────────────────────────────────
# Handoff to Stage 2 (transcription) and Stage 3 (summarisation)
# ──────────────────────────────────────────────────────────────────────────────

def handle_new_recording(filepath: Path) -> None:
    """
    Runs a stable file through transcription then summarisation.

    TRANSCRIPTION_LOCK serialises only the run_whisperx() call — the GPU
    can only run one transcription at a time, even though multiple files
    can reach this point concurrently via separate stability-check
    threads. The lock is released as soon as transcription finishes;
    summarisation is API-bound, not GPU-bound, and must not hold up the
    next file's transcription.

    mark_transcribed() is written immediately after transcription
    succeeds — this is the resume checkpoint a restart uses to skip
    straight back to summarisation without redoing the GPU work.

    TranscriptNotProducedError (no speech detected) is handled separately
    from other failures: it's a content issue with the recording, not a
    transient one, so the file is marked terminal ("no_speech_detected")
    rather than left retry-eligible. Any other exception — not just
    RuntimeError — is caught, logged with the failing file and full
    traceback via the configured logger, and the thread returns cleanly
    instead of letting the exception propagate out unlogged.
    """
    logger.info(f"TRIGGER FIRED — waiting for transcription slot: {filepath.name}")

    with TRANSCRIPTION_LOCK:
        logger.info(f"Transcription slot acquired — starting: {filepath.name}")
        try:
            transcript_path = run_whisperx(audio_file=str(filepath), output_dir=str(OUTPUT_FOLDER))
        except TranscriptNotProducedError as e:
            logger.warning(f"No usable transcript for {filepath.name} — marking no_speech_detected: {e}")
            processed_log.mark_no_speech_detected(filepath)
            return
        except Exception:
            logger.error(f"Transcription failed for {filepath.name} — releasing slot", exc_info=True)
            return
        logger.info(f"Transcription finished — releasing slot: {filepath.name}")
        processed_log.mark_transcribed(filepath, transcript_path)

    logger.info(f"Transcription complete: {filepath.name}")
    _run_summarisation_stage(filepath, transcript_path)


def _run_summarisation_stage(filepath: Path, transcript_path: str) -> None:
    """
    Runs Stage 3 (summarisation) for a file that has already been
    transcribed — whether it just finished transcription in this process,
    or is resuming from a "transcribed" entry left by a previous run.

    Marks the file pipeline_complete on success. On failure — any
    exception, not just RuntimeError, so nothing is silently swallowed —
    the failure is logged with the file and full traceback via the
    configured logger, and record_summarise_failure() increments the
    persisted attempt counter. Below the cap, the entry is left in
    "transcribed" state so the next restart resumes here via
    get_transcript_path() instead of redoing transcription. At the cap
    (ProcessedLog.MAX_SUMMARISE_ATTEMPTS), the entry moves to the terminal
    "summarise_failed_permanent" status and is logged distinctly so it
    reads as a deliberate give-up, not just another transient failure.
    """
    logger.info(f"Summarising: {filepath.name}")
    try:
        run_summarise(transcript_path=transcript_path, output_dir=str(SUMMARY_FOLDER))
    except Exception:
        permanently_failed = processed_log.record_summarise_failure(filepath)
        if permanently_failed:
            logger.error(
                f"Summarisation permanently failed for {filepath.name} after "
                f"{ProcessedLog.MAX_SUMMARISE_ATTEMPTS} attempts — giving up, will not retry",
                exc_info=True,
            )
        else:
            logger.error(f"Summarisation failed for {filepath.name}", exc_info=True)
        return

    logger.info(f"Summarisation complete: {filepath.name}")
    processed_log.mark_summarised(filepath)


# ──────────────────────────────────────────────────────────────────────────────
# Event handler
# ──────────────────────────────────────────────────────────────────────────────

class RecordingHandler(FileSystemEventHandler):
    def on_created(self, event):
        self._maybe_handle(event)

    def on_modified(self, event):
        # Catches files that are created then written to in chunks
        # (common for copies/recordings) — the stability check absorbs
        # any duplicate triggering this causes.
        self._maybe_handle(event)

    def _maybe_handle(self, event):
        if event.is_directory:
            return

        filepath = Path(event.src_path)

        if filepath.suffix.lower() not in WATCHED_EXTENSIONS:
            return

        if processed_log.is_processed(filepath):
            return

        if not in_progress.try_claim(filepath):
            return  # another event (created/modified) is already handling this file

        # Run the stability wait + handoff on a separate thread so we don't
        # block the watchdog event loop while waiting for a large file to
        # finish copying.
        Thread(target=self._process_when_stable, args=(filepath,), daemon=True).start()

    def _process_when_stable(self, filepath: Path):
        try:
            if processed_log.is_processed(filepath):
                return  # another thread got here first, or already complete

            transcript_path = processed_log.get_transcript_path(filepath)
            if transcript_path is not None:
                # Already transcribed on a previous run — resume straight
                # at summarisation, no stability wait and no GPU work.
                logger.info(f"Already transcribed — resuming at summarisation: {filepath.name}")
                _run_summarisation_stage(filepath, transcript_path)
                return

            logger.info(f"New file detected, checking stability: {filepath.name}")
            if wait_for_stable_file(filepath):
                if not processed_log.is_processed(filepath):
                    handle_new_recording(filepath)
            else:
                logger.info(f"Skipped (never stabilised): {filepath.name}")
        finally:
            in_progress.release(filepath)


# ──────────────────────────────────────────────────────────────────────────────
# Startup scan
# ──────────────────────────────────────────────────────────────────────────────

def scan_existing_files():
    """
    Picks up files already sitting in the watched folder when the script
    starts, not just ones that arrive after. Runs the same stability +
    handoff path as live events.
    """
    if not WATCHED_FOLDER.exists():
        logger.error(f"Watched folder does not exist: {WATCHED_FOLDER.resolve()}")
        return

    existing = [
        f for f in WATCHED_FOLDER.iterdir()
        if f.is_file() and f.suffix.lower() in WATCHED_EXTENSIONS
    ]

    if not existing:
        logger.info("No pre-existing recordings found on startup.")
        return

    logger.info(f"Found {len(existing)} existing file(s) on startup — checking each.")
    for filepath in existing:
        if not processed_log.is_processed(filepath) and in_progress.try_claim(filepath):
            Thread(target=RecordingHandler()._process_when_stable, args=(filepath,), daemon=True).start()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    WATCHED_FOLDER.mkdir(exist_ok=True)

    logger.info(f"Watching: {WATCHED_FOLDER.resolve()}")
    logger.info(f"Watched extensions: {sorted(WATCHED_EXTENSIONS)}")

    scan_existing_files()

    event_handler = RecordingHandler()
    observer = Observer()
    observer.schedule(event_handler, str(WATCHED_FOLDER), recursive=False)
    observer.start()

    logger.info("Trigger watcher running. Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down trigger watcher.")
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
