#!/usr/bin/env python
# ====================================================
# Script:  transcribe.py
#
# Purpose: Stage 2 of the event intelligence pipeline: transcription.
#          Exposes run_whisperx(audio_file, output_dir), called by
#          handle_new_recording() in trigger_watcher.py once a new
#          recording has stabilised on disk.
#
#          Replaces the old manual R workflow
#          (06_run_transcription_gadget_helper_standard.R +
#          08_transcribe_audio_gpu.R) with a fully automated equivalent.
#          Those R scripts, and whisperx_transcribe.py itself, are not
#          modified — this module only prepares the environment and
#          invokes whisperx_transcribe.py as a subprocess.
#
#          whisperx_transcribe.py names its own output after the sanitised
#          source filename only, which can collide (two source recordings
#          sanitising to the same name would overwrite each other). Since
#          that script isn't modified, run_whisperx() points it at a private
#          staging directory and moves the result into output_dir under a
#          hash-suffixed name that can't collide. It also detects the
#          no-speech case and raises TranscriptNotProducedError for it —
#          whisperx_transcribe.py doesn't handle no-speech audio cleanly;
#          it crashes with an unhandled IndexError inside its own
#          transcribe() call (same exit code as any other crash), but
#          reliably prints "No active speech found in audio" to stdout
#          first, which is what run_whisperx() checks for.
#
#          Usage:
#              from transcribe import run_whisperx
#              run_whisperx(audio_file="03_Recordings/example.wav",
#                            output_dir="03_Recordings/Completed")
#
# Author:  Dane Tipene
# Last updated: 2026-07-26
# ====================================================

import hashlib
import os
import re
import shutil
import stat
import subprocess
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

STAGING_DIR_REMOVE_ATTEMPTS = 3
STAGING_DIR_REMOVE_RETRY_DELAY_SECONDS = 0.3


def _remove_staging_dir(staging_dir: str) -> None:
    """
    Removes staging_dir if it's empty. Folders created inside this
    OneDrive-synced repo pick up the Windows read-only attribute (a benign
    OneDrive/Explorer "customized folder" marker, not real permission
    enforcement) — os.rmdir() refuses to delete a read-only-flagged
    directory even though it's otherwise fully empty and deletable, so the
    attribute is cleared first. This is deterministic, not transient — the
    short retry loop below is a separate safety net for genuine transient
    locks (e.g. brief AV/indexer scans), not a substitute for clearing it.
    os.rmdir() only succeeds on an empty directory, so this never removes
    anything unexpected — if it's not empty, it's silently left behind
    rather than failing the run.
    """
    if not os.path.isdir(staging_dir):
        return
    try:
        os.chmod(staging_dir, stat.S_IWRITE)
    except OSError:
        pass
    for attempt in range(STAGING_DIR_REMOVE_ATTEMPTS):
        try:
            os.rmdir(staging_dir)
            return
        except OSError:
            if attempt < STAGING_DIR_REMOVE_ATTEMPTS - 1:
                time.sleep(STAGING_DIR_REMOVE_RETRY_DELAY_SECONDS)


class TranscriptNotProducedError(RuntimeError):
    """
    Raised when whisperx_transcribe.py exits successfully (code 0) but wrote
    no transcript file — its own behaviour when a recording has no detected
    speech. Distinct from RuntimeError (subprocess/environment failures) so
    callers can flag this as a content issue rather than a transient failure
    that's worth retrying.
    """


# ──────────────────────────────────────────────────────────────────────────────
# Hardcoded transcription parameters (no gadget, no prompts)
# ──────────────────────────────────────────────────────────────────────────────

MODEL_SIZE   = "large-v3"
LANGUAGE     = "en"
MIN_SPEAKERS = 2
MAX_SPEAKERS = 6
SAVE_JSON    = True
SAVE_TXT     = True
SAVE_SRT     = False
SAVE_CSV     = False
LOCAL_RUN    = False


# ──────────────────────────────────────────────────────────────────────────────
# Fixed locations
# ──────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR      = Path(__file__).resolve().parent
GPU_SCRIPT_PATH = SCRIPT_DIR / "whisperx_transcribe.py"

# whisperx-gpu conda environment, set up separately via 07_setup_whisperx_gpu.R
CONDA_ENV_DIR = Path(os.environ["USERPROFILE"]) / "AppData" / "Local" / "r-miniconda" / "envs" / "whisperx-gpu"
CONDA_PYTHON_PATH = CONDA_ENV_DIR / "python.exe"


def run_whisperx(audio_file: str, output_dir: str) -> str:
    """
    Runs whisperx_transcribe.py, unmodified, in the whisperx-gpu conda
    environment via subprocess, with hardcoded transcription parameters.

    whisperx_transcribe.py is pointed at a private staging directory (named
    after a hash of the source filename) instead of output_dir directly, so
    its own sanitised-name-only output can never collide with another
    file's. Once it exits, the result is moved into output_dir under a
    hash-suffixed name and the staging directory is removed.

    Returns the path to the transcript .txt file. Raises
    TranscriptNotProducedError if no speech was detected — whether
    whisperx_transcribe.py exits cleanly with no output file, or crashes
    with an unhandled IndexError inside its own transcribe() call (its
    actual behaviour for no-speech audio; it prints "No active speech
    found in audio" to stdout right before crashing, which is the only
    reliable signal available without modifying that script). Raises
    RuntimeError for any other non-zero exit.
    """
    if not CONDA_PYTHON_PATH.exists():
        raise RuntimeError(
            f"whisperx-gpu conda environment not found at: {CONDA_PYTHON_PATH}\n"
            "Ensure it has been set up via 07_setup_whisperx_gpu.R"
        )

    # The GPU script depends on cuDNN DLLs shipped inside the conda env's
    # Library/bin and bin folders — without these on PATH, torch/whisperx
    # fail to find them on Windows. Mirrors 08_transcribe_audio_gpu.R lines 71-81.
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([
        str(CONDA_ENV_DIR / "Library" / "bin"),
        str(CONDA_ENV_DIR / "bin"),
        env.get("PATH", ""),
    ])

    # whisperx_transcribe.py authenticates to Hugging Face (required for the
    # pyannote speaker-diarization model) via the HF_TOKEN env var — see
    # 08_transcribe_audio_gpu.R, which sets it the same way before the call.
    env["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")

    # safe_name alone can collide (e.g. "JFK Speech" and "JFK_Speech" both
    # sanitise to "JFK_Speech") — file_hash makes the final output name
    # unique regardless of what whisperx_transcribe.py names its own files.
    raw_name    = os.path.splitext(os.path.basename(audio_file))[0]
    safe_name   = re.sub(r'[^\w\-]', '_', raw_name)
    file_hash   = hashlib.md5(os.path.basename(audio_file).encode("utf-8")).hexdigest()[:8]
    unique_name = f"{safe_name}_{file_hash}"
    staging_dir = os.path.join(output_dir, f"_staging_{file_hash}")

    command = [
        str(CONDA_PYTHON_PATH),
        str(GPU_SCRIPT_PATH),
        audio_file,
        staging_dir,
        MODEL_SIZE,
        LANGUAGE,
        str(MIN_SPEAKERS),
        str(MAX_SPEAKERS),
        str(SAVE_JSON).lower(),
        str(SAVE_TXT).lower(),
        str(SAVE_SRT).lower(),
        str(SAVE_CSV).lower(),
        str(LOCAL_RUN).lower(),
    ]

    result = subprocess.run(command, env=env, capture_output=True, text=True)

    if result.returncode != 0:
        # A crash means whisperx_transcribe.py never reached its "save
        # outputs" step, so the staging dir is empty — safe to drop before raising.
        _remove_staging_dir(staging_dir)

        # whisperx_transcribe.py doesn't actually exit cleanly on no-speech
        # audio — it crashes with an unhandled IndexError inside its own
        # transcribe() call, same exit code as any other crash. It does
        # reliably print this line to stdout right before crashing, so it's
        # the only way to distinguish "no speech" from a real failure
        # without modifying that script.
        if "No active speech found in audio" in result.stdout:
            raise TranscriptNotProducedError(
                f"whisperx_transcribe.py found no active speech in {audio_file} "
                f"(crashed after printing the no-speech message; exit code {result.returncode})."
            )
        raise RuntimeError(
            f"whisperx_transcribe.py failed (exit code {result.returncode}) for {audio_file}\n"
            f"--- stdout ---\n{result.stdout}\n"
            f"--- stderr ---\n{result.stderr}"
        )

    print(result.stdout)

    # Move whisperx_transcribe.py's output out of the staging directory and
    # into output_dir under the collision-safe unique_name, then drop the
    # now-empty staging directory.
    os.makedirs(output_dir, exist_ok=True)
    staged_base = os.path.join(staging_dir, "Transcribed-" + safe_name)
    final_base  = os.path.join(output_dir, "Transcribed-" + unique_name)
    for ext in (".json", ".txt"):
        staged_path = staged_base + ext
        if os.path.exists(staged_path):
            shutil.move(staged_path, final_base + ext)
    _remove_staging_dir(staging_dir)

    final_txt = final_base + ".txt"
    if not os.path.exists(final_txt):
        raise TranscriptNotProducedError(
            f"whisperx_transcribe.py exited successfully but produced no transcript "
            f"for {audio_file} — likely no speech detected in the recording."
        )

    return final_txt
