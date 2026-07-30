#!/usr/bin/env python
# ====================================================
# Script:  summarise.py
#
# Purpose: Stage 3 of the event intelligence pipeline: summarisation.
#          Exposes run_summarise(transcript_path, output_dir), called once
#          transcribe.py's run_whisperx() has written a transcript to
#          03_Recordings/Completed/. Reads the .txt transcript, calls the
#          Claude API, and writes a NotebookLM-ready markdown summary.
#
#          Usage:
#              from summarise import run_summarise
#              run_summarise(transcript_path="03_Recordings/Completed/Transcribed-example.txt",
#                             output_dir="05_Summaries")
#
# Author:  Dane Tipene
# Last updated: 2026-07-21
# ====================================================

import re
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()


# ──────────────────────────────────────────────────────────────────────────────
# Hardcoded summarisation parameters
# ──────────────────────────────────────────────────────────────────────────────

MODEL             = "claude-sonnet-5"
SUMMARY_FOLDER    = Path("05_Summaries")  # sibling to 03_Recordings and 04_Logs
MAX_CONTINUATIONS = 3  # retries if a response is cut off by hitting max_tokens


# ──────────────────────────────────────────────────────────────────────────────
# System prompt
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a talk and presentation transcription analyst. 
Create detailed, section-based summaries from recorded seminar transcripts 
to feed into NotebookLM for video walkthroughs and podcasts.

INPUT FORMAT
Plain text, one line per segment: [SPEAKER] (start - end): text

CRITICAL CONSTRAINT
Speaker labels are only ~60% accurate. Do NOT trust them blindly. Use
content analysis, topic shifts, and contextual clues to identify true
speaker boundaries.

YOUR TASK
1. Read the full transcription to understand flow and structure
2. Identify natural sections: E.g. MC opening, Speaker 1 presentation, MC
   transition, Speaker 2 presentation, (continue pattern for all speakers)
3. Group content by actual presentation sections (ignore inaccurate
   speaker labels)
4. Create detailed summaries for each section

OUTPUT FORMAT — markdown, matching this exact structure:
## SECTION N — [descriptive title]
### Speaker identification
[which SPEAKER_XX label(s), timing, confidence note]
### Summary
[narrative paragraph]
### Key points
- [bullet per point]
Use ### sub-headings for named sub-topics within a section where the
content warrants it (e.g. a named case study or a named concept).

SUMMARY REQUIREMENTS
- Detailed enough for NotebookLM to generate accurate content (no
  hallucinations)
- Preserve key points, examples, and technical details
- Note topic transitions and context
- Label each section clearly"""


def run_summarise(transcript_path: str, output_dir: str = str(SUMMARY_FOLDER)) -> str:
    """
    Reads the WhisperX transcript at transcript_path, sends it to the Claude
    API for section-based summarisation, and writes the result as markdown
    to output_dir.

    Returns the output file path as a string, since Stage 4 will need it.
    Raises RuntimeError if the transcript is missing/empty or the API call
    fails, so the caller can decide whether to proceed.
    """
    transcript_file = Path(transcript_path)
    if not transcript_file.exists():
        raise RuntimeError(f"Transcript file not found: {transcript_path}")

    transcript_text = transcript_file.read_text(encoding="utf-8").strip()
    if not transcript_text:
        raise RuntimeError(f"Transcript file is empty: {transcript_path}")

    output_folder = Path(output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)

    raw_name = transcript_file.stem
    if raw_name.startswith("Transcribed-"):
        raw_name = raw_name[len("Transcribed-"):]
    # Defensive: sanitise filename to remove special characters that break file paths
    safe_name   = re.sub(r'[^\w\-]', '_', raw_name)
    output_path = output_folder / f"Summary-{safe_name}.md"

    client = anthropic.Anthropic()

    messages      = [{"role": "user", "content": transcript_text}]
    summary_parts = []

    for attempt in range(MAX_CONTINUATIONS + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=20000,
                thinking={"type": "disabled"},
                system=SYSTEM_PROMPT,
                messages=messages,
            )
        except anthropic.APIError as exc:
            raise RuntimeError(f"Claude API call failed for {transcript_path}: {exc}") from exc

        text_block = next((block.text for block in response.content if block.type == "text"), None)
        if not text_block:
            raise RuntimeError(f"Claude API returned no text content for {transcript_path}")

        summary_parts.append(text_block)

        if response.stop_reason != "max_tokens":
            break

        if attempt == MAX_CONTINUATIONS:
            raise RuntimeError(
                f"Summary still truncated after {MAX_CONTINUATIONS} continuations for {transcript_path}"
            )

        print(f"Response truncated (max_tokens) on attempt {attempt + 1}; requesting continuation...")
        messages.append({"role": "assistant", "content": response.content})
        messages.append({
            "role": "user",
            "content": "Continue exactly where you left off. Do not repeat any content already written.",
        })

    summary_text = "".join(summary_parts)
    output_path.write_text(summary_text, encoding="utf-8")

    print(f"Summary written to: {output_path}")
    return str(output_path)
