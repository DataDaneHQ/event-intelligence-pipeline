![Readme_banner](00_Resources/event_intelligence.png)

<br>

## Overview

Taking notes at a seminar, talk, or conference forces a trade-off: you're either half-present and half in your notebook, or you're fully present and you forget most of it within a week. Neither one actually works.

My fix was to record instead of write, then run that recording through a human-in-the-loop chain — my [WhisperX transcription pipeline](https://github.com/DataDaneHQ/whisperx-transcription-pipeline/tree/main), a Claude summarisation prompt, then Gemini Notebook — to listen to again on the commute. Repetition is how it actually sticks.

This project automates everything up to the Gemini Notebook step. Record on my phone, save the file into a watched OneDrive folder, and the rest happens without me touching it again.

MIT Licensed — open for reuse and learning; if this saves you the same rebuild, take it.

**I built an AI-powered automation pipeline that runs the workflow end-to-end, up to the Gemini Notebook handoff:**

- Watches a folder for new recordings and waits until each file is fully written before touching it  
- Transcribes via WhisperX — speaker-labelled, timestamped, GPU-accelerated  
- Summarises via Claude — structured, section-based, Gemini Notebook-ready markdown  
- Resumes from the last completed stage on restart — a failed summarisation never triggers a re-transcription  
- Logs every processed file so nothing runs twice

**The result:** from a voice recording on my phone to a Gemini Notebook-ready markdown summary, unattended. The only manual step left is the Gemini Notebook upload itself — Google doesn't offer a public API for it (only an enterprise-tier one via Google Cloud), and the unofficial workarounds rely on reverse-engineered endpoints that can break without notice. Not something worth automating on top of, at least not yet.

### Table of Contents

- [How It Works](#how-it-works)
- [The Design Decisions](#the-design-decisions)
- [How I Know It Works](#how-i-know-it-works)
- [Known Limitations](#known-limitations)
- [A Real Use Case](#a-real-use-case)
- [Repo Structure](#repo-structure)

---

<br>

## How It Works

**1. Trigger.** A file watcher monitors the recordings folder for five extensions (`.mp4`, `.flac`, `.mp3`, `.wav`, `.m4a`). New and pre-existing files both feed the same logic. Once a file's size stops changing for 6 seconds, it's considered fully written and handed off.

**2. Transcribe.** A wrapper script calls WhisperX (`large-v3`) in a dedicated GPU conda environment as a subprocess, with pyannote diarization assigning speaker labels to each segment. Output filenames are hash-suffixed to guarantee uniqueness — two differently-named files that would otherwise collide can no longer overwrite each other.

**3. Summarise.** The speaker-labelled transcript is sent to the Claude API with a fixed system prompt, producing structured, section-based markdown. If a response is truncated, the pipeline automatically continues from where it left off, up to three times, before failing cleanly rather than writing a partial file.

<details>
<summary>Click to show prompt</summary>
<br>

```  
You are a talk and presentation transcription analyst. Create detailed, 
section-based summaries from recorded seminar transcripts to feed into 
Gemini Notebook for video overviews and podcasts.  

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
- Detailed enough for Gemini Notebook to generate accurate content (no
  hallucinations)
- Preserve key points, examples, and technical details
- Note topic transitions and context
- Label each section clearly  
```

</details>

**4. Log and resume.** A checkpoint log records two states per file — transcribed, and pipeline complete. On restart, a file already transcribed skips straight to summarisation; a file already complete is skipped entirely. Expensive GPU time is never repeated.

<br>

```mermaid
flowchart TD
    A["Recording lands in<br/>03_Recordings\"] --> B{"File size stable<br/>for 6 seconds?"}
    B -->|No| B
    B -->|Yes| C{"GPU transcription<br/>slot free?"}
    C -->|Waiting| C
    C -->|Acquired| D["WhisperX transcription<br/>(large-v3, GPU)"]
    D --> E["Speaker diarization<br/>(pyannote)"]
    E --> F["Release GPU slot"]
    F --> G["Write transcript<br/>(hash-suffixed filename)"]
    G --> H["Checkpoint: transcribed"]
    H --> I["Claude API summarisation"]
    I -->|Truncated| J["Auto-continue<br/>(max 3x)"]
    J --> I
    I -->|Complete| K["Write summary .md<br/>05_Summaries\"]
    K --> L["Checkpoint: pipeline_complete"]

    F -.->|"GPU freed immediately —<br/>next file can start transcribing<br/>while this file summarises"| C

    style A fill:#1a1a1a,stroke:#33C7BA,color:#fff
    style L fill:#1a1a1a,stroke:#C9A84C,color:#fff
    style C fill:#0d2b28,stroke:#33C7BA,color:#fff
```

---

<br>

## The Design Decisions

**Collision-proof staging, not just collision-proof naming.** Two recordings with near-identical names — `recording_01.mp3` and `recording 01.mp3` — sanitise to the exact same filename once spaces and punctuation are stripped. Rather than accept that risk, each file transcribes into a private, hash-named staging directory first, then moves into place under a hash-suffixed filename. Nothing downstream had to change to get uniqueness — it propagates automatically.

**A two-checkpoint log, not a single pass/fail flag.** Splitting "transcribed" from "pipeline complete" means a summarisation failure — an API outage, a bad key — never forces a re-transcription on retry. GPU time is the expensive, slow resource in this pipeline; the log is designed around protecting it.

**Serialise the GPU, not the pipeline.** Multiple recordings can be detected and stability-checked at the same time, each on its own thread — but a lock ensures only one WhisperX transcription runs on the GPU at once, since that's the one resource that can't be shared. The lock releases the moment transcription finishes, so the next file's transcription isn't held up waiting for the current file's summarisation to also finish. 

**A token cap chosen to match the API mode, not just the content.** The Claude API's non-streaming Messages endpoint has a practical ceiling — requests likely to take longer than 10 minutes to generate require switching to the streaming API instead, a shift that would have meant reworking how the summarisation stage handles responses. max_tokens=20000 was set deliberately inside that ceiling, and the auto-continuation logic (retry with "continue exactly where you left off," up to 3 times, on stop_reason == "max_tokens") exists specifically to let long transcripts still get a complete summary without needing the streaming rework — each retry re-sends the full context, so it's a real cost trade-off, just a smaller and more deliberate one than switching API modes mid-project.

---

<br>

## How I Know It Works

Nine scenarios were tested against the pipeline: happy path, invalid API key, resume-without-re-transcription, filename collision, non-standard exception logging, capped retry on persistent failure, no-speech-detected handling, staging-folder cleanup, and concurrent GPU-lock handoff between two files. All nine passed. Two of those — no-speech-detected handling and staging-folder cleanup — exist because live testing surfaced real bugs (a silent crash on silent audio, and a Windows/OneDrive permissions issue blocking cleanup), both root-caused and fixed rather than patched over.

Six of the nine were exercised fully live against real files and real API calls — including the concurrent-lock test, confirmed via timestamped log output: a second file began transcribing while the first was still mid-summarisation. Three were partially stubbed at the transcription-subprocess boundary during one test run (a session-specific certificate issue blocked outbound calls) but were independently reconfirmed live afterwards. Two — the invalid-key and resume scenarios — were verified with the underlying logic exercised for real but the network call itself mocked, since deliberately breaking live credentials mid-session wasn't worth it.

This isn't a formal eval suite — that's the deeper story for Agent 2, alongside the custom MCP server. This is what "I checked it actually works, and I know exactly how well-checked each part is" looks like at this stage.

---

<br>

## Known Limitations

**Long summaries are handled with retries, not the ideal fix.** Claude's API has two ways of sending back a response: all at once when it's finished, or progressively as it's generated (streaming). This pipeline uses the simpler, all-at-once approach — but Anthropic's own guidance is that responses expected to take longer than 10 minutes to generate should use streaming instead, to avoid the connection timing out. Rather than rebuild the summarisation stage around streaming under deadline, I capped the response length and built a retry mechanism: if a summary gets cut off partway through, the pipeline automatically asks Claude to continue exactly where it left off, up to three times, before failing cleanly rather than saving an incomplete file. It works and it's tested — but it's a workaround for the time limit, not the fix Anthropic actually recommends. Migrating to streaming is a known follow-up, not treated as done.
  
---

<br>

## A Real Use Case

Used live at OpenSummit.AI — a multi-speaker recording covering agentic AI use cases across several presenters and topics. The pipeline correctly separated speakers and structured the summary by topic despite the same imperfect diarization labels every recording carries. Recording and transcript from that session aren't included here, out of respect for attendee privacy.

The demo files included in this repo (`03_Recordings`, `04_Logs`, `05_Summaries`, `06_GN_Outputs`) run the pipeline against President Kennedy's [1961 Inaugural Address](https://archive.org/details/JohnF.KennedyInauguralAddress) — public domain, rights-clear, and long enough to show the full pipeline end-to-end on a real, verifiable input, right through to the Gemini Notebook podcast/video overview it was built to feed.

---

<br>

## Repo Structure

```
event-intelligence-pipeline/
├── 00_Resources/
│   └── event_intelligence.png
├── 02_Scripts/
│   ├── trigger_watcher.py
│   ├── transcribe.py
│   ├── whisperx_transcribe.py
│   └── summarise.py
├── 03_Recordings/
│   └── Completed/
├── 04_Logs/
│   ├── .trigger_log.json
│   ├── processed_files_log.csv
│   └── trigger.log
├── 05_Summaries/
└── 06_GN_Outputs/
```

Started manually via `start_watcher.bat` — double-click, and the watcher runs until stopped.

Built for a specific machine — Windows, OneDrive-synced, an RTX 3060 Laptop GPU (6GB) — rather than general-purpose reuse. If you're adapting it for your own hardware, my [GPU Build Guide](https://github.com/DataDaneHQ/whisperx-transcription-pipeline/blob/main/04_Documents/GPU_Build_Guide.md) from the flagship transcription pipeline covers the WhisperX environment this repo assumes.

---

<br>

## License

MIT License — see [LICENSE](LICENSE) for full text. Free to use, modify, and build on; attribution appreciated but not required.

---

<br>

*Built by [Dane Tipene](https://github.com/DataDaneHQ) · Analytics & Automation Engineer*