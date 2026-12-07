# clipforge

**Paste a YouTube link, get vertical, captioned clips that are ready to post.**

clipforge transcribes a long video with Whisper (word-level timestamps), asks an LLM to pick the
moments that work as standalone short-form clips, then cuts, reframes to 9:16 around the speaker,
and burns in word-synced captions with ffmpeg.

```bash
clipforge make "https://www.youtube.com/watch?v=..." --clips 5
```

```
.clipforge/<video-id>/
  transcript.json        word-level transcript (cached, re-runs skip Whisper)
  clips.json             what the LLM picked and why
  01-why-your-rag-answers-drift.mp4
  02-the-eval-nobody-runs.mp4
  ...
```

## How it works

```mermaid
flowchart LR
    A[YouTube URL] --> B[yt-dlp<br/>download ≤1080p]
    B --> C[faster-whisper<br/>word timestamps + VAD]
    C --> D[Sentence splitter<br/>punctuation + pauses]
    D --> E[Candidate windows<br/>sentence-aligned, 20–59 s]
    E --> F[LLM ranker<br/>structured output, batched]
    F --> G[Greedy selection<br/>score order, no overlaps]
    G --> H[Face tracking<br/>OpenCV + EMA smoothing]
    H --> I[ffmpeg<br/>crop 9:16, captions, loudnorm]
    I --> J[clips/*.mp4]
```

### Design decisions

| Decision | Why |
|---|---|
| **The LLM picks from candidates, it never writes timestamps** | Models are bad at timecodes and good at judging content. Candidates are pre-cut on sentence boundaries, so every clip starts and ends on a complete thought, and a hallucinated id is simply dropped. |
| **Two windows per start sentence** (shortest that clears the minimum, longest under the max) | Keeps the candidate list linear in transcript length while still offering a tight and a full version of each moment. |
| **Map-reduce selection** | Candidates are scored in batches (`max_candidates_per_call`), then merged with a greedy non-overlap pass. A 3-hour podcast fits any context budget, and batches can run in parallel. |
| **Structured output with Pydantic** | `messages.parse(output_format=Picks)` returns a validated object. No regex over model text. |
| **Provider behind a protocol** | `select.py` depends on `StructuredLLM`, not a vendor SDK. Tests use a fake; swapping models is one class. |
| **EMA-smoothed crop path, piecewise-linear in ffmpeg** | Raw face boxes jitter. Smoothing gives a slow virtual camera pan; the path compiles into one `crop` expression, so there is a single encode pass and no intermediate frames on disk. |
| **Loudness normalised to -14 LUFS** | The level short-form platforms normalise to, so clips don't get turned down. |

## Install

Requires Python 3.11+ and `ffmpeg` on your `PATH`.

```bash
pip install -e ".[dev]"
cp .env.example .env       # add ANTHROPIC_API_KEY
clipforge make "<url>" -n 5 --max-len 45
```

A GPU makes Whisper `large-v3` fast; on CPU set `CLIPFORGE_WHISPER_MODEL=small`.

## Configuration

Every setting lives in [`clipforge/config.py`](clipforge/config.py) and can be overridden with a
`CLIPFORGE_*` environment variable.

| Setting | Default | |
|---|---|---|
| `whisper_model` | `large-v3` | any faster-whisper size |
| `min_clip_seconds` / `max_clip_seconds` | 20 / 59 | candidate window bounds |
| `num_clips` | 5 | clips to render |
| `llm_model` | `claude-opus-5-5` | |
| `crop_smoothing` | 0.85 | higher = steadier camera |
| `caption_words_per_line` | 3 | |

## Project layout

```
clipforge/
  download.py     yt-dlp wrapper
  transcribe.py   faster-whisper, cached JSON transcript
  segment.py      sentences -> candidate windows
  select.py       LLM ranking + non-overlap selection
  llm.py          provider protocol + Anthropic implementation
  reframe.py      face tracking, smoothing, ffmpeg crop expression
  captions.py     ASS captions with active-word highlight
  render.py       ffmpeg command builder
  pipeline.py     end-to-end orchestration
tests/            unit tests (no network, no GPU, no API key)
```

## Roadmap

- [ ] Speaker diarisation, so two-person podcasts can cut between faces
- [ ] Parallel batch scoring and a cheaper model for the first pass
- [ ] B-roll and emoji overlays driven by the transcript
- [ ] Direct upload to YouTube Shorts / Instagram

## License

MIT
