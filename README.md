# LiveAV-Bench

LiveAV-Bench measures live assistants that **watch video and talk at the same
time**. Each tape is a few minutes of real egocentric or screen-share video with
a user talking over it. While the tape streams to the model in real time, it
has to handle barge-ins about something shown, pauses and backchannels, side
talk and background speech, speak up when something visible happens, answer
visual questions, and admit when it cannot see something.

The benchmark reports a 0-100 scorecard alongside detailed metrics across three
pillars:

*   **Natural**: turn-taking under overlap (holding pauses, yielding to
    barge-ins, talking through backchannels, ignoring speech not addressed to
    the model, and staying quiet when nobody talks to it).
*   **Smart**: visual Q&A accuracy, honest "I can't see that" abstention, and
    proactive call-outs that are correct and on time (within 3 s).
*   **Fast**: time to first audio after the user finishes, including the reply
    after a barge-in.

The LiveAV-Bench index is the weighted geometric mean of the pillars (Natural
40%, Smart 40%, Fast 20%).

> **Status:** tapes, validation, download, streaming inference against Gemini
> Live (including Live Interactions), OpenAI Realtime, and Qwen-Omni Realtime,
> rollout transcription, LLM-judged rating, and offline scoring are ready.

```text
liveav_bench download    ->  tapes/              (video, user audio, expectations)
liveav_bench infer       ->  rollouts/my_run/    (output.wav, events, metadata)
liveav_bench transcribe  ->  transcript.json     (optional word-level ASR)
liveav_bench rate        ->  ratings/my_run/     (per-tape verdicts + summary)
liveav_bench score       ->  summary table/JSON  (offline pure-stdlib rescoring)
```

## Installation

```bash
git clone https://github.com/google-deepmind/liveav_bench.git
cd liveav_bench
pip install -e .
```

Python 3.10 or newer. The base package (`download`, `validate`, `score`,
`transcribe --backend=events`, `infer --client=mock`, and `rate --judge=mock`,
which defaults to `--model_vad=energy`) uses only the Python standard library.
To run official Gemini rating (Gemini judging plus Silero v6 ONNX model-audio
VAD):

```bash
pip install -e ".[gemini,vad]"
export GEMINI_API_KEY=...
```

For live Gemini streaming or Gemini transcription without Silero VAD, install
just `pip install -e ".[gemini]"`. To install only the Silero v6 model-audio VAD
extra:

```bash
pip install -e ".[vad]"
```

Note that `silero-vad` pulls `torch` as a transitive dependency. For a
`torch`-free install, install `numpy` and `onnxruntime` directly and set
`LIVEAV_BENCH_SILERO_ONNX=/path/to/silero_vad.onnx` to a Silero v6 ONNX model file
(only the official `silero-vad` 6.2 `silero_vad.onnx` SHA-256 digest counts as
official; other weights are recorded as `custom` and emit a comparability
warning).

For OpenAI Realtime (`--client=openai_realtime`) or Qwen-Omni Realtime
(`--client=qwen_omni`):

```bash
pip install -e ".[realtime]"
export OPENAI_API_KEY=...     # for openai_realtime
export DASHSCOPE_API_KEY=...  # for qwen_omni
```

Video frame extraction requires installing `ffmpeg` separately (not included in
any optional extra). Make sure `ffmpeg` is available on `PATH`, or set
`LIVEAV_BENCH_FFMPEG` to the path of the `ffmpeg` executable.

## Usage

### 1. Download the tapes

```bash
liveav_bench download --source=<URL or path to liveav_bench_tapes.tar.gz> \
  --sha256=<archive checksum>
```

This unpacks one folder per tape into `tapes/` (override with `--tapes_dir`)
and checks each against [FORMATS.md](FORMATS.md).

### 2. Check tapes, rollouts, and ratings

```bash
liveav_bench validate
liveav_bench validate --rollouts_dir=rollouts/my_run
liveav_bench validate --ratings_dir=ratings/my_run
```

Pass `--tapes=<id1,id2>` to check a subset or `--skip_media` to check only
`expectations.json`. Every problem is listed, grouped by tape. Commands exit
with code 2 on [FORMATS.md](FORMATS.md) violations and code 1 on download,
configuration, or path errors.

### 3. Stream tapes to a live model

```bash
liveav_bench infer --rollouts_dir=rollouts/gemini \
  --client=gemini_live --model=gemini-3.8-live
```

Use `--client=gemini_live` for `BidiGenerateContent` models (such as
`gemini-3.8-live` and `gemini-live-1`). For `gemini-live-duplex-1` and other
models served over the Live Interactions WebSocket (also using `GEMINI_API_KEY`
and `liveav_bench[gemini]`), use `--client=gemini_interactions`:

```bash
liveav_bench infer --rollouts_dir=rollouts/gemini_duplex \
  --client=gemini_interactions --model=gemini-live-duplex-1
```

`gemini_interactions` opens an unstored session (`store = false`), keeps
streaming zero-PCM silence across the 8 s tail without `input.audio.stop`, and
gates sub-`-60.0 dBFS` idle output comfort noise.

Each tape streams in real time: user audio in 64 ms chunks at 16 kHz and video
at 1 frame per second, in one live session that stays open for the whole tape
(planned `go_away` rotations resume with a session handle; unexpected drops
restart the tape from `t = 0`). Each rollout folder gets `output.wav` (model
audio on the tape's clock, plus an 8 s tail), `events.jsonl`, and
`rollout.json`, or `error.json` if the tape failed, with a run summary in
`rollouts/gemini/results.json`.

`--no_video` runs an audio-only (blind) baseline, `--num_workers` streams
several tapes at once, and `--skip_existing` keeps completed rollouts built
with the same client and video settings. `--client=mock` runs a silent dry run
without an API key.

### 4. Transcribe rollouts (optional)

```bash
liveav_bench transcribe --rollouts_dir=rollouts/gemini --num_workers=4
```

Generates word-aligned `transcript.json` files for voiced rollouts using
Gemini (`--backend=gemini`, default `--model=gemini-3-flash-preview`). You can
skip this step for turn-based models when `events.jsonl` already records server
`output_transcript` events or when `output.wav` is silent. Continuous
full-duplex runs (`--client=gemini_interactions`) keep `output_transcript`
events in `events.jsonl` for debugging but omit turn-end markers, so `rate` and
`transcribe --backend=events` reject voiced full-duplex rollouts without
`transcript.json`; run `transcribe --backend=gemini` before `rate`. Pass
`--backend=events` to materialize `transcript.json` directly from `events.jsonl`
offline without an API key, or `--skip_existing` to keep valid existing
transcripts.

### 5. Rate rollouts

```bash
liveav_bench rate \
  --tapes_dir=tapes \
  --rollouts_dir=rollouts/gemini \
  --output_dir=ratings/gemini \
  --num_workers=4
```

Scores every expectation with code-timed metrics and an LLM autorater, writing
`ratings/gemini/summary.json` and `ratings/gemini/ratings/<tape_id>.json`, then
prints the summary table.

Official LiveAV-Bench numbers use the default judge settings (`--judge=gemini`,
`--judge_model=gemini-4-hydrogen`, and no custom `--base_url`) and default
model-audio VAD settings (`--model_vad=silero`, `--model_vad_floor_dbfs=-45.0`,
`--model_vad_threshold=0.5`, using `silero_vad.onnx` from `silero-vad` 6.2.x).
Overriding any of these (or setting `LIVEAV_BENCH_SILERO_ONNX` to non-official
weights) emits a warning to `stderr` that the run is not comparable to official
numbers.

Useful flags:

*   `--judge=mock`: deterministic pure-stdlib dry run (no API key required;
    defaults to `--model_vad=energy` so mock runs stay pure stdlib).
*   `--model_vad`: model-audio VAD backend (`silero` or `energy`; defaults to
    `silero` for `--judge=gemini` and `energy` for `--judge=mock`).
*   `--model_vad_floor_dbfs`: RMS energy floor in dBFS for model-audio VAD
    (default: `-45.0`; `audio_stop_energy` remains fixed at `-60.0 dBFS`).
*   `--model_vad_threshold`: speech probability threshold in `(0.0, 1.0]` for
    `--model_vad=silero` (default: `0.5`).
*   `--num_workers` and `--max_judge_concurrency`: control tape and judge RPC
    parallelism (defaults: `1` and `16`).
*   `--skip_existing`: reuse completed per-tape ratings built with matching
    judge and model-VAD settings.
*   `--tapes=<id1,id2>` and `--skip_media`: rate a subset or skip checking tape
    media files.

### 6. Recompute scores offline

```bash
liveav_bench score --ratings_dir=ratings/gemini
liveav_bench score --ratings_dir=ratings/gemini --tapes=<id1,id2> --json
liveav_bench score --ratings_dir=ratings/candidate \
  --baseline_ratings_dir=ratings/baseline
```

Re-aggregates metrics, the 0-100 scorecard, and bootstrap confidence intervals
from saved per-tape ratings using only the Python standard library and zero API
calls. For a single run, `score` takes the judge and model-audio VAD settings
from the selected completed ratings (all selected ratings if none completed).
If these settings differ, use `--tapes` to score each group separately.

### Reading tapes and ratings from Python

```python
from liveav_bench import dataset
from liveav_bench import rating
from liveav_bench.metrics import scoring

for tape in dataset.load_tapes("tapes"):
  print(tape.tape_id, tape.duration_s, tape.video_path, tape.audio_path)
  for e in tape.expectations:
    print(" ", e.id, e.scenario, e.judge, e.from_s, e.to_s)

summary = rating.score_ratings_dir("ratings/gemini")
print(scoring.format_score_table(summary))
```

## Formats

[FORMATS.md](FORMATS.md) describes tape folders (`expectations.json`,
`input.mp4`, `input.wav`), the expectation contract each scenario must follow,
rollout files (`output.wav`, `transcript.json`, `events.jsonl`, `rollout.json`),
and rating files (`summary.json`, `ratings/<tape_id>.json`).

## Running the tests

```bash
pip install -e ".[dev]"
python -m pytest
```

To run the optional Gemini, Realtime, and Silero VAD test suites as well:

```bash
pip install -e ".[dev,gemini,realtime,vad]"
python -m pytest
```

## Citing this work

```
@misc{liveavbench2026,
      title={LiveAV-Bench: Evaluating Full-Duplex Assistants on Live
             Audio-Visual Streams},
      author={{Google DeepMind}},
      year={2026},
}
```

## License and disclaimer

Copyright 2026 Google LLC

All software is licensed under the Apache License, Version 2.0 (Apache 2.0);
you may not use this file except in compliance with the Apache 2.0 license.
You may obtain a copy of the Apache 2.0 license at:
https://www.apache.org/licenses/LICENSE-2.0

All other materials are licensed under the Creative Commons Attribution 4.0
International License (CC-BY). You may obtain a copy of the CC-BY license at:
https://creativecommons.org/licenses/by/4.0/legalcode

Unless required by applicable law or agreed to in writing, all software and
materials distributed here under the Apache 2.0 or CC-BY licenses are
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the licenses for the specific language governing
permissions and limitations under those licenses.

This is not an official Google product.
