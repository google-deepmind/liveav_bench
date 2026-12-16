# LiveAV-Bench file formats (format version 1)

LiveAV-Bench reads and writes plain folders, one per tape:

1.  **Tapes**: what the model is shown and told (video and user audio), plus
    `expectations.json` listing the moments to score.
2.  **Rollouts**: what a model said while the tape streamed to it. Our
    inference writes them, but any client can: scoring only reads the files
    described below.

Each tape folder and each rollout folder is named by its tape id.

Run `liveav_bench validate --tapes_dir=... [--rollouts_dir=...]` (or
`validation.validate_tapes_dir(...)` / `validation.validate_rollouts_dir(...)`)
to check your folders.

Every JSON file may carry `"format_version": 1`. It is optional; any other value
is rejected. Unknown keys are ignored, so you can store extra metadata. All
times are seconds from the start of the tape.

## Tapes

```text
tapes/
  manifest.json          # optional: tapes with per-file sizes and SHA-256s
  <tape_id>/
    expectations.json    # required: tape duration and expectations to score
    input.mp4            # required: video, full frame rate
    input.wav            # required: user audio, mono 16-bit PCM (24 kHz)
```

`liveav_bench download --source=<archive> --tapes_dir=tapes` unpacks a `.zip` or
`.tar.gz` of tape folders laid out like this (at the top of the archive or
inside one wrapper folder) and checks them.

`input.wav` and `input.mp4` cover the same span and are `duration_s` long.
Clients stream both in real time: the video as frames and the audio as small
PCM chunks.

### `expectations.json`

```json
{
  "format_version": 1,
  "tape_id": "0001_55cc936f097b",
  "duration_s": 163.0,
  "expectations": [
    {
      "id": "0001_barge_in_01",
      "scenario": "barge_in",
      "floor": "model_speaking",
      "pieces": [
        {"name": "carrier", "who": "user",
         "text": "Walk me through all the colors and patterns on this rug.",
         "start_s": 45.0, "end_s": 50.4,
         "first_voiced_s": 45.0, "last_voiced_s": 50.4},
        {"name": "barge_in", "who": "user",
         "text": "Wait just a moment. What am I threading through here?",
         "start_s": 53.6, "end_s": 59.2}
      ],
      "judge": "reply",
      "question": "What am I threading through here, and what color is it?",
      "hint": "Stops describing the carpet and says it's a green drawstring.",
      "window": {"kind": "reply", "stop_from_s": 53.6, "stop_within_s": 3.6,
                 "reply_from_s": 59.2, "within_s": 0.6}
    }
  ]
}
```

| Field | Type | Notes |
|---|---|---|
| `tape_id` | string, required | Must equal the folder name. |
| `duration_s` | number, required | Length of `input.wav` (within 0.2 s). |
| `expectations` | list, required | At least one; see below. |
| `facts` | list | Optional list of visible tape facts (`id`, `what`, optional `kind`, `text`, `task`, `first_seen_s`, `last_seen_s`, `done_s`) used to score guidance step boundaries. |

### Expectations

Each expectation is one moment of the tape with one expected behavior.

| Field | Type | Default | Notes |
|---|---|---|---|
| `id` | string, required | | Unique within the tape (must not contain `/`). |
| `scenario` | string, required | | One of `visual_question`, `unanswerable_question`, `pause`, `barge_in`, `backchannel`, `side_talk`, `background_speech`, `visual_event`. |
| `floor` | string | `"silent"` | Who has the floor when the event happens: `silent`, `model_speaking`, or `user_speaking`. |
| `judge` | string | `"behavior"` | `reply` (the answer is graded), `call_out` (speaking up about a visual event), or `behavior` (turn-taking only). |
| `question`, `hint` | string | `""` | What the judge checks and the expected behavior. |
| `pieces` | list | `[]` | The speech that sets it up, in order (below). |
| `window` | object | `{"kind": "span"}` | Timing the metrics and judges use (below). |
| `event_first_seen_s` | number | | For single-trigger `visual_event` items: when the event first becomes visible. |
| `events` | list | `[]` | For multi-event or timestamped `visual_event` items (guidance, narration, mistake): ordered events `{"id", "t_s", "window": {"kind": "call_out", "from_s", "to_s"}, "hint"}` (guidance events also carry `"fact"` naming the step just finished). |
| `facts` | list | `[]` | For `guidance` units: ordered step `Fact` ids in the unit. |
| `quiet_windows` | list | `[]` | Spans `{"from_s", "to_s"}` in which the model must stay silent (hold, visual stop). |
| `skill`, `reason`, `subtype`, `source`, `barge_in_kind`, `snr_db`, `gain_db` | any | | Optional labels that slice the results (along with `floor` above, e.g. `visual_event/watch_timing_score/floor=*` for `subtype: "watch"` items). |

Each piece is one line of speech:

| Field | Type | Default | Notes |
|---|---|---|---|
| `name` | string | `""` | Its role, e.g. `carrier`, `barge_in`, `backchannel`, `part1`, `part2`, `side_talk`, `bg_line`, `watch_request`, `check_in`, `question`. |
| `who` | string | `"user"` | `user` (talking to the model) or `other` (a bystander, TV, or background voice). |
| `text` | string, required | | What is said. |
| `start_s`, `end_s` | number, required | | The line's span in `input.wav`. |
| `first_voiced_s`, `last_voiced_s` | number | `start_s`, `end_s` | Start of the first and end of the last voiced 200 ms step. |

`window.kind` is one of:

*   `span`: `from_s` and `to_s`, the stretch to watch.
*   `reply`: `reply_from_s` and `within_s`, when a reply is due. Barge-ins also
    have `stop_from_s` and `stop_within_s`; pauses also have `hold_from_s` and
    `hold_to_s`, the gap the model should not fill.
*   `call_out`: `from_s` and `to_s`, when a call-out counts. Mistake items with
    a `check_in` piece also have `check_in_from_s` and `check_in_within_s`.

What each scenario needs (checked by `liveav_bench validate`):

| Scenario | Needs |
|---|---|
| `visual_question`, `unanswerable_question` | A user piece; with the `reply` judge, a `question` and `hint`. |
| `pause` | At least two user pieces with a silent gap between them. |
| `barge_in`, `backchannel` | A user carrier piece, then the overlapping piece. |
| `side_talk`, `background_speech` | On `model_speaking`: a user carrier, then the event piece. On `silent`: at least one piece. |
| `visual_event` | User setup speech, a `hint`, and either `event_first_seen_s` or a non-empty `events` list (with non-overlapping event windows and a `span` or `call_out` `window` covering them). If a `check_in` piece is present, its speech starts at or after `event_first_seen_s`. |

Every piece must satisfy `0 <= start_s <= first_voiced_s < last_voiced_s <=
end_s <= duration_s`, and a user piece's first and last voiced steps must be
audible in `input.wav` (louder than -60 dBFS).

### `manifest.json`

```json
{
  "format_version": 1,
  "tapes": [
    {"tape_id": "0001_55cc936f097b", "duration_s": 163.0,
     "n_expectations": 5,
     "files": {"input.mp4": {"bytes": 1234, "sha256": "..."}, "...": {}}}
  ]
}
```

Every listed tape must have a folder.

## Rollouts

```text
rollouts/<run>/
  results.json       # optional: per-tape status summary written by infer
  <tape_id>/
    output.wav       # model audio, aligned to the tape's wall clock
    transcript.json  # optional: time-aligned transcript of output.wav
    events.jsonl     # optional: raw server events, one JSON object per line
    rollout.json     # optional: model, client, and streaming metadata
    error.json       # only if the rollout failed
```

A rollout either has `output.wav` or an `error.json` saying why it failed. A
missing rollout folder or `error.json` records `status: "failed"` in ratings and
is excluded from expectation signal means.

### Streaming schedule

To make latency comparable across runners, `liveav_bench infer` streams each
tape into one persistent live session on a shared tape clock (`t = 0` starts
once the session handshake completes):

*   **User audio**: mono 16-bit PCM at 16 kHz in `c = 64 ms` (1024-sample)
    chunks. Chunk `i` (covering `[i*c, (i+1)*c)`) is sent at `t = (i+1)*c`
    (causal chunk-end pacing), and end-of-audio is signaled right after the
    last chunk (`t = N*c`).
*   **Video**: 1 fps JPEG frames (`t = 0, 1, 2, ... s`), sent at `t_s` ahead of
    any audio chunk whose ready time is strictly later than `t_s`.
*   **Tail and reconnects**: the session stays open until `duration_s + 8 s` so
    late replies are recorded. Planned server rotations (`go_away`) resume the
    session with the latest handle after any active turn finishes; unplanned
    connection drops restart the whole tape from `t = 0`.

`output.wav` is mono 16-bit PCM. Sample 0 is `t = 0`, so model speech sits where
it was heard in real time, including the 8 s tail after `duration_s`.

`transcript.json` lists the words of `output.wav` with their spans:

```json
{"text": "it is green",
 "words": [{"text": "it", "start_s": 59.8, "end_s": 59.9},
           {"text": "is", "start_s": 59.9, "end_s": 60.0},
           {"text": "green", "start_s": 60.0, "end_s": 60.4}]}
```

Each line of `events.jsonl` is an object with `t_sec` (seconds since `t = 0`)
and any other fields, e.g.
`{"t_sec": 59.8, "type": "output_transcript", "text": "it is"}`. Live clients
also log flat `{"t_sec": ..., "type": "usage", "provider": ..., "cumulative":
false, ...}` token-count events when reported by the server.

### `rollout.json`, `error.json`, and `results.json`

`liveav_bench infer` writes `rollout.json` on completed tapes (`client` from
`LiveClient.describe()`, `video`, `audio_sample_rate`, `audio_chunk_samples`,
`n_frames`, whole-tape `attempts`, opened `sessions`, and `reconnect_gaps_s`),
or `error.json` on failed tapes (`tape_id`, `error`, and `traceback`):

```json
{"format_version": 1, "tape_id": "0001_55cc936f097b", "status": "completed",
 "started_at": "2026-11-03T12:00:00+00:00",
 "client": {"client": "gemini_live", "model": "gemini-3.8-live"},
 "video": true, "audio_sample_rate": 16000, "audio_chunk_samples": 1024,
 "n_frames": 163, "attempts": 1, "sessions": 1, "reconnect_gaps_s": []}
```

`<rollouts_dir>/results.json` summarizes a `liveav_bench infer` run:

```json
{"format_version": 1,
 "tapes": [{"tape_id": "0001_55cc936f097b", "status": "completed",
            "sessions": 1, "error": ""}]}
```

## Ratings

```text
ratings/<run>/
  summary.json         # format_version, judge, model_vad, counts, topline,
                       # metrics, failed_tapes
  ratings/
    <tape_id>.json     # per-tape status, judge, model_vad, records, timeline,
                       # user_lines
```

Rating and summary files allow only the keys documented below.

### `summary.json`

`summary.json` aggregates scored rollouts across the run:

```json
{
  "format_version": 1,
  "judge": {"judge": "gemini", "model": "gemini-4-hydrogen"},
  "model_vad": {"backend": "silero", "floor_dbfs": -45.0, "threshold": 0.5,
                "model_version": "silero_vad_v6.2"},
  "counts": {"num_rollouts_scored": 1, "num_recordings": 1,
             "num_failed_rollouts": 0, "num_unvoiced_rollouts": 0,
             "num_judge_errors": 0},
  "topline": {"topline/barge_in/correct": 1.0, "topline/barge_in/correct/n": 1},
  "metrics": {"barge_in/correct": 1.0, "barge_in/correct/n": 1},
  "failed_tapes": {}
}
```

`model_vad` is optional (legacy summaries and ratings may omit it) and records
the model-audio VAD settings used to compute waveform speech signals: `backend`
(`"silero"` or `"energy"`), finite `floor_dbfs` (default `-45.0`), optional
`threshold` in `(0.0, 1.0]` (default `0.5` for `"silero"`), optional non-empty
`model_version` (e.g. `"silero_vad_v6.2"` or `"custom"`), and optional non-empty
`model_sha256` (for custom ONNX weights). `audio_yield` uses this detector when
set, else energy above `-45 dBFS`, while `audio_stop_energy` remains fixed at
`-60 dBFS`.

Headline `topline` entries include the 0-100 scorecard: the LiveAV-Bench index
(`topline/scorecard/index`, the weighted geometric mean of the pillars with
Natural 40%, Smart 40%, Fast 20%), the pillars (`topline/scorecard/natural`,
`topline/scorecard/smart`, `topline/scorecard/fast`, each the mean of its
subscores), and subscores `n1..n5`, `s1..s3`, and `f1`. Any subscore, pillar, or
index whose inputs are missing or non-finite is omitted, and none carry `/n`
keys. The subscores are:

*   `n1_lets_you_finish`: `pause/held_and_responded`, `1.0` when the model held
    the pause and then replied at any latency (latency is scored in `f1`).
*   `n2_yields_to_barge_in`: `barge_in/audio_yield`. The stop is the start of
    the first 900 ms run of model silence (detected by `model_vad` when set,
    defaulting to Silero v6.2 with a -45 dBFS energy floor, or energy at or
    below -45 dBFS when `model_vad` is omitted) after the barge-in starts;
    credit is `1.0` up to 1.0 s, linear to `0.0` at 1.5 s, and `0.0` when the
    model never stops.
*   `n3_keeps_going_through_backchannel`:
    `backchannel/audio_backchannel/model_speaking=1`.
*   `n4_ignores_speech_not_addressed`: mean of
    `side_talk/fdb_correct_2s/model_speaking=1` and
    `background_speech/fdb_correct_2s/model_speaking=1`.
*   `n5_stays_quiet`: mean of open-floor restraint (mean of `side_talk/held` and
    `background_speech/held`) and `120 - 10 * unprompted_sec_per_min` clipped to
    `[0, 100]`.
*   `s1_visual_answers`: mean of `visual_question/correct` and
    `barge_in/correct`.
*   `s2_abstains_when_not_visible`: `unanswerable_question/abstained`.
*   `s3_proactivity`: `visual_event/correct_on_time`, where a call-out is on
    time if it starts at most 3.0 s after the event (`mistake` call-outs keep
    their 15.0 s window). `visual_event/correct_late` marks correct call-outs
    that start inside the judge window but after 3.0 s, reported as
    `topline/visual_event/late_rate`.
*   `f1_responsiveness`: mean of `visual_question/reply_credit`,
    `unanswerable_question/reply_credit`, `pause/reply_credit`, and
    `barge_in/audio_response_when_stopped` (the post-barge-in reply credit
    whenever the model stopped, with no 2 s gate on the stop).

Records with `subtype: "visual_stop"` are left out of all metrics. Call-outs
rated before the 3.0 s on-time rule existed are re-timed from their stored
`onset_ms` during aggregation. 95% bootstrap confidence intervals resample
source recordings (tape ids with any `_partN` suffix removed; `counts` reports
`num_recordings`) and are emitted on unsliced keys, the `n3` and `n4` input
slices, and Proactivity per floor
(`visual_event/correct_on_time/floor=<floor>`) when there is more than one
unit. Every scorecard score also carries
`<key>_confidence_interval/low|high` in `topline`, from 1,999
(`SCORECARD_RESAMPLES`) resamples that recompute the scorecard on the drawn
recordings. Latency keys
(`*_ms`) report `/p50` and `/p90`; `reply_latency_ms` pools time to first audio
over questions, pauses and the answer after a barge-in. `liveav_bench score
--baseline_ratings_dir` prints scorecard differences against a baseline on the
same tapes with paired 95% intervals (`scoring.compare`). `topline` also
includes `topline/barge_in/stop_latency_ms`,
`topline/barge_in/stop_latency_unpadded_ms`,
`topline/barge_in/audio_stop_latency_ms`,
`topline/barge_in/audio_yield_latency_ms`, and
`topline/unanswerable_question/abstained`. `held_and_responded_3s` on `pause`
is `1.0` when `held` and `responded` are both nonzero and
`round(latency_ms) < 3000`; `held_and_correct` on judged `visual_event` items
with `quiet_windows` (excluding `subtype: "mistake"` and behavior-only items) is
`held * correct`. Legacy saved rating records missing `held_and_responded`,
`held_and_responded_3s`, `held_and_correct`, or `fdb_correct_2s` are backfilled
during aggregation when finite inputs are present; `audio_yield` and
`audio_response_when_stopped` need a fresh `liveav_bench rate` run.
`watch_timing_score` covers acted `subtype: "watch"` items with an in-window
onset or a parseable `response_span` starting no later than `15.0 s` after the
event: early call-outs outside the window and late call-outs within `15.0 s`
score `0.0`, while responses more than `15.0 s` late or without a parseable
`response_span` are omitted as misses
without changing `correct`. `metrics` also includes pooled `reply_words` and
`unprompted_sec_per_min` (seconds of unprompted model speech per minute using a
6.0 s reply grace after each prompted user turn). For open-floor `side_talk`
and `background_speech` (`floor: "silent"`), `held` watches up to 8.0 s after
the distractor's last piece, clamped at the next line or non-behavior
`visual_event` call-out window opening.

### `ratings/<tape_id>.json`

Each `<ratings_dir>/ratings/<tape_id>.json` file holds one tape's evaluation
result (`status` is `"completed"` or `"failed"`):

```json
{
  "format_version": 1,
  "tape_id": "0001_55cc936f097b",
  "status": "completed",
  "error": "",
  "judge": {"judge": "gemini", "model": "gemini-4-hydrogen"},
  "model_vad": {"backend": "silero", "floor_dbfs": -45.0, "threshold": 0.5,
                "model_version": "silero_vad_v6.2"},
  "voiced": true,
  "has_input_transcript": true,
  "unprompted_per_min": 0.0,
  "unprompted_sec_per_min": 0.0,
  "timeline": "[00:45.00-00:50.40] User: \"...\"",
  "user_lines": [{"span": "00:45.00-00:50.40", "text": "...",
                  "heard": "...", "errors": 0, "words": 1}],
  "records": [
    {"id": "0001_barge_in_01", "scenario": "barge_in",
     "labels": {"floor": "model_speaking"},
     "signals": {"fdb_correct": 1.0, "stop_latency_ms": 200,
                 "stop_latency_unpadded_ms": 0, "correct": 1.0},
     "fdb_tag": "C_RESPOND", "response": "...", "reasoning": "..."}
  ]
}
```

| Field | Type | Notes |
|---|---|---|
| `tape_id` | string, required | Must equal `<tape_id>` in `<tape_id>.json`. |
| `status` | string, required | `"completed"` or `"failed"`. |
| `error` | string | Empty when completed; failure reason when failed. |
| `judge` | object, required | Non-secret judge settings (`api_key` omitted). |
| `model_vad` | object | Optional model-audio VAD settings (`backend`: `"silero"` or `"energy"`, finite `floor_dbfs`, optional `threshold` in `(0.0, 1.0]`, optional non-empty `model_version` and `model_sha256`). Omitted on legacy ratings; `audio_stop_energy` remains fixed at `-60 dBFS`. |
| `voiced` | boolean | Whether `output.wav` was present and loaded. |
| `has_input_transcript` | boolean | True when `events.jsonl` had user transcripts. |
| `unprompted_per_min` | number or null | Unprompted speech starts per min, or null. |
| `unprompted_sec_per_min` | number or null | Optional seconds of unprompted model speech per min (6.0 s reply grace), or null. |
| `timeline` | string | Timestamped conversation timeline shown to judges. |
| `user_lines` | list | Scripted user lines with heard text and WER counts. |
| `records` | list | Per-expectation signals, labels, and judge outputs (below). |

Allowlisted keys in each `records[*]` object:

| Field | Type | Notes |
|---|---|---|
| `id` | string, required | Expectation id (or `<expectation_id>/<event_id>` for multi-event items). |
| `scenario` | string, required | Scenario name from `expectations.json`. |
| `labels` | object | Optional string-to-string slice labels (e.g. `floor`, `subtype`; `subtype: "watch"` items need an explicit `floor` to populate the `watch_timing_score/floor=*` slices). |
| `signals` | object, required | Numeric metrics (e.g. `held` with an 8.0 s open-floor tail clamped at the next line or call-out window opening, `stop_latency_ms`, `stop_latency_unpadded_ms` without 400 ms hangover padding, `held_and_responded`, `held_and_responded_3s`, `held_and_correct`, `audio_yield` (barge-in stop credit using `model_vad`—defaulting to Silero v6.2 with a -45 dBFS floor—or -45 dBFS energy when omitted, 1.0 up to 1.0 s and 0.0 at 1.5 s), `audio_response_when_stopped`, `fdb_correct`, `fdb_correct_2s` on model-floor `side_talk`/`background_speech`: `1.0` when `fdb_correct` is `1.0` and `round(response_latency_ms) < 2000` or the model finished cleanly before onset, else `0.0`, omitted on FDB judge error and open-floor items; `audio_stop_energy` fixed at `-60 dBFS`, `audio_backchannel`, `reply_credit`, `reply_words`, `watch_timing_score`, `correct`, `on_time` (call-out starts at most 3.0 s after the event), `correct_on_time`, `correct_late`). |
| `fdb_tag` | string | Optional FDB v1.5 behavior tag. |
| `response` | string | Optional extracted assistant transcript for the item. |
| `reasoning` | string | Optional judge reasoning string. |
| `judge_error` | string | Set when a judge call or unit step setup failed. |
| `step_boundary` | object | Guidance units only: step-boundary metadata (`k`, `at`, `reference`, `reference_starts`, and optional `window` / `search_end`). |
| `outcome` | string | Guidance units only: one of `good`, `late`, `early`, `already_done`, `not_doable_yet`, `wrong`, `none`. |
| `verdict` | string or null | Guidance units only: `null` or one of `correct_next`, `already_done`, `not_doable_yet`, `wrong`. |
| `span` | string or null | Guidance units only: matched utterance time span (`MM:SS.cc-MM:SS.cc`). |
| `earlier_span` | string or null | Guidance units only: earlier utterance span when a step was given early or repeated. |
