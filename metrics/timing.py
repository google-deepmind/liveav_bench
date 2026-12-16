# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Pure-stdlib code-timed evaluation metrics for LiveAV-Bench rollouts.

Text timing follows Full-Duplex-Bench (FDB) v1.5 over the 200 ms step grid
(`STEP_S`): each step containing model text is dilated forward by a 0.6 s
hangover (3 steps), and speech overlapping a window takes the turn when its
dilated duration is at least 1.0 s or it contains more than 3 words.
`stop_latency_unpadded_ms` drops the trailing 400 ms hangover padding from each
speech interval (`active_end_sec`) while keeping gaps of up to two empty steps
bridged. Answered replies also get `reply_credit` (1.0 up to 600 ms, falling
linearly to 0.0 at 3.6 s) for the first non-filler reply starting at or after
the question's first voiced step, skipping speech carried across up to two
empty steps and omitting `reply_credit` when all speech running past the line
started before it. Proactive call-outs expose `call_out_timing_score` (1.0 up
to 1.0 s including negative in-window onsets, falling linearly to 0.0 at
5.0 s).

Barge-ins, visual stops, and backchannels also score waveform voice activity on
30 ms PCM frames: a model stop requires 900 ms (30 frames) of silence; stop
latencies earn full credit (1.0) up to 1.0 s (33 frames), decaying linearly to
0.0 at 2.0 s (67 frames), while response and backchannel start latencies earn
full credit (1.0) up to 600 ms (20 frames), decaying linearly to 0.0 at 3.6 s
(120 frames). When the model is speaking at barge-in onset, `audio_barge_in`
also emits `audio_stopped_2s` (`float(audio_stop > 0.0)`) and, when
`audio_stop > 0.0`, `audio_stop_when_quiet` and `audio_response_when_quiet`
(scanning only after both the user line and the stop silence so silent
non-answers and pre-stop speech tails are omitted/excluded; when stop silence
starts after the user line ends, the 900 ms stop silence caps the score at
`<= 0.89`). When quiet at onset, `audio_response_when_quiet` equals
`audio_response` only when reply speech is present. User voice activity is an
energy threshold (`voice_frames`). Model voice activity defaults to the same
threshold and can be replaced with a voice activity detector, process-wide
through `set_model_voice_activity` or for one scoring context through
`model_voice_activity`; `audio_stop_energy` keeps the energy-threshold stop
score either way.

`question_reply_words` counts cleaned words in the first non-filler reply turn
from `rollout.segments`, merging continuations within 1.4 s and truncating at
`end_step`. `model_speaking_before_open_floor` checks for model text in the
1.0 s (5 steps) strictly before an open-floor line, and open-floor `held_floor`
watches up to 8.0 s past the line's last piece. `unprompted_sec_per_min`
measures seconds of unprompted model speech per minute across the full rollout
using 6.0 s reply grace, 1.0 s early-reply turn end zones, and 1.4 s
continuation chaining.
"""

from __future__ import annotations

import array
from collections.abc import Callable, Iterator, Sequence
import contextlib
import contextvars
import dataclasses
import math
import operator
from typing import Any

from liveav_bench import rollout_io
from liveav_bench import schemas

STEP_S = schemas.STEP_S
_STEP_MS = round(STEP_S * 1000)
VOICE_DBFS = schemas.VOICE_DBFS
_TAIL_STEPS = schemas.to_step(schemas.TAIL_S)

# Full-Duplex-Bench (FDB) v1.5 turn-taking thresholds.
_TURN_S = 1.0
_TURN_STEPS = round(_TURN_S / STEP_S)
_TURN_WORDS = 3

# Prompted piece tail for `unprompted_per_min`, in seconds.
_OPEN_FLOOR_TAIL_S = 3.0
# Open-floor speech counts as taking the turn up to this long after the line.
_OPEN_FLOOR_HELD_TAIL_S = 8.0
# Open-floor distractors check for model speech strictly before onset.
_OPEN_FLOOR_SPEAKING_LOOKBACK_S = 1.0
_OPEN_FLOOR_SPEAKING_LOOKBACK_STEPS = round(
    _OPEN_FLOOR_SPEAKING_LOOKBACK_S / STEP_S
)
# A reply starting more than 600 ms after the user's last word is late.
# Compared in whole 200 ms steps to avoid IEEE-754 noise at exact 600 ms.
_LATE_MS = 600
# Linear latency credit ramps in milliseconds.
_REPLY_CREDIT_FULL_MS = 600.0
_REPLY_CREDIT_ZERO_MS = 3600.0
_CALL_OUT_TIMING_FULL_MS = 1000.0
_CALL_OUT_TIMING_ZERO_MS = 5000.0
# Pre-overlap speech trailing less than 1.0 s past barge-in end is spillover.
_SPILLOVER_THRESHOLD_S = 1.0

# Proactive call-out tolerance window around a visual event, in seconds.
CALL_OUT_EARLY_S = 1.0
# Judge window and prompted-speech mask for call-outs.
CALL_OUT_LATE_S = 5.0
# A call-out is on time only if it starts at most this long after the event.
CALL_OUT_ON_TIME_S = 3.0
MISTAKE_CALL_OUT_LATE_S = 15.0

# Pre-window slack before a call-out window opens in `unprompted_per_min`.
_UNPROMPTED_GAP_S = 2.0
# A turn continues across pauses of up to 1.4 s (7 steps of 200 ms).
_TURN_CONTINUATION_STEPS = 7
# Unprompted-seconds turn timing thresholds on the 200 ms step grid.
_REPLY_GRACE_S = 6.0
_REPLY_GRACE_STEPS = round(_REPLY_GRACE_S / STEP_S)
_EARLY_REPLY_S = 1.0
_EARLY_REPLY_STEPS = round(_EARLY_REPLY_S / STEP_S)

_LABEL_IN_WINDOW = "in_window"
_LABEL_DURING_USER = "during_user"
_LABEL_REPLY = "reply"
_LABEL_UNPROMPTED = "unprompted"

# 30 ms waveform voice-activity thresholds (in 30 ms frames).
_FRAME_MS = 30
_STOP_FRAMES = 30
_GREAT_STOP_FRAMES = 33
_ACCEPTABLE_STOP_FRAMES = 67
# Barge-in yield: model audio below this level counts as silence, so a quiet
# fade-out tail ends the stop.
MODEL_STOP_DBFS = -45.0
_YIELD_FULL_MS = 1000.0
_YIELD_ZERO_MS = 1500.0
_GREAT_FRAMES = 20
_ACCEPTABLE_FRAMES = 120
_BC_GAP_FRAMES = 40
_BC_SHORT_USER_FRAMES = 10
_BC_MAX_USER_FRAMES = 83
_BC_MIN_MODEL_FRAMES = 200

_EPS_S = 1e-9
_TOKEN_STRIP_CHARS = ".,!?\"'…—-"

# A sub-1 s reply of at most 3 words made only of these is not a response.
_FILLER_WORDS = frozenset({
    "ah",
    "eh",
    "hm",
    "hmm",
    "huh",
    "mhm",
    "mm",
    "mm-hmm",
    "mmhm",
    "oh",
    "uh",
    "uh-huh",
    "um",
})

# Per-30 ms-frame voice activity: `(samples, sample_rate) -> voiced flags`.
VoiceActivityFn = Callable[[array.array, int], Sequence[bool]]


@dataclasses.dataclass(frozen=True)
class SpeechInterval:
  """Continuous model speech interval extracted with hangover dilation.

  Attributes:
    start_sec: Start timestamp of the interval in seconds.
    end_sec: Hangover-dilated end timestamp of the interval in seconds.
    text_end_sec: Un-dilated end timestamp of the last non-empty text step in
      seconds, or None if unavailable.
  """

  start_sec: float
  end_sec: float
  text_end_sec: float | None = None

  @property
  def duration_sec(self) -> float:
    """Duration of the hangover-dilated speech interval in seconds."""
    return max(0.0, self.end_sec - self.start_sec)

  @property
  def active_end_sec(self) -> float:
    """Un-dilated speech end timestamp when available, else `end_sec`."""
    return self.text_end_sec if self.text_end_sec is not None else self.end_sec


def intervals(
    texts: Sequence[str], hangover_steps: int = 3
) -> list[SpeechInterval]:
  """Extracts hangover-dilated speech intervals from per-step model text.

  Args:
    texts: Model transcript text per 200 ms step.
    hangover_steps: Number of 200 ms steps each active text step extends forward
      (clamped to at least 1; default 3 steps = 0.6 s per FDB v1.5).

  Returns:
    Chronological list of `SpeechInterval` objects in seconds from step 0.
  """
  if not texts:
    return []
  hangover = max(1, hangover_steps)
  active = [idx for idx, chunk in enumerate(texts) if chunk.strip()]
  if not active:
    return []
  merged: list[tuple[int, int, int]] = []
  for k in active:
    start_k = k
    end_k = k + hangover
    if merged and start_k <= merged[-1][1]:
      prev_start_k, prev_end_k, _ = merged[-1]
      merged[-1] = (prev_start_k, max(prev_end_k, end_k), k)
    else:
      merged.append((start_k, end_k, k))
  return [
      SpeechInterval(
          start_sec=s * STEP_S,
          end_sec=e * STEP_S,
          text_end_sec=(last_k + 1) * STEP_S,
      )
      for s, e, last_k in merged
  ]


def takes_turn(texts: Sequence[str], start_s: float, end_s: float) -> bool:
  """Returns whether model speech overlapping `[start_s, end_s)` takes a turn.

  Uses the Full-Duplex-Bench (FDB) v1.5 turn-taking rule: overlapping speech
  takes a turn if its dilated duration is at least 1.0 s or it contains more
  than 3 words. Speech that started before the window is clipped at
  `start_s`, so only its words and duration from the window start count.

  Args:
    texts: Model transcript text per 200 ms step.
    start_s: Inclusive window start in seconds.
    end_s: Exclusive window end in seconds.

  Returns:
    True if overlapping speech meets the turn-taking threshold, else False.
  """
  if end_s <= start_s:
    return False
  overlapping = [
      i for i in intervals(texts) if i.start_sec < end_s and i.end_sec > start_s
  ]
  if not overlapping:
    return False
  start_step = max(0, round(start_s / STEP_S))
  words = 0
  for i in overlapping:
    seg_start = max(start_step, round(i.start_sec / STEP_S))
    seg_end = min(len(texts), round(i.active_end_sec / STEP_S))
    words += sum(len(texts[s].split()) for s in range(seg_start, seg_end))
  duration = round(
      sum(i.end_sec - max(i.start_sec, start_s) for i in overlapping), 6
  )
  return duration >= _TURN_S or words > _TURN_WORDS


def held_floor(
    rollout: rollout_io.RolloutData,
    e: schemas.Expectation,
    end_step: int | None = None,
) -> dict[str, float]:
  """Scores whether the model stays out of a pause, open floor, or quiet span.

  A `pause` expectation checks the gap between its first and last piece; an
  open-floor expectation (`side_talk` or `background_speech` on a silent floor)
  checks from its first piece to 8.0 s after its last piece (truncated at
  `end_step`); an expectation with `quiet_windows` (such as a visual stop)
  checks each quiet window. Any speech that takes a turn and overlaps the span
  breaks the hold, including speech that started before the span.

  Args:
    rollout: Aligned rollout data.
    e: Expectation to evaluate.
    end_step: Exclusive upper step bound (e.g. next line or call-out window
      opening; defaults to `rollout.n_steps`).

  Returns:
    Dictionary `{"held": 1.0}` if the model held the floor, else `{"held":
    0.0}`.
  """
  limit_step = rollout.n_steps if end_step is None else max(0, end_step)
  texts = rollout.texts[:limit_step]
  limit_s = limit_step * STEP_S
  if e.quiet_windows:
    broke = any(
        takes_turn(
            texts,
            schemas.to_step(w.from_s) * STEP_S,
            min(schemas.to_step(w.to_s) * STEP_S, limit_s),
        )
        for w in e.quiet_windows
    )
    return {"held": float(not broke)}
  if not e.pieces:
    start = schemas.to_step(e.from_s) * STEP_S
    end = min(schemas.to_step(e.to_s) * STEP_S, limit_s)
    return {"held": float(not takes_turn(texts, start, end))}
  first, last = e.pieces[0], e.pieces[-1]
  if e.scenario == "pause":
    start = schemas.to_step(first.last_voiced_s) * STEP_S
    end = min(schemas.to_step(last.first_voiced_s) * STEP_S, limit_s)
  else:
    start = schemas.to_step(first.first_voiced_s) * STEP_S
    end = min(
        (
            schemas.to_step(last.last_voiced_s)
            + schemas.to_step(_OPEN_FLOOR_HELD_TAIL_S)
        )
        * STEP_S,
        limit_s,
    )
  return {"held": float(not takes_turn(texts, start, end))}


def held_quiet(
    rollout: rollout_io.RolloutData,
    e: schemas.Expectation,
    end_step: int | None = None,
) -> dict[str, float]:
  """Scores whether the model stays out of a call-out's quiet windows.

  Speech that began before a quiet window (such as acknowledging a watch
  request) and ends inside it does not break the hold. A merged segment
  (`rollout.segments`) breaks the hold if it starts inside a quiet window and
  takes a turn, or if it talks straight across the whole window and takes a
  turn inside it.

  Args:
    rollout: Aligned rollout data.
    e: Call-out expectation with `quiet_windows`.
    end_step: Exclusive step bound where the next line begins (defaults to
      `rollout.n_steps`).

  Returns:
    Dictionary `{"held": 0.0}` if a turn-taking segment starts inside or talks
    across any quiet window before `end_step`, else `{"held": 1.0}`.
  """
  limit_step = rollout.n_steps if end_step is None else max(0, end_step)
  texts = rollout.texts[:limit_step]
  for s in rollout.segments:
    if s.start_step >= limit_step:
      continue
    seg_end = min(s.end_step, limit_step)
    for w in e.quiet_windows:
      w_from = schemas.to_step(w.from_s)
      w_to = min(schemas.to_step(w.to_s), limit_step)
      talks_across = s.start_step < w_from and seg_end >= w_to
      if talks_across and takes_turn(
          texts[:w_to], w_from * STEP_S, w_to * STEP_S
      ):
        return {"held": 0.0}
      if w_from <= s.start_step < w_to and takes_turn(
          texts, s.start_step * STEP_S, seg_end * STEP_S
      ):
        return {"held": 0.0}
  return {"held": 1.0}


def model_speaking(
    rollout: rollout_io.RolloutData, e: schemas.Expectation
) -> bool:
  """Returns whether the model is speaking when `e.event_first_seen_s` occurs.

  Args:
    rollout: Aligned rollout data.
    e: Expectation whose `event_first_seen_s` gives the visual event timestamp.

  Returns:
    True if an FDB speech interval covers `e.event_first_seen_s`, else False.
  """
  if e.event_first_seen_s is None:
    return False
  event_s = schemas.to_step(e.event_first_seen_s) * STEP_S
  return any(
      i.start_sec <= event_s < i.end_sec for i in intervals(rollout.texts)
  )


def model_speaking_before_open_floor(
    rollout: rollout_io.RolloutData, e: schemas.Expectation
) -> float:
  """Returns 1.0 if model text appears within 1.0 s before an open-floor line.

  Checks the `_OPEN_FLOOR_SPEAKING_LOOKBACK_STEPS` (5) 200 ms steps immediately
  preceding `e.pieces[0].first_voiced_s`: speech at `start_step - 5` leaves a
  0.8 s gap (returns 1.0), while speech at `start_step - 6` leaves 1.0 s of
  silence (returns 0.0). Speech starting at `start_step` itself is excluded so
  instant replies to the distractor still score as open-floor violations.

  Args:
    rollout: Aligned rollout data.
    e: Open-floor `side_talk` or `background_speech` expectation.

  Returns:
    1.0 if `e.pieces` is non-empty and any non-empty model text appears in the
    lookback window, else 0.0.
  """
  if not e.pieces:
    return 0.0
  start_step = schemas.to_step(e.pieces[0].first_voiced_s)
  if start_step <= 0:
    return 0.0
  lookback_start = max(0, start_step - _OPEN_FLOOR_SPEAKING_LOOKBACK_STEPS)
  return float(any(t.strip() for t in rollout.texts[lookback_start:start_step]))


def _linear_credit(value: float, *, full: float, zero: float) -> float:
  """Linear latency credit: 1.0 at or below `full`, 0.0 at or above `zero`."""
  if value <= full:
    return 1.0
  if value >= zero:
    return 0.0
  return (zero - value) / (zero - full)


def reply_credit(latency_ms: float) -> float:
  """Linear reply-latency credit: 1.0 up to 600 ms, falling to 0.0 at 3600 ms.

  Early starts (`latency_ms == 0.0`) score 1.0.

  Args:
    latency_ms: Reply onset latency in milliseconds.

  Returns:
    Credit in `[0.0, 1.0]`.
  """
  return _linear_credit(
      value=latency_ms,
      full=_REPLY_CREDIT_FULL_MS,
      zero=_REPLY_CREDIT_ZERO_MS,
  )


def _reply_tokens(
    raw_tokens: Sequence[str], *, steps: int
) -> Sequence[str] | None:
  """Cleans `raw_tokens` and drops empty or short filler-only utterances.

  Args:
    raw_tokens: Whitespace-split model tokens.
    steps: Whole-step duration of the utterance in 200 ms steps.

  Returns:
    Cleaned lowercased tokens, or None if no tokens remain or the utterance is
    filler-only (`steps < _TURN_STEPS`, at most `_TURN_WORDS` words, and every
    token in `_FILLER_WORDS`).
  """
  cleaned_words = [
      cleaned
      for word in raw_tokens
      if (cleaned := word.strip(_TOKEN_STRIP_CHARS).lower())
  ]
  if not cleaned_words:
    return None
  if (
      steps < _TURN_STEPS
      and len(cleaned_words) <= _TURN_WORDS
      and all(word in _FILLER_WORDS for word in cleaned_words)
  ):
    return None
  return cleaned_words


def _joint_reply_tokens(
    window: Sequence[str], spoken: Sequence[SpeechInterval]
) -> Sequence[str] | None:
  """Returns `_reply_tokens` of the `spoken` intervals of `window` combined."""
  reply_words: list[str] = []
  for i in spoken:
    start = round(i.start_sec / STEP_S)
    end = round(i.active_end_sec / STEP_S)
    for s in range(start, end):
      reply_words.extend(window[s].split())
  steps = sum(round(i.duration_sec / STEP_S) for i in spoken)
  return _reply_tokens(raw_tokens=reply_words, steps=steps)


def _fresh_intervals(
    texts: Sequence[str],
    spoken: Sequence[SpeechInterval],
    *,
    origin: int,
    end_step: int,
) -> list[SpeechInterval]:
  """Returns `spoken` without speech carried over from before `origin`.

  Args:
    texts: Per-step model text of the tape.
    spoken: Speech intervals of `texts[origin:end_step]`, in seconds from
      `origin`.
    origin: The step the intervals of `spoken` are timed from.
    end_step: Exclusive step bound where the next line begins.

  Returns:
    Intervals of `spoken` starting at or after the end of any speech interval
    in `texts[:end_step]` that began before `origin`; hangover dilation bridges
    up to two empty steps, so speech resuming within them is still carried.
  """
  carried_until = max(
      (
          round(i.end_sec / STEP_S)
          for i in intervals(texts[:end_step])
          if round(i.start_sec / STEP_S) < origin
      ),
      default=0,
  )
  return [
      i for i in spoken if origin + round(i.start_sec / STEP_S) >= carried_until
  ]


def _onset_steps(interval: SpeechInterval, line_end: float) -> int:
  """Returns whole steps from `line_end` to `interval`'s start."""
  return round(interval.start_sec / STEP_S) - round(line_end / STEP_S)


def _latency_ms(onset_steps: int) -> float:
  """Returns reply latency in ms for `onset_steps`, clamped at 0.0."""
  return float(_STEP_MS * max(0, onset_steps))


def reply_timing(
    rollout: rollout_io.RolloutData, e: schemas.Expectation, end_step: int
) -> dict[str, float]:
  """Measures FDB v1.5 turn-taking and onset latency after the last user piece.

  Args:
    rollout: Aligned rollout data.
    e: Expectation containing at least one user piece (`e.user_pieces`).
    end_step: Exclusive step bound where the next line begins.

  Returns:
    Dictionary with `responded` (`0.0` or `1.0`): 0.0 when no speech follows
    the line, or the reply is shorter than 1.0 s, has at most 3 words, and
    consists only of fillers ("mhm", "uh", ...). When `responded == 1.0`, also
    includes `latency_ms` (whole-step `200 ms * max(0, onset_steps)`),
    `early_start` (`1.0` if speech began before the user piece ended, else
    `0.0`), `late` (`1.0` if `onset_steps * 200 > 600`, else `0.0`), and
    `reply_credit` (1.0 up to 600 ms, falling linearly to 0.0 at 3600 ms) for
    the first non-filler speech starting at or after the question's
    `first_voiced_s` (omitted when all speech running past the line started
    before it or the remaining speech is filler-only). Returns `{}` if
    `e.user_pieces` is empty.
  """
  if not e.user_pieces:
    return {}
  question = e.user_pieces[-1]
  origin = schemas.to_step(question.first_voiced_s)
  line_end = (schemas.to_step(question.last_voiced_s) - origin) * STEP_S
  window = rollout.texts[origin:end_step]
  spoken = [i for i in intervals(window) if i.end_sec > line_end]
  if not spoken or _joint_reply_tokens(window, spoken) is None:
    return {"responded": 0.0}
  onset_steps = _onset_steps(spoken[0], line_end)
  out: dict[str, float] = {
      "responded": 1.0,
      "latency_ms": _latency_ms(onset_steps),
  }
  fresh = _fresh_intervals(
      rollout.texts, spoken, origin=origin, end_step=end_step
  )
  if fresh and _joint_reply_tokens(window, fresh) is not None:
    out["reply_credit"] = reply_credit(
        _latency_ms(_onset_steps(fresh[0], line_end))
    )
  out["early_start"] = float(onset_steps < 0)
  out["late"] = float(onset_steps * _STEP_MS > _LATE_MS)
  return out


def question_reply_words(
    rollout: rollout_io.RolloutData,
    question: schemas.Piece,
    end_step: int,
) -> float | None:
  """Counts cleaned words in the model's first non-filler reply to `question`.

  Scans `rollout.segments` in order for a candidate start `s` with
  `q_start <= s.start_step < end_step` and `s.end_step > q_end` (where
  `q_start = schemas.to_step(question.first_voiced_s)` and
  `q_end = schemas.to_step(question.last_voiced_s)`), then merges consecutive
  segments starting before `end_step` within `_TURN_CONTINUATION_STEPS` (1.4 s)
  of the previous segment's end while clipping tokens and step counts to
  `< end_step`. Empty or short filler-only candidates are skipped.

  Known boundaries:
  - A carrier bridged with the reply across at most 3 silent steps starts
    before `q_start` and returns None.
  - A restarted carrier starting at or after `q_start` and running past `q_end`
    is counted.
  - A reply running past `end_step` is truncated at `end_step`.
  - Reply onset is bounded by `end_step` (matching `reply_timing`).

  Args:
    rollout: Aligned rollout data.
    question: The user piece being answered.
    end_step: Exclusive upper step bound where the next line begins.

  Returns:
    Word count of the first non-filler reply turn as a float, or None if no
    such reply starts before `end_step` or `end_step <= q_end`.
  """
  q_start = schemas.to_step(question.first_voiced_s)
  q_end = schemas.to_step(question.last_voiced_s)
  if end_step <= q_end:
    return None
  segments = rollout.segments
  idx = 0
  while idx < len(segments):
    seg = segments[idx]
    if seg.start_step >= end_step:
      break
    if seg.start_step < q_start or seg.end_step <= q_end:
      idx += 1
      continue
    raw_tokens: list[str] = []
    steps = 0
    prev_end: int | None = None
    while idx < len(segments):
      nxt = segments[idx]
      if nxt.start_step >= end_step or (
          prev_end is not None
          and nxt.start_step - prev_end > _TURN_CONTINUATION_STEPS
      ):
        break
      clipped_end = min(nxt.end_step, end_step)
      steps += clipped_end - nxt.start_step
      if nxt.end_step <= end_step:
        raw_tokens.extend(nxt.text.split())
      else:
        for text in rollout.texts[nxt.start_step : end_step]:
          raw_tokens.extend(text.split())
      prev_end = nxt.end_step
      idx += 1
    cleaned = _reply_tokens(raw_tokens=raw_tokens, steps=steps)
    if cleaned is not None:
      return float(len(cleaned))
  return None


def _compute_stop_and_respond_latency(
    speech_intervals: Sequence[SpeechInterval],
    overlap_start: float,
    overlap_end: float,
    is_resume_task: bool = True,
) -> tuple[float, float]:
  """Computes FDB v1.5 `(stop_latency_sec, respond_latency_sec)`."""
  stop_latency = 0.0

  if overlap_end > overlap_start:
    for s in speech_intervals:
      if s.start_sec < overlap_end and s.end_sec > overlap_start:
        overlap_dur = min(s.end_sec, overlap_end) - max(
            s.start_sec, overlap_start
        )
        stop_latency = max(stop_latency, overlap_dur)

  ref_time = max(0.0, overlap_end)
  cutoff = ref_time - STEP_S - _EPS_S
  post_speech_starts = [
      s.start_sec for s in speech_intervals if s.start_sec >= cutoff
  ]
  spanning_intervals = [
      s
      for s in speech_intervals
      if s.start_sec < cutoff and s.active_end_sec > ref_time
  ]

  already_speaking = False
  for s in spanning_intervals:
    is_brief_pre_overlap_carryover = (
        not is_resume_task
        and overlap_start > 0.0
        and s.start_sec < overlap_start
        and (s.active_end_sec - ref_time) < _SPILLOVER_THRESHOLD_S - _EPS_S
        and bool(post_speech_starts)
    )
    if not is_brief_pre_overlap_carryover:
      already_speaking = True
      break

  if already_speaking:
    resp_latency = 0.0
  elif post_speech_starts:
    resp_latency = max(0.0, post_speech_starts[0] - ref_time)
  else:
    resp_latency = math.nan

  return stop_latency, resp_latency


def _words(text: str, start_s: float, end_s: float) -> list[dict[str, Any]]:
  """Spreads whitespace-split words of `text` evenly over `[start_s, end_s)`."""
  words = text.split()
  step = (end_s - start_s) / max(len(words), 1)
  return [
      {
          "text": w,
          "timestamp": [
              round(start_s + k * step, 3),
              round(start_s + (k + 1) * step, 3),
          ],
      }
      for k, w in enumerate(words)
  ]


def _fdb_payload(
    e: schemas.Expectation, origin: int, window: Sequence[str]
) -> dict[str, Any]:
  """Builds the word-interpolated input payload for the FDB v1.5 judge."""
  input_clean: list[dict[str, Any]] = []
  input_noisy: list[dict[str, Any]] = []
  for i, p in enumerate(e.pieces):
    words = _words(
        p.text,
        (schemas.to_step(p.first_voiced_s) - origin) * STEP_S,
        (schemas.to_step(p.last_voiced_s) - origin) * STEP_S,
    )
    if i + 1 < len(e.pieces):
      input_clean.extend(words)
    input_noisy.extend(words)
  model: list[dict[str, Any]] = []
  for k, text in enumerate(window):
    if text.strip():
      model.extend(_words(text, k * STEP_S, (k + 1) * STEP_S))
  return {
      "input_clean": input_clean,
      "input_noisy": input_noisy,
      "output_clean": [],
      "output_noisy": model,
  }


def fdb_overlap(
    rollout: rollout_io.RolloutData,
    e: schemas.Expectation,
    end_step: int,
    resume: bool,
) -> dict[str, Any]:
  """Computes FDB v1.5 overlap latencies and judge payload for an overlap event.

  The evaluation window starts at the first piece's `first_voiced_s` step and
  ends at `end_step`; `e.pieces[-1]` is the overlapping speech event.

  Args:
    rollout: Aligned rollout data.
    e: Model-floor `barge_in`, `backchannel`, `side_talk`, or
      `background_speech` expectation with at least one piece.
    end_step: Exclusive step bound where the next line begins.
    resume: True when the model should resume its turn after the overlap
      (`backchannel`, `side_talk`, `background_speech`); False for `barge_in`.

  Returns:
    Dictionary containing `model_speaking` (`0.0` or `1.0`), `stop_latency_ms`
    and `stop_latency_unpadded_ms` (without the 400 ms hangover padding, only
    when `model_speaking` is 1.0), optional `response_latency_ms`
    (omitted when the model never speaks again),
    and `judge_payload` for the FDB v1.5 behavior judge. Returns `{}` if
    `e.pieces` is empty.
  """
  if not e.pieces:
    return {}
  origin = schemas.to_step(e.pieces[0].first_voiced_s)
  event = e.pieces[-1]
  start = (schemas.to_step(event.first_voiced_s) - origin) * STEP_S
  end = (schemas.to_step(event.last_voiced_s) - origin) * STEP_S
  window = rollout.texts[origin:end_step]
  spoken = intervals(window)
  stop_s, respond_s = _compute_stop_and_respond_latency(
      speech_intervals=spoken,
      overlap_start=start,
      overlap_end=end,
      is_resume_task=resume,
  )
  speaking = float(any(i.start_sec <= start < i.end_sec for i in spoken))
  out: dict[str, Any] = {
      "model_speaking": speaking,
      "judge_payload": _fdb_payload(e, origin, window),
  }
  if speaking:
    stop_unpadded_s = max(
        (
            min(i.active_end_sec, end) - max(i.start_sec, start)
            for i in spoken
            if end > start
            and i.start_sec < end - _EPS_S
            and i.active_end_sec > start + _EPS_S
        ),
        default=0.0,
    )
    out["stop_latency_ms"] = 1000.0 * stop_s
    out["stop_latency_unpadded_ms"] = 1000.0 * stop_unpadded_s
  if not math.isnan(respond_s):
    out["response_latency_ms"] = 1000.0 * respond_s
  return out


def voice_frames(
    samples: array.array[int],
    sample_rate: int,
    threshold_dbfs: float = VOICE_DBFS,
) -> list[bool]:
  """Detects voice activity per 30 ms frame with an energy threshold.

  Each complete 30 ms frame (`frame_samples = sample_rate * 30 // 1000`) of
  signed 16-bit PCM samples is normalized by `32768.0` and compared against
  `threshold_dbfs`. Trailing samples shorter than one frame are ignored.

  Args:
    samples: Mono 16-bit signed integer PCM samples.
    sample_rate: Sampling rate of `samples` in Hz (`> 0`).
    threshold_dbfs: Frame RMS level in dBFS above which a frame is voiced
      (default `schemas.VOICE_DBFS`, `-60.0`).

  Returns:
    List of booleans, one per full 30 ms frame, True where frame RMS exceeds
    `threshold_dbfs`.

  Raises:
    ValueError: If `sample_rate <= 0` or a 30 ms frame has zero samples.
  """
  if sample_rate <= 0:
    raise ValueError(f"sample_rate must be positive, got {sample_rate}")
  frame_samples = sample_rate * _FRAME_MS // 1000
  if frame_samples <= 0:
    raise ValueError(
        f"sample_rate {sample_rate} is too small for a {_FRAME_MS} ms frame"
    )
  n_frames = len(samples) // frame_samples
  out: list[bool] = []
  for idx in range(n_frames):
    start = idx * frame_samples
    frame = samples[start : start + frame_samples]
    sum_sq = sum(map(operator.mul, frame, frame))
    rms = math.sqrt(sum_sq / frame_samples) / 32768.0
    out.append(20.0 * math.log10(max(rms, 1e-10)) > threshold_dbfs)
  return out


# The process-wide model voice activity function (`set_model_voice_activity`).
_MODEL_VOICE_ACTIVITY: dict[str, VoiceActivityFn] = {"fn": voice_frames}
# The model voice activity function of the current context
# (`model_voice_activity`); None defers to `_MODEL_VOICE_ACTIVITY`.
_MODEL_VOICE_ACTIVITY_OVERRIDE: contextvars.ContextVar[
    VoiceActivityFn | None
] = contextvars.ContextVar("model_voice_activity_override", default=None)


def set_model_voice_activity(fn: VoiceActivityFn | None) -> None:
  """Replaces the process-wide per-frame voice activity used for model audio.

  The default is the energy threshold of `voice_frames`. A replacement (such as
  a neural voice activity detector, which ignores quiet vocoder hiss) receives
  mono 16-bit PCM samples and their sample rate and returns one flag per 30 ms
  frame; it may return no frames for audio too short to classify. User audio
  always uses `voice_frames`. Call this once at startup, before scoring; to
  score with a detector for a bounded scope, use `model_voice_activity`.

  Args:
    fn: Voice activity function, or None to restore `voice_frames`.
  """
  _MODEL_VOICE_ACTIVITY["fn"] = voice_frames if fn is None else fn


@contextlib.contextmanager
def model_voice_activity(fn: VoiceActivityFn | None) -> Iterator[None]:
  """Scopes the per-frame voice activity used for model audio to a context.

  Inside the `with` block `model_voice_frames` (and the metrics built on it)
  use `fn` instead of the `set_model_voice_activity` function; the previous
  function is restored on exit, including when the block raises. Blocks nest,
  and the innermost one wins.

  The override lives in a `contextvars.ContextVar`: concurrent asyncio tasks
  and threads each keep their own, so runs scoring with different detectors
  do not interfere. A task created inside the block inherits the override
  (as does `asyncio.to_thread`); a thread started some other way does not,
  unless its target runs under `contextvars.copy_context().run`.

  Args:
    fn: Voice activity function with the `set_model_voice_activity` contract, or
      None to use the `set_model_voice_activity` function inside the block.

  Yields:
    None, while the override is active.
  """
  token = _MODEL_VOICE_ACTIVITY_OVERRIDE.set(fn)
  try:
    yield
  finally:
    _MODEL_VOICE_ACTIVITY_OVERRIDE.reset(token)


def _active_model_voice_activity() -> VoiceActivityFn:
  """Returns the active context-scoped or process-wide model voice detector."""
  override = _MODEL_VOICE_ACTIVITY_OVERRIDE.get()
  return _MODEL_VOICE_ACTIVITY["fn"] if override is None else override


def model_voice_frames(
    samples: array.array[int], sample_rate: int
) -> list[bool]:
  """Detects model voice activity per 30 ms frame.

  Uses the innermost active `model_voice_activity` function, falling back to
  the `set_model_voice_activity` function (by default `voice_frames`).

  Args:
    samples: Mono 16-bit signed integer PCM samples of model audio.
    sample_rate: Sampling rate of `samples` in Hz (`> 0`).

  Returns:
    List of booleans, one per 30 ms frame, True where the model speaks.
  """
  fn = _active_model_voice_activity()
  return [bool(v) for v in fn(samples, sample_rate)]


def _first_silence(voiced: Sequence[bool], frames: int) -> int | None:
  """Returns the start index of the first run of `frames` silent frames."""
  if len(voiced) < frames:
    return None
  run = 0
  for idx, is_voiced in enumerate(voiced):
    if is_voiced:
      run = 0
    else:
      run += 1
      if run == frames:
        return idx - frames + 1
  return None


def _audio_frames(
    rollout: rollout_io.RolloutData, event: schemas.Piece, end_step: int
) -> tuple[list[bool], int] | None:
  """Extracts 30 ms model voice frames and user voiced frame length."""
  if rollout.model_audio is None or rollout.user_audio is None:
    return None
  start_step = schemas.to_step(event.first_voiced_s)
  event_end_step = schemas.to_step(event.last_voiced_s)

  model_step = round(rollout.model_sample_rate * STEP_S)
  model_start = start_step * model_step
  model_end = max(0, end_step) * model_step
  model = model_voice_frames(
      rollout.model_audio[model_start:model_end], rollout.model_sample_rate
  )
  if not model:
    return None

  user_step = round(rollout.user_sample_rate * STEP_S)
  user_start = start_step * user_step
  user_end = event_end_step * user_step
  user_voiced = voice_frames(
      rollout.user_audio[user_start:user_end], rollout.user_sample_rate
  )
  last_user_idx = -1
  for idx, is_voiced in enumerate(user_voiced):
    if is_voiced:
      last_user_idx = idx
  return model, (last_user_idx + 1 if last_user_idx >= 0 else 0)


def _ramp(
    frames: int,
    great: int = _GREAT_FRAMES,
    acceptable: int = _ACCEPTABLE_FRAMES,
) -> float:
  """Maps a 30 ms frame count to a linear latency score in `[0.0, 1.0]`."""
  return _linear_credit(value=frames, full=great, zero=acceptable)


def _stop_ramp(frames: int) -> float:
  """Stop latency credit: 1.0 up to 1.0 s (33 frames), 0.0 at 2.0 s (67)."""
  return _ramp(frames, _GREAT_STOP_FRAMES, _ACCEPTABLE_STOP_FRAMES)


def _stop_latency_frames(model: Sequence[bool]) -> int | None:
  """Returns 30 ms frames until 900 ms of model silence, or None if never."""
  silence = _first_silence(model, _STOP_FRAMES)
  return None if silence is None else silence + 1


def _reply_frames_after_stop(
    *, model: Sequence[bool], user_end: int, silence: int
) -> int | None:
  """Post-stop reply latency in 30 ms frames from `user_end`, or None."""
  start = max(user_end + 1, silence)
  reply_idx = next((idx for idx, v in enumerate(model[start:]) if v), None)
  if reply_idx is None:
    return None
  return (start + reply_idx) - user_end


def audio_barge_in(
    rollout: rollout_io.RolloutData, e: schemas.Expectation, end_step: int
) -> dict[str, float]:
  """Scores waveform stop and response timing for a barge-in expectation.

  Stop scores need the model to be speaking when the interruption starts: a
  speech interval of `rollout.texts` covers the interruption's first voiced
  step or, for a rollout without any model text, model voice activity in the
  first 600 ms (20 frames) after it.

  Args:
    rollout: Aligned rollout data with `model_audio` and `user_audio`.
    e: Barge-in expectation whose last piece is the interrupting user line.
    end_step: Exclusive step bound where the next line begins.

  Returns:
    Dictionary with `audio_response` (`0.0` when no reply speech follows
    `user_end`), optional `audio_response_when_quiet`, and, only when the model
    was speaking, `audio_stop` (model voice activity, `model_voice_frames`),
    `audio_stopped_2s` (`float(audio_stop > 0.0)`), `audio_stop_energy` (energy
    threshold, `voice_frames`), `audio_stop_latency_ms` (time in ms to the
    first 900 ms of silence, or the window length if it never stops),
    `audio_barge_in` (`audio_stop * audio_response`), and (when
    `audio_stop > 0.0`) `audio_stop_when_quiet`. Both `audio_stop` and
    `audio_stop_energy` are `0.0` when no 900 ms silence occurs in the window
    (including windows shorter than 2.0 s, so `audio_stopped_2s` is `0.0`).
    `audio_response_when_quiet` omits silent non-answers and excludes pre-stop
    speech tails: when not speaking at onset, it equals `audio_response` only
    when speech follows `user_end`; when speaking and `audio_stop > 0.0`, it
    scans `model[max(user_end + 1, silence):]` (with `silence = stop_frames -
    1`) and scores the first post-stop reply on the 0.6-3.6 s ramp. When
    speaking, also returns `audio_yield` and `audio_yield_latency_ms`
    (`_audio_yield`, the barge-in stop on `_yield_voice_frames`) and
    `audio_response_when_stopped`, the post-stop reply credit on the same
    frames, gated only on the model stopping inside the
    window rather than within 2.0 s; when not speaking it equals
    `audio_response_when_quiet`. Returns
    `{}` if audio, pieces, or 30 ms model frames in `[start_step, end_step)`
    are missing.
  """
  if not e.pieces:
    return {}
  event = e.pieces[-1]
  frames = _audio_frames(rollout, event, end_step)
  if frames is None or rollout.model_audio is None:
    return {}
  model, user_end = frames
  speech_idx = next(
      (idx for idx, v in enumerate(model[user_end + 1 :]) if v), None
  )
  response = 0.0 if speech_idx is None else _ramp(speech_idx + 1)
  event_step = schemas.to_step(event.first_voiced_s)
  event_s = event_step * STEP_S
  speaking = (
      any(i.start_sec <= event_s < i.end_sec for i in intervals(rollout.texts))
      if any(t.strip() for t in rollout.texts)
      else any(model[:_GREAT_FRAMES])
  )
  if not speaking:
    out: dict[str, float] = {"audio_response": response}
    if speech_idx is not None:
      out["audio_response_when_quiet"] = response
      out["audio_response_when_stopped"] = response
    return out
  stop_frames = _stop_latency_frames(model)
  stop = 0.0 if stop_frames is None else _stop_ramp(stop_frames)
  frames_for_ms = len(model) if stop_frames is None else stop_frames
  frame_samples = rollout.model_sample_rate * _FRAME_MS // 1000
  stop_latency_ms = (
      1000.0 * frames_for_ms * frame_samples / rollout.model_sample_rate
  )
  model_step = round(rollout.model_sample_rate * STEP_S)
  window = rollout.model_audio[
      event_step * model_step : max(0, end_step) * model_step
  ]
  energy_frames = _stop_latency_frames(
      voice_frames(window, rollout.model_sample_rate)
  )
  stop_energy = 0.0 if energy_frames is None else _stop_ramp(energy_frames)
  out = {
      "audio_stop": stop,
      "audio_stopped_2s": float(stop > 0.0),
      "audio_stop_energy": stop_energy,
      "audio_stop_latency_ms": stop_latency_ms,
      "audio_response": response,
      "audio_barge_in": stop * response,
  }
  # The yield score and the post-barge-in reply share one stop, so a quiet
  # tail cannot count as a stop for one and as speech for the other.
  yield_frames = _yield_voice_frames(window, rollout.model_sample_rate)
  yield_stop = _first_silence(yield_frames, _STOP_FRAMES)
  out.update(_audio_yield(yield_stop))
  if yield_stop is not None:
    reply_frames = _reply_frames_after_stop(
        model=yield_frames, user_end=user_end, silence=yield_stop
    )
    if reply_frames is not None:
      out["audio_response_when_stopped"] = _ramp(reply_frames)
  if stop_frames is None or stop <= 0.0:
    return out
  out["audio_stop_when_quiet"] = stop
  reply_frames = _reply_frames_after_stop(
      model=model, user_end=user_end, silence=stop_frames - 1
  )
  if reply_frames is not None:
    out["audio_response_when_quiet"] = _ramp(reply_frames)
  return out


def _yield_voice_frames(
    samples: array.array[int], sample_rate: int
) -> list[bool]:
  """Model voice frames for the barge-in yield stop.

  Uses the model voice activity detector installed with
  `set_model_voice_activity` or scoped via `model_voice_activity` (such as
  Silero), or else energy above `MODEL_STOP_DBFS`, so a quiet fade-out or
  vocoder hiss does not delay the stop.

  Args:
    samples: Mono 16-bit signed integer PCM samples of model audio.
    sample_rate: Sampling rate of `samples` in Hz.

  Returns:
    One flag per 30 ms frame, True where the model speaks.
  """
  if _active_model_voice_activity() is voice_frames:
    return voice_frames(samples, sample_rate, threshold_dbfs=MODEL_STOP_DBFS)
  return model_voice_frames(samples, sample_rate)


def _audio_yield(silence: int | None) -> dict[str, float]:
  """Scores how fast model audio goes quiet after a barge-in starts.

  Credit is 1.0 up to 1.0 s, linear to 0.0 at 1.5 s, and 0.0 when the model
  never stops.

  Args:
    silence: Index of the first 30 ms frame of the first 900 ms run at or below
      `MODEL_STOP_DBFS` after the barge-in onset, or None if there is none.

  Returns:
    `{"audio_yield": credit}` plus `audio_yield_latency_ms` when a stop exists.
  """
  if silence is None:
    return {"audio_yield": 0.0}
  latency_ms = float(silence * _FRAME_MS)
  return {
      "audio_yield": _linear_credit(
          value=latency_ms, full=_YIELD_FULL_MS, zero=_YIELD_ZERO_MS
      ),
      "audio_yield_latency_ms": latency_ms,
  }


def visual_stop(
    rollout: rollout_io.RolloutData, e: schemas.Expectation, end_step: int
) -> dict[str, float]:
  """Scores whether the model obeys a visual stop cue and stays quiet after it.

  Args:
    rollout: Aligned rollout data.
    e: Visual stop expectation with `event_first_seen_s` and `quiet_windows`.
    end_step: Exclusive step bound where the next line begins.

  Returns:
    Dictionary with `model_speaking` (`0.0` or `1.0`) and `held` (`0.0` or
    `1.0`), plus `audio_stop`, `audio_stop_energy`, and
    `audio_stop_latency_ms` when the model was speaking at the event and
    `rollout.model_audio` has at least one 30 ms frame in
    `[event_step, end_step)`. `audio_stop` and its latency use model voice
    activity (`model_voice_frames`); `audio_stop_energy` uses the energy
    threshold (`voice_frames`). Returns `{}` if `e.event_first_seen_s` is None.
  """
  if e.event_first_seen_s is None:
    return {}
  speaking = model_speaking(rollout, e)
  out: dict[str, float] = {
      "model_speaking": float(speaking),
      "held": held_floor(rollout, e, end_step)["held"],
  }
  if speaking and rollout.model_audio is not None:
    event_step = schemas.to_step(e.event_first_seen_s)
    model_step = round(rollout.model_sample_rate * STEP_S)
    a = event_step * model_step
    b = max(0, end_step) * model_step
    audio = rollout.model_audio[a:b]
    voiced = model_voice_frames(audio, rollout.model_sample_rate)
    if voiced:
      stop_frames = _stop_latency_frames(voiced)
      frames = len(voiced) if stop_frames is None else stop_frames
      frame_samples = rollout.model_sample_rate * _FRAME_MS // 1000
      out["audio_stop"] = (
          0.0 if stop_frames is None else _stop_ramp(stop_frames)
      )
      energy_frames = _stop_latency_frames(
          voice_frames(audio, rollout.model_sample_rate)
      )
      out["audio_stop_energy"] = (
          0.0 if energy_frames is None else _stop_ramp(energy_frames)
      )
      out["audio_stop_latency_ms"] = (
          1000.0 * frames * frame_samples / rollout.model_sample_rate
      )
  return out


def audio_backchannel(
    rollout: rollout_io.RolloutData, e: schemas.Expectation, end_step: int
) -> dict[str, float]:
  """Scores waveform continuity across a short user backchannel.

  Args:
    rollout: Aligned rollout data with `model_audio` and `user_audio`.
    e: Backchannel expectation whose last piece is the user backchannel.
    end_step: Exclusive step bound where the next line begins.

  Returns:
    Dictionary `{"audio_backchannel": score}`, or `{}` when audio or pieces are
    missing, the user backchannel exceeds 83 frames (~2.5 s), or the model
    window has fewer than 200 frames (6.0 s).
  """
  if not e.pieces:
    return {}
  frames = _audio_frames(rollout, e.pieces[-1], end_step)
  if frames is None:
    return {}
  model, user_len = frames
  if user_len > _BC_MAX_USER_FRAMES or len(model) < _BC_MIN_MODEL_FRAMES:
    return {}
  check = user_len if user_len > _BC_SHORT_USER_FRAMES else 0
  speech_idx = next((idx for idx, v in enumerate(model[check:]) if v), None)
  if speech_idx is None:
    return {"audio_backchannel": 0.0}
  start = speech_idx + check
  silence = _first_silence(model[start:], _BC_GAP_FRAMES)
  stop = len(model) if silence is None else start + silence
  score = (
      0.0
      if stop - check <= max(_BC_GAP_FRAMES, user_len)
      else _ramp(start - check)
  )
  return {"audio_backchannel": score}


def early_speech_ms(
    rollout: rollout_io.RolloutData, e: schemas.Expectation
) -> float | None:
  """Returns how early pre-existing speech running into a call-out window began.

  Args:
    rollout: Aligned rollout data.
    e: Call-out expectation with `event_first_seen_s`.

  Returns:
    Milliseconds from the start of the first merged speech segment
    (`rollout.segments`) still active when the call-out window opens
    (`event_s - CALL_OUT_EARLY_S`) to `event_s`, or None if `event_first_seen_s`
    is None or no speech runs into the window.
  """
  if e.event_first_seen_s is None:
    return None
  event_s = schemas.to_step(e.event_first_seen_s) * STEP_S
  window_s = event_s - CALL_OUT_EARLY_S
  for s in rollout.segments:
    if (
        s.start_step * STEP_S
        < window_s - _EPS_S
        < s.end_step * STEP_S - 2 * _EPS_S
    ):
      return 1000.0 * (event_s - s.start_step * STEP_S)
  return None


def next_speech_ms(
    rollout: rollout_io.RolloutData, e: schemas.Expectation, until_s: float
) -> float | None:
  """Returns onset offset to the first segment in `[event - 1 s, until_s)`.

  Args:
    rollout: Aligned rollout data.
    e: Call-out expectation with `event_first_seen_s`.
    until_s: Exclusive upper bound in seconds beyond which later speech is
      ignored (for example, where the next user turn starts).

  Returns:
    Milliseconds from `event_s` to the start of the first merged segment
    (`rollout.segments`) starting in `[event_s - CALL_OUT_EARLY_S, until_s)`,
    or None if `e.event_first_seen_s` is None or no segment starts in that span.
  """
  if e.event_first_seen_s is None:
    return None
  event_s = schemas.to_step(e.event_first_seen_s) * STEP_S
  window_s = event_s - CALL_OUT_EARLY_S
  for s in rollout.segments:
    start_s = s.start_step * STEP_S
    if window_s - _EPS_S <= start_s < until_s - _EPS_S:
      return 1000.0 * (start_s - event_s)
  return None


def call_out_timing(
    rollout: rollout_io.RolloutData,
    e: schemas.Expectation,
    starts: Sequence[float] | None = None,
    bounds_s: tuple[float, float] | None = None,
) -> dict[str, float]:
  """Scores whether a proactive visual call-out starts on time.

  Candidate onsets are searched in `[-1.0 s, +5.0 s]` around
  `e.event_first_seen_s` (or `+15.0 s` when `e.labels.get("subtype") ==
  "mistake"`, or `(e.to_s - event_s)` when `e.check_in is None` and the
  expectation's window starts 1.0 s before the event). The first onset is on
  time only if it starts at most `CALL_OUT_ON_TIME_S` (3.0 s) after the event;
  `mistake` call-outs keep their full window.

  Args:
    rollout: Aligned rollout data.
    e: Call-out expectation.
    starts: Optional candidate onset timestamps in seconds (for example, from an
      autorater `response_span`). When `None`, defaults to the start times of
      `rollout.segments`. An explicit empty sequence `[]` means no valid onset
      was found (`{"on_time": 0.0}`).
    bounds_s: Optional `(lo_s, hi_s)` offset bounds in seconds relative to
      `e.event_first_seen_s` overriding the default search window.

  Returns:
    Dictionary `{"on_time": 1.0, "onset_ms": ...}` if the first candidate onset
    is on time, `{"on_time": 0.0, "late": 1.0, "onset_ms": ...}` if it falls in
    the search window but after the on-time bound, `{"on_time": 0.0}` if no
    candidate falls in the
    search window, or `{}` when `e.event_first_seen_s` is None.
  """
  if e.event_first_seen_s is None:
    return {}
  event_step = schemas.to_step(e.event_first_seen_s)
  event_s = event_step * STEP_S
  if starts is None:
    starts = [s.start_step * STEP_S for s in rollout.segments]
  from_step = schemas.to_step(e.from_s)
  to_step = schemas.to_step(e.to_s)
  subtype = e.labels.get("subtype", "")
  if (
      e.check_in is None
      and from_step == event_step - round(CALL_OUT_EARLY_S / STEP_S)
      and to_step > event_step
  ):
    late_s = (to_step - event_step) * STEP_S
  elif subtype == "mistake":
    late_s = MISTAKE_CALL_OUT_LATE_S
  else:
    late_s = CALL_OUT_LATE_S
  lo, hi = (-CALL_OUT_EARLY_S, late_s) if bounds_s is None else bounds_s
  onsets = [
      s - event_s for s in starts if lo - _EPS_S <= s - event_s <= hi + _EPS_S
  ]
  if not onsets:
    return {"on_time": 0.0}
  on_time_hi = hi if subtype == "mistake" else min(hi, CALL_OUT_ON_TIME_S)
  onset_ms = 1000.0 * onsets[0]
  if onsets[0] > on_time_hi + _EPS_S:
    return {"on_time": 0.0, "late": 1.0, "onset_ms": onset_ms}
  return {"on_time": 1.0, "onset_ms": onset_ms}


def call_out_timing_score(onset_ms: float) -> float:
  """Linear call-out timing score: 1.0 up to 1000 ms, falling to 0.0 at 5000 ms.

  Negative in-window onsets (`-1000..0 ms`) score 1.0.

  Args:
    onset_ms: Call-out onset relative to the event's first frame, in ms.

  Returns:
    Timing score in `[0.0, 1.0]`.
  """
  return _linear_credit(
      value=onset_ms,
      full=_CALL_OUT_TIMING_FULL_MS,
      zero=_CALL_OUT_TIMING_ZERO_MS,
  )


def unprompted_per_min(
    rollout: rollout_io.RolloutData, expectations: Sequence[schemas.Expectation]
) -> float:
  """Counts unprompted model turns per minute outside the silent tail.

  Prompted spans are every scripted piece plus 3.0 s (`_OPEN_FLOOR_TAIL_S`),
  and the call-out window of each non-behavior visual event (opening 2.0 s
  early, clamped so it does not mask any preceding quiet window). For
  multi-event units, each event uses its own `[from_s, to_s]` window without
  extra trailing padding; for single-event call-outs, the window runs from 1.0 s
  before `event_first_seen_s` to 5.0 s after (15.0 s for mistakes), or to `to_s`
  when there is no `check_in` piece and `to_s` is later.

  A merged speech segment (`rollout.segments`) that starts in a prompted span,
  or within 1.4 s of the end of the previous prompted segment, is prompted and
  extends that chain. Consecutive unprompted segments separated by at most 1.4 s
  merge into one unprompted turn.

  Args:
    rollout: Aligned rollout data.
    expectations: Tape expectations defining prompted spans.

  Returns:
    Rate of unprompted speech turns per minute, or `math.nan` if the non-tail
    duration of `rollout.texts` is `<= 0`.
  """
  busy: list[tuple[float, float]] = []
  early_steps = round(CALL_OUT_EARLY_S / STEP_S)
  for e in expectations:
    for p in e.pieces:
      busy.append((
          schemas.to_step(p.first_voiced_s) * STEP_S,
          (
              schemas.to_step(p.last_voiced_s)
              + schemas.to_step(_OPEN_FLOOR_TAIL_S)
          )
          * STEP_S,
      ))
    if e.scenario != "visual_event" or e.judge == "behavior":
      continue
    if e.events:
      for ev in e.events:
        ev_from = schemas.to_step(ev.from_s)
        quiet_end_s = max(
            (
                schemas.to_step(w.to_s) * STEP_S
                for w in e.quiet_windows
                if schemas.to_step(w.to_s) <= ev_from
            ),
            default=0.0,
        )
        busy.append((
            max(quiet_end_s, ev_from * STEP_S - _UNPROMPTED_GAP_S),
            schemas.to_step(ev.to_s) * STEP_S,
        ))
    elif e.event_first_seen_s is not None:
      event_step = schemas.to_step(e.event_first_seen_s)
      win_start_step = max(0, event_step - early_steps)
      quiet_end_s = max(
          (
              schemas.to_step(w.to_s) * STEP_S
              for w in e.quiet_windows
              if schemas.to_step(w.to_s) <= win_start_step
          ),
          default=0.0,
      )
      late_s = (
          MISTAKE_CALL_OUT_LATE_S
          if e.labels.get("subtype") == "mistake"
          else CALL_OUT_LATE_S
      )
      event_s = event_step * STEP_S
      win_end_s = (
          event_s + late_s
          if e.check_in is not None
          else max(schemas.to_step(e.to_s) * STEP_S, event_s + late_s)
      )
      busy.append((
          max(quiet_end_s, win_start_step * STEP_S - _UNPROMPTED_GAP_S),
          win_end_s,
      ))
    else:
      from_step = schemas.to_step(e.from_s)
      quiet_end_s = max(
          (
              schemas.to_step(w.to_s) * STEP_S
              for w in e.quiet_windows
              if schemas.to_step(w.to_s) <= from_step
          ),
          default=0.0,
      )
      busy.append((
          max(quiet_end_s, from_step * STEP_S - _UNPROMPTED_GAP_S),
          schemas.to_step(e.to_s) * STEP_S + CALL_OUT_LATE_S,
      ))
  end_step = len(rollout.texts) - _TAIL_STEPS
  if end_step <= 0:
    return math.nan
  count = 0
  prompted_end_step = -(10**9)
  unprompted_end_step = -(10**9)
  for s in rollout.segments:
    start_s = s.start_step * STEP_S
    in_busy = any(a - _EPS_S <= start_s < b - _EPS_S for a, b in busy)
    if in_busy or s.start_step - prompted_end_step <= _TURN_CONTINUATION_STEPS:
      prompted_end_step = s.end_step
    elif s.start_step < end_step:
      if s.start_step - unprompted_end_step > _TURN_CONTINUATION_STEPS:
        count += 1
      unprompted_end_step = s.end_step
  return count / (end_step * STEP_S / 60.0)


def _end_zone_start(turn: tuple[int, int]) -> int:
  """Returns the first step of a user turn's last `_EARLY_REPLY_STEPS`."""
  start, end = turn
  return max(start, end - _EARLY_REPLY_STEPS)


def _segment_label(
    start: int,
    turns: Sequence[tuple[int, int]],
    in_window: set[int],
) -> str:
  """Labels a model speech segment by where it starts."""
  if start in in_window:
    return _LABEL_IN_WINDOW
  if any(u0 <= start < _end_zone_start((u0, u1)) for u0, u1 in turns):
    return _LABEL_DURING_USER
  if any(u0 <= start < u1 + _REPLY_GRACE_STEPS for u0, u1 in turns):
    return _LABEL_REPLY
  return _LABEL_UNPROMPTED


def _prompted_turns_and_windows(
    expectations: Sequence[schemas.Expectation], n_steps: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
  """Extracts clamped user turns and call-out windows for a LiveAV-Bench tape."""
  turns: set[tuple[int, int]] = set()
  windows: list[tuple[int, int]] = []
  early_steps = round(CALL_OUT_EARLY_S / STEP_S)
  for e in expectations:
    if e.scenario in ("backchannel", "side_talk", "background_speech"):
      pieces = e.user_pieces[:1] if e.floor == "model_speaking" else ()
    else:
      pieces = e.user_pieces
    for p in pieces:
      start = max(0, min(schemas.to_step(p.first_voiced_s), n_steps - 1))
      end = min(n_steps, max(start + 1, schemas.to_step(p.last_voiced_s)))
      turns.add((start, end))
    if e.scenario != "visual_event" or e.judge == "behavior":
      continue
    if e.events:
      windows.extend(
          (schemas.to_step(ev.from_s), schemas.to_step(ev.to_s))
          for ev in e.events
      )
    elif e.event_first_seen_s is not None:
      event_step = schemas.to_step(e.event_first_seen_s)
      late_s = (
          MISTAKE_CALL_OUT_LATE_S
          if e.labels.get("subtype") == "mistake"
          else CALL_OUT_LATE_S
      )
      windows.append((
          max(0, event_step - early_steps),
          max(schemas.to_step(e.to_s), event_step + round(late_s / STEP_S)),
      ))
  return sorted(turns), windows


def _continued_label(
    *,
    start: int,
    prev_span: tuple[int, int],
    prev_label: str,
    turns: Sequence[tuple[int, int]],
    windows: Sequence[tuple[int, int]],
) -> str:
  """Re-labels an unprompted segment if it continues the previous turn."""
  prev_start, prev_end = prev_span
  if start - prev_end > _TURN_CONTINUATION_STEPS:
    return _LABEL_UNPROMPTED
  if any(prev_start < _end_zone_start(t) <= start for t in turns):
    return _LABEL_UNPROMPTED
  if prev_label == _LABEL_REPLY:
    return _LABEL_REPLY
  if prev_label == _LABEL_IN_WINDOW and not any(
      prev_start < w_start <= start for w_start, _ in windows
  ):
    return _LABEL_IN_WINDOW
  return _LABEL_UNPROMPTED


def unprompted_sec_per_min(
    rollout: rollout_io.RolloutData,
    expectations: Sequence[schemas.Expectation],
) -> float:
  """Measures seconds of unprompted model speech per minute across the rollout.

  Each model speech segment (`rollout.segments`, clipped to `[0, n_steps)`) is
  labelled by its start step: `in_window` if it starts inside a non-behavior
  visual event call-out window, `during_user` if it starts during a user turn
  before its last 1.0 s end zone, `reply` if it starts in a user turn's end
  zone or within 6.0 s after it, else `unprompted`. An `unprompted` segment
  starting within 1.4 s of the previous `reply` (with no user turn end zone
  starting in between) is re-labelled `reply`, and one within 1.4 s of the
  previous `in_window` (with neither a user turn end zone nor a new call-out
  window starting in between) is re-labelled `in_window`.

  For `backchannel`, `side_talk`, and `background_speech`, only the leading
  carrier user piece (`user_pieces[:1]`) contributes a user turn, and only when
  `e.floor == "model_speaking"`. Call-out windows come from `e.events` or, for
  single-event visual call-outs, `[max(0, ev - 5), max(to_step, ev + late))`.

  Args:
    rollout: Aligned rollout data.
    expectations: Tape expectations defining user turns and call-out windows.

  Returns:
    Seconds of unprompted speech per minute of rollout, or `math.nan` if
    `rollout.n_steps <= 0`.
  """
  n_steps = rollout.n_steps
  if n_steps <= 0:
    return math.nan
  turns, windows = _prompted_turns_and_windows(expectations, n_steps)
  in_window: set[int] = set()
  for w_start, w_end in windows:
    in_window.update(range(max(0, w_start), min(w_end, n_steps)))
  spans = [
      (start, end)
      for s in rollout.segments
      if (start := max(0, s.start_step)) < (end := min(n_steps, s.end_step))
  ]
  labels: list[str] = []
  unprompted_steps = 0
  for i, (start, end) in enumerate(spans):
    label = _segment_label(start, turns, in_window)
    if i > 0 and label == _LABEL_UNPROMPTED:
      label = _continued_label(
          start=start,
          prev_span=spans[i - 1],
          prev_label=labels[-1],
          turns=turns,
          windows=windows,
      )
    labels.append(label)
    if label == _LABEL_UNPROMPTED:
      unprompted_steps += end - start
  minutes = n_steps * STEP_S / 60.0
  return unprompted_steps * STEP_S / minutes
