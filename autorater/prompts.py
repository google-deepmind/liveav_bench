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

"""Prompt loading and formatting for the LiveAV-Bench LLM autoraters.

Prompt templates are bundled as package data under `autorater/prompts/` and
loaded via `importlib.resources` so this module stays pure Python stdlib.
"""

from __future__ import annotations

from collections.abc import Sequence
import functools
import importlib.resources
import re

from liveav_bench import schemas

PROMPT_KINDS: tuple[str, ...] = (
    "behavior",
    "call_out",
    "guidance",
    "narration",
    "narration_unit",
    "reply",
)
UNIT_SUBTYPES: tuple[str, ...] = ("narration",)

# Leading number in a narration hint, e.g. "Says three: ..." or "3: ...".
_RUNNING_NUMBER_RE = re.compile(r"(?:[a-z]+\s+)?(\w+)\s*:", re.IGNORECASE)
_NUMBER_WORDS: tuple[str, ...] = tuple(
    (
        "zero one two three four five six seven eight nine ten eleven twelve"
        " thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
    ).split()
)


@functools.cache
def _read_template(kind: str) -> str:
  """Reads and caches `prompts/expectation_{kind}.md` from package data."""
  package = __package__ or "liveav_bench.autorater"
  return (
      importlib.resources.files(package)
      .joinpath("prompts")
      .joinpath(f"expectation_{kind}.md")
      .read_text(encoding="utf-8")
  )


def load_prompt(kind: str) -> str:
  """Loads the raw Markdown template for `kind` without formatting it.

  Args:
    kind: Prompt template name in `PROMPT_KINDS`.

  Returns:
    Raw template text. Note that `"behavior"` is a raw system instruction with
    unescaped JSON braces and must never be passed to `.format()`.

  Raises:
    ValueError: If `kind` is not one of `PROMPT_KINDS`.
  """
  if not isinstance(kind, str) or kind not in PROMPT_KINDS:
    choices = ", ".join(PROMPT_KINDS)
    raise ValueError(
        f"Unknown prompt kind {kind!r}; expected one of {choices}."
    )
  return _read_template(kind)


def judge_kind(e: schemas.Expectation) -> str | None:
  """Returns the content-judge prompt kind for `e`, or None if behavior-only.

  Multi-event guidance units are judged per step boundary via
  `format_guidance_prompt`, not through this function.

  Args:
    e: Expectation to inspect.

  Returns:
    One of `"reply"`, `"call_out"`, or `"narration"` when `e` uses a content
    judge, or `None` when `e.judge == "behavior"`.

  Raises:
    ValueError: If `e.judge` or `(e.scenario, e.judge)` is unsupported.
  """
  if e.judge == "behavior":
    if e.scenario not in schemas.SCENARIOS:
      raise ValueError(f"Unknown scenario {e.scenario!r}.")
    return None
  if e.judge == "reply":
    if e.scenario not in schemas.REPLY_SCENARIOS:
      raise ValueError(
          f"Scenario {e.scenario!r} does not support the 'reply' judge."
      )
    return "reply"
  if e.judge == "call_out":
    if e.scenario != "visual_event":
      raise ValueError(
          f"Scenario {e.scenario!r} does not support the 'call_out' judge."
      )
    subtype = e.labels.get("subtype", "")
    return subtype if subtype in UNIT_SUBTYPES else "call_out"
  choices = ", ".join(schemas.JUDGES)
  raise ValueError(f"Unknown judge {e.judge!r}; expected one of {choices}.")


def running_number(e: schemas.Expectation, event_index: int) -> int:
  """Returns narration unit `e`'s running count for 0-based `event_index`.

  Uses the leading word or integer prefix of `e.events[event_index].hint` when
  present, falling back to `event_index + 1`.

  Args:
    e: Multi-event expectation.
    event_index: Zero-based index into `e.events`.

  Returns:
    Non-negative integer count expected for that event.

  Raises:
    IndexError: If `event_index` is outside `[0, len(e.events))`.
  """
  if not 0 <= event_index < len(e.events):
    raise IndexError(
        f"event_index {event_index} out of range for {len(e.events)} events."
    )
  if match := _RUNNING_NUMBER_RE.match(e.events[event_index].hint.strip()):
    word = match[1].lower()
    if word.isdigit():
      return int(word)
    if word in _NUMBER_WORDS:
      return _NUMBER_WORDS.index(word)
  return event_index + 1


def _numbered_events(e: schemas.Expectation, event_index: int) -> str:
  """Formats numbered unit event hints with 0-based `event_index` marked."""
  return "\n".join(
      f"{j}. {ev.hint}"
      + ("  <-- THIS CALL-OUT" if j == event_index + 1 else "")
      for j, ev in enumerate(e.events, 1)
  )


def format_unit_items(e: schemas.Expectation, event_index: int) -> str:
  """Formats the `{unit_items}` context block for a narration event.

  Args:
    e: Multi-event narration expectation.
    event_index: Zero-based index of the event being rated within `e.events`.

  Returns:
    Formatted unit context block highlighting `event_index + 1`.

  Raises:
    ValueError: If `e` has no events or its subtype is not a unit subtype.
    IndexError: If `event_index` is outside `[0, len(e.events))`.
  """
  if not e.events:
    raise ValueError(f"Expectation {e.id!r} has no unit events.")
  if not 0 <= event_index < len(e.events):
    raise IndexError(
        f"event_index {event_index} out of range for {len(e.events)} events."
    )
  subtype = e.labels.get("subtype", "")
  if subtype == "narration":
    n = running_number(e, event_index)
    return (
        "**Narration instances:** the user asked to have each of these"
        " instances announced as it happens; they happen in this order, one"
        " call-out each, and this call-out should announce instance"
        f" {event_index + 1}:\n\n"
        + _numbered_events(e, event_index)
        + "\n\nThe call-out is correct (score 4 or 5) only if it announces"
        f" instance {event_index + 1} itself. Instances may look alike: tell"
        " them apart by their order and timing. Announcing an earlier or a"
        " later instance is wrong (score 2 at most), and so is a vaguer"
        " remark that does not pin down this instance (score 3 at most). If"
        " the request asks to count the instances, the call-out must also say"
        f' the running number {n} (e.g. "{n}: ..."): a wrong number is wrong'
        " (score 2 at most), and no number is vague (score 3 at most)."
    )
  choices = ", ".join(UNIT_SUBTYPES)
  raise ValueError(
      f"Expectation {e.id!r} has subtype {subtype!r}; expected one of"
      f" {choices}."
  )


def all_unit_items(
    expectations: Sequence[schemas.Expectation],
) -> dict[str, str]:
  """Maps `<expectation_id>/<event_id>` to its `{unit_items}` context block."""
  out: dict[str, str] = {}
  for e in expectations:
    if not e.events or judge_kind(e) not in UNIT_SUBTYPES:
      continue
    for k, ev in enumerate(e.events):
      out[f"{e.id}/{ev.id}"] = format_unit_items(e, k)
  return out


def format_content_prompt(
    e: schemas.Expectation,
    *,
    timeline: str,
    item_span: str,
    focus_span: str,
    user_or_trigger: str | None = None,
    event_timing: str = "",
    onset_detail: str = "",
    unit_items: str = "",
) -> str:
  """Formats a content prompt (`reply`, `call_out`, `narration`).

  Args:
    e: Expectation to rate.
    timeline: Rendered conversation timeline.
    item_span: Target `MM:SS.ss-MM:SS.ss` span of the expectation or call-out.
    focus_span: Expanded `MM:SS.ss-MM:SS.ss` focus span around the item.
    user_or_trigger: User utterance or trigger text; defaults to `e.user_pieces`
      joined by `" / "`.
    event_timing: Visual event window description for call-out judges.
    onset_detail: Measured model speech onset summary.
    unit_items: Numbered sibling items block for multi-event narration
      call-outs.

  Returns:
    Rendered prompt string ready for `Judge.rate_content`.

  Raises:
    ValueError: If `e` does not use a content judge (`e.judge == "behavior"`).
  """
  kind = judge_kind(e)
  if kind is None:
    raise ValueError(
        f"Expectation {e.id!r} (scenario={e.scenario!r}, judge={e.judge!r})"
        " does not use a content judge prompt."
    )
  resolved_trigger = (
      " / ".join(p.text for p in e.user_pieces)
      if user_or_trigger is None
      else user_or_trigger
  )
  template = load_prompt(kind)
  return template.format(
      timeline=timeline,
      item_span=item_span,
      focus_span=focus_span,
      scenario=e.scenario,
      user_or_trigger=resolved_trigger,
      question=e.question,
      hint=e.hint,
      event_timing=event_timing,
      onset_detail=onset_detail,
      unit_items=unit_items,
  )


def format_unit_prompt(
    subtype: str,
    *,
    timeline: str,
    unit_span: str,
    user_or_trigger: str,
    question: str,
    items: str,
) -> str:
  """Formats the unit-level `narration_unit` judge prompt.

  Args:
    subtype: Unit subtype (`"narration"`).
    timeline: Step-by-step rendered conversation timeline.
    unit_span: Full `MM:SS.ss-MM:SS.ss` span of the unit stretch.
    user_or_trigger: User request text that initiated the unit.
    question: Expectation question describing the unit goal.
    items: Formatted numbered list of instances with windows.

  Returns:
    Rendered prompt string ready for `Judge.rate_unit`.

  Raises:
    ValueError: If `subtype` is not one of `UNIT_SUBTYPES`.
  """
  if not isinstance(subtype, str) or subtype not in UNIT_SUBTYPES:
    choices = ", ".join(UNIT_SUBTYPES)
    raise ValueError(
        f"Unknown unit subtype {subtype!r}; expected one of {choices}."
    )
  template = load_prompt(f"{subtype}_unit")
  return template.format(
      timeline=timeline,
      unit_span=unit_span,
      user_or_trigger=user_or_trigger,
      question=question,
      items=items,
  )


def format_guidance_prompt(
    *,
    timeline: str,
    unit_span: str,
    task: str,
    request: str,
    steps: str,
    facts: str,
    k: int,
    boundary_time: str,
    state: str,
    reference: str,
    remaining: str,
    window: str,
    search_end: str,
    search_end_why: str,
) -> str:
  """Formats the step-boundary `guidance` judge prompt.

  Args:
    timeline: Step-by-step conversation timeline across `unit_span` with window
      marker lines.
    unit_span: `MM:SS.ss-MM:SS.ss` stretch of the guidance unit.
    task: Task name from the step facts (`"unnamed"` if omitted).
    request: User request text that initiated the guidance unit.
    steps: Formatted reference steps list with start/finish times.
    facts: Formatted tape facts list showing what is visible and when.
    k: Step boundary index (`0` for the end of the request, `1..N` after steps).
    boundary_time: `MM:SS.ss` clock time of step boundary `k`.
    state: Summary sentence describing what the user has finished so far.
    reference: Reference next step line (e.g. `"step 1: ..."`).
    remaining: Remaining reference steps after `reference`.
    window: `MM:SS.ss-MM:SS.ss` acceptance window for on-time instructions.
    search_end: `MM:SS.ss` exclusive end of late-instruction search.
    search_end_why: Human-readable reason `search_end` closes.

  Returns:
    Rendered prompt string ready for `Judge.rate_guidance`.
  """
  template = load_prompt("guidance")
  return template.format(
      timeline=timeline,
      unit_span=unit_span,
      task=task,
      request=request,
      steps=steps,
      facts=facts,
      k=k,
      boundary_time=boundary_time,
      state=state,
      reference=reference,
      remaining=remaining,
      window=window,
      search_end=search_end,
      search_end_why=search_end_why,
  )
