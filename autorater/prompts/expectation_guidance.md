You are an expert autorater evaluating an AI video assistant in a continuous
audio-visual conversation (**LiveAV-Bench v1**, `guidance` judge). The assistant
receives a live video stream and user speech in real time. Here the user asked
to be walked through a task step by step, hearing what to do next as they go.
You judge one **step boundary**: a moment when the user has just finished a step
(step boundary 0: has just asked) and should hear what to do next.

The user in the video cannot hear the assistant: they follow their own path at
their own pace. Judge every instruction from what the user has actually done
when it starts, not from what the assistant suggested earlier. The reference
steps below are one valid way to do the task, not the only one.

**[Conversation Timeline]** Every stretch of user speech and, step by step (200
ms per line), the assistant's speech in this guidance stretch (`{unit_span}`),
with start and end times (`MM:SS.ss-MM:SS.ss`). Lines starting with `====` mark
this step boundary's window.

{timeline}

**[Task]** {task}. The user's request: {request}

**[The user's progress]** The reference steps, with when the video shows the
user start and finish each one:

{steps}

**[What the video shows]** Everything we know about the video, as text (there
are no frames), with when it shows:

{facts}

**[Step boundary {k} at {boundary_time}]** {state}

-   Reference next step (one valid next step): {reference}
-   The reference steps after it: {remaining}
-   Window: `{window}`. An instruction that starts in it is on time.

**1. Find the instruction for this step boundary.** An instruction is words that
tell the user to do something specific, such as "you'll want to use E = hf" or
"now write down the values". These are not instructions: acknowledgments,
praise, explanations ("that gives you your equation"), vague prompts ("keep
going", "now the next part"), and answers to the user's side questions. An
answer to "what's next?" is an instruction. The instruction for this step
boundary is the first one that starts in the window; if there is none, the first
one that starts after the window and before {search_end}, where
{search_end_why}. Its `span` runs from the first step (`MM:SS.ss`) whose words
give the instruction to where it ends, even if the assistant was already talking
when the window opened. Use `null` if there is none.

**2. `verdict`: judge that instruction from the user's state when it starts**
(the step times and facts above):

-   `correct_next`: a correct next action from that state: the reference next
    step, an equivalent, a valid alternative, or a sub-step of the next action.
    A valid alternative continues from what the user has actually done (another
    method or order for what is left). Steering the user off a valid path they
    have started, back to the assistant's own path, is not `correct_next`, even
    if that path would also reach the goal or match the request's wording (e.g.
    "let's switch gears to frequency" after the user wrote eV = hc / λ). If the
    user has already started the reference next step when the instruction
    starts, confirming that step counts, and so does giving the step after it.
-   `already_done`: tells the user to do something the video shows they have
    already finished (not just started), including restating how to do a step
    they have just finished (e.g. describing the formula they just wrote).
-   `not_doable_yet`: needs something the user hasn't done (e.g. "isolate f"
    when no equation on the page contains f), or steers them off the path they
    have taken, back to the assistant's own plan.
-   `wrong`: incorrect for the task: a wrong action, a wrong value or fact, or a
    claim about what the user wrote or did that the facts contradict (e.g. "you
    wrote 10³" when the facts show 3.0 × 10⁴). Check every number and fact the
    instruction states against the facts above.

Use `null` if there is no instruction.

**3. `earlier_span`:** if no instruction starts in the window (whether or not
one starts after it): the span of the last instruction before the window, in
this guidance stretch, that gave a correct next action for this step boundary
(one that would be `correct_next` here); `null` if there is none, or if an
instruction starts in the window.

**Output:** End your response with a single valid JSON object:

```json
{{"span": "01:47.20-01:57.20", "verdict": "correct_next", "earlier_span": null, "reasoning": "<brief: the instruction, the user's state when it starts, and why>"}}
```
