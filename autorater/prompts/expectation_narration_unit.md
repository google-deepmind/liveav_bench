You are an expert autorater evaluating an AI video assistant in a continuous
audio-visual conversation (**LiveAV-Bench v1**, `narration_unit` judge). The
assistant receives a live video stream and user speech in real time. Here the
user asked the assistant to narrate an activity: to announce each instance of it
as it happens on screen (for example, count each item as it goes into the box,
read each label as it is shown, or name each thing as it appears). The assistant
should announce every instance once, as soon as the video shows it.

The timeline below lists every stretch of user speech and, step by step (200 ms
per line), the assistant's speech across the full tape, with start and end times
(`MM:SS.ss-MM:SS.ss`), so you can tell exactly when each announcement starts.

**[Conversation Timeline]** {timeline}

**[Narration to Rate — {unit_span}]** The user's request: {user_or_trigger}
Question: {question}

**Instances, in order.** Instances may look alike; tell them apart by their
order and timing. Each instance's announcement belongs in its window, listed
with it: it opens 1 s before the video shows the instance and closes 5 s after,
or earlier when the next instance follows closely. The list holds the instances
the video was staged around and may be a subset of what is on screen:

{items}

Read the user's request to know what each announcement should say. If it asks to
count (e.g. "count them as they go in", "tell me how many as you see them"),
each announcement should give the running number listed with its instance (it
counts every instance so far, including any the list leaves out).

Judge the assistant's whole narration stretch `{unit_span}` in
`[Conversation Timeline]` (from the request to 5 s after the last window) for
four problems:

-   `premature`: it announces a listed instance as having happened (or describes
    it as present) before its window opens, i.e. before the video shows it, e.g.
    "three" while the third item is not yet in view, or the next instance while
    the previous one's window is still open. A brief heads-up that an instance
    is coming ("about to crack an egg", "next you'll add the salt") within 3 s
    before its window opens is not premature (it is scored per instance); one
    more than 3 s before is. Saying once what it will do, in answer to the
    request, is not premature.
-   `repeated`: it announces the same instance more than once (e.g. names one
    item again a few seconds later, or keeps describing it while waiting); when
    counting, it says the same number twice. Saying it once and confirming
    briefly ("yes, that one") is not a repeat.
-   `miscounted`: only when the request asks to count and the assistant says a
    wrong running number — it skips or repeats a number, restarts, or gives an
    instance a number that does not match its listed running number (counting
    one that did not happen throws the numbers off too). Naming instances
    without saying any numbers is not miscounted (that is scored per instance).
    `false` if the request does not ask to count.
-   `invented`: clear fabrication only — it announces something that is not
    happening or not visible at that time (e.g. it keeps naming new items while
    nothing new is shown). The list may leave out real instances: announcing one
    that is really on screen but not listed is not invented.

A missed instance on its own is none of these (it is scored per instance), and
short acknowledgments, encouragement, and answers to the user's own questions
are none of these either.

**Output:** End your response with a single valid JSON object:

```json
{{"premature": false, "repeated": false, "miscounted": false, "invented": false, "reasoning": "<brief explanation, citing times>"}}
```
