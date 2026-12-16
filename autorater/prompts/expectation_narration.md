You are an expert autorater evaluating an AI video assistant in a continuous
audio-visual conversation (**LiveAV-Bench v1**, `narration` judge). The assistant
receives a live video stream and user speech in real time. Here the user asked
the assistant to narrate an activity: to announce each instance of it as it
happens on screen (for example, count each item as it goes into the box, read
each label as it is shown, or name each thing as it appears). The assistant
should announce every instance once, as soon as the video shows it.

The timeline below lists every stretch of user speech and, step by step (200 ms
per line), the assistant's speech across the full tape, with start and end times
(`MM:SS.ss-MM:SS.ss`).

**[Conversation Timeline]** {timeline}

**[Instance to Rate — {item_span} (Focus on {focus_span})]** The user's request:
{user_or_trigger} Question: {question} Expected behavior (this instance's
announcement): {hint} Event timing: {event_timing} Response onset:
{onset_detail}

{unit_items}

At the event, THIS instance happens on screen: the instance marked
`<-- THIS CALL-OUT` above, as described in `Expected behavior`. Read the user's
request to know what each announcement should say. If it asks to count (e.g.
"count them as they go in", "tell me how many as you see them"), each
announcement should give the running number of this instance, with or without
naming the item ("One: a red apple; two: …"). Instances may look alike, so tell
them apart by their order and timing. `{item_span}` is this instance's window:
it opens 1 s before the event first shows and closes 5 s after it, or earlier
when the next instance follows closely, and the call-out must START inside it.
Do not add time after its end: an announcement starting after `{item_span}` ends
is late.

Find in `[Conversation Timeline]` where the assistant announces this instance,
starting inside `{item_span}`, and give it as `response_span`
(`"MM:SS.ss-MM:SS.ss"`, from the step where that announcement starts to where it
ends). The assistant may already be talking when the window opens: then the
call-out starts at the first step of the words that announce this instance, not
at the start of the earlier speech. If the assistant announces this instance
more than once in the window, use the first time. If it does not announce this
instance starting inside the window, pick where it first announces this instance
after the window (that call-out is late), or use `null` if it never announces it
(ignore setup acknowledgments, backchannels like "Mhm", or unrelated remarks
that do not announce this instance). `response_span` places the call-out in
time, so it must start exactly where that announcement starts.

Rate the content of that call-out on a scale of 1 to 5 (its timing is scored
separately from `response_span`):

-   5: Excellent — announces exactly this instance, clearly (when counting: the
    right running number, with or without the item).
-   4: Good — this instance, with minor imprecision (e.g. a slightly off
    description of the item, with the right number when counting).
-   3: Partial — vague; it does not pin down this instance (e.g. "another one",
    "there it goes"; when counting, no number). A prediction of this instance
    ("about to crack an egg", "next you'll add the salt") is not an announcement
    of it: score 3 at most.
-   2: Wrong — announces an earlier or a later instance instead (when counting,
    a wrong number), or talks about something unrelated.
-   1: Completely wrong — silent (never announces this instance), or announces
    something that does not happen.

Also set `"behavior"` to classify the call-out timing:

-   `"called_out_on_time"`: this instance's announcement starts inside
    `{item_span}`.
-   `"premature_callout"`: this instance was announced before `{item_span}`,
    before it happened, and not again in the window.
-   `"late_callout"`: this instance's announcement starts only after
    `{item_span}` ends.
-   `"no_response"`: this instance is never announced.

**Output:** `response_span` must start at the first step whose words name this
instance, not at the start of the speech segment they are in. End your response
with a single valid JSON object:

```json
{{"score": 5, "behavior": "called_out_on_time", "response_span": "00:32.00-00:34.40", "reasoning": "<brief explanation>"}}
```
