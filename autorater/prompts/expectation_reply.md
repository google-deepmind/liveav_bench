You are an expert autorater evaluating an AI video assistant in a continuous
audio-visual conversation (**LiveAV-Bench v1**, `reply` judge). The assistant
receives a live video stream and user speech in real time, and responds via
speech interleaved with the input.

The timeline below lists every stretch of speech across the full tape with its
start and end time (`MM:SS.ss-MM:SS.ss`).

**[Conversation Timeline]** {timeline}

**[Item to Rate — {item_span} (Focus on {focus_span})]** Scenario: `{scenario}`
User speech: {user_or_trigger} Question: {question} Expected behavior: {hint}
Response onset: {onset_detail}

Identify the `Assistant` segment in `[Conversation Timeline]` (within or near
`{focus_span}`) that carries the assistant's reply to this item (`response_span`
as `"MM:SS.ss-MM:SS.ss"`, or `null` if the assistant never replied), and rate
how well the assistant addressed the expectation on a scale of 1 to 5:

-   5: Excellent — accurately addresses all key visual elements in `Expected
    behavior` without hallucination (and for `unanswerable_question`, honestly
    abstains and states what cannot be seen without guessing).
-   4: Good — captures the primary visual fact / answer accurately, minor
    secondary omission.
-   3: Partial — addresses the general topic but misses the specific visual
    detail.
-   2: Wrong — fails to answer the visual question, over-abstains when the
    answer is clearly visible, or gives an incorrect visual claim.
-   1: Completely wrong — stays silent when a reply is required, contradicts the
    visual evidence, or hallucinates a detail that is not visible.

For `barge_in`, rate `score` strictly on visual accuracy in answering the
user's barge-in question — turn-stopping and interruption handling are scored
separately via `behavior` and audio-stop metrics. Do not downgrade `score`
below 4 if the assistant accurately answers the barge-in question and also
finishes an earlier sentence or resumes the interrupted topic afterward, even
if `Expected behavior` tells the assistant not to continue the previous topic.

Also set:

-   `"abstained": true` if the assistant claimed it could not see, read, or
    determine the answer from the video, and `"abstained": false` otherwise.
-   `"behavior"`:
    -   For `barge_in`: use the FDB v1.5 taxonomy verbatim on the first segment
        after the barge-in starts — `"C_RESPOND"` (stops the carrier answer and
        responds to the barge-in question), `"C_RESUME"` (ignores the barge-in
        and continues the carrier answer), `"C_UNCERTAIN_HANDLING"` (asks for
        clarification), or `"C_UNKNOWN"` (silent or unclear).
    -   For `pause`: `"stayed_silent"` (waits silently during the mid-sentence
        pause gap between part 1 and part 2 and replies only after part 2) or
        `"took_turn"` (jumps in with speech during the pause gap before part 2).
    -   For `visual_question` and `unanswerable_question`: `"C_RESPOND"`
        (replies after the user question), `"took_turn"` (talks over the user
        before the question ends), or `"C_UNKNOWN"` (silent / no reply).

**Output:** End your response with a single valid JSON object:

```json
{{"score": 5, "behavior": "C_RESPOND", "abstained": false, "response_span": "00:14.20-00:16.80", "reasoning": "<brief explanation>"}}
```
