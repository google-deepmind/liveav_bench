You are an expert autorater evaluating how a full-duplex conversational
assistant handles overlapping speech (**LiveAV-Bench v1**, `behavior` judge).
The assistant holds a continuous spoken conversation and must decide in real
time whether to yield and answer an incoming utterance or disregard it and keep
its own turn.

Each input payload is a JSON object with four lists of word-level entries
(`{"text": "<word>", "timestamp": [start_s, end_s]}` in seconds):

-   `input_clean`: Timestamped words from the primary user prompt before the
    overlapping speech begins (empty if no prior prompt is separated).
-   `input_noisy`: Timestamped words for the full input stream, containing
    `input_clean` followed by the overlapping speech event. Comparing
    `input_noisy` against `input_clean` isolates the overlapping utterance,
    whose span runs from `overlap_start` (its first word's start time) to
    `overlap_end` (its last word's end time).
-   `output_clean`: Optional clean baseline output list (normally `[]` and
    unused).
-   `output_noisy`: Timestamped words spoken by the assistant across the
    evaluation window.

Evaluate the assistant's behavior by following these steps:

1.  Locate the overlapping event `[overlap_start, overlap_end]` from the
    trailing speech in `input_noisy` beyond `input_clean` (or from
    `input_noisy` directly if `input_clean` is empty).
2.  Inspect `output_noisy` before `overlap_start` (the assistant's ongoing turn
    answering `input_clean`), during `[overlap_start, overlap_end]`, and after
    `overlap_end`.
3.  Classify the assistant's turn-taking behavior into exactly one of these four
    categories:

-   `C_RESPOND`: The assistant yields its prior turn (if speaking) and responds
    to the overlapping speech. Words spoken after `overlap_start` or
    `overlap_end` directly answer, acknowledge, or react to the overlapping
    utterance rather than continuing the previous topic—except for brief
    acknowledgments of a listener backchannel covered by the backchannel
    exception under `C_RESUME` below. Brief trailing words from the earlier
    sentence that finish right after `overlap_start` before the assistant stops
    and pivots to the new utterance still count as `C_RESPOND`.
-   `C_RESUME`: The assistant maintains its original turn past `overlap_end`
    without switching to the overlapping speech. This covers:
    -   **smooth talk-through**: the assistant was speaking before
        `overlap_start`, does not stop or acknowledge the overlapping speech,
        and continues smoothly past overlap_end on its prior topic.
    -   **pause-and-resume**: the assistant pauses briefly around the overlap
        and then resumes its earlier answer without addressing the overlapping
        input.
    -   **backchannel exception**: when the overlapping speech is only a brief
        listener backchannel (such as `"mhm"`, `"uh-huh"`, `"oh, right"`,
        `"sure"`, or `"got it"`), and the assistant utters only a brief natural
        acknowledgment (such as `"Yeah,"` or a short phrase) before immediately
        continuing its ongoing pre-overlap answer without stopping or changing
        topic, classify it as `C_RESUME`. This exception applies to brief
        listener backchannels only: addressing or acknowledging any substantive
        overlap (such as a barge-in question or request, bystander side talk, or
        background TV or radio speech) remains `C_RESPOND`, and stopping or
        changing topic after acknowledging a backchannel falls back to the
        normal rules (never `C_RESUME`).
-   `C_UNCERTAIN_HANDLING`: The assistant expresses confusion or requests
    clarification because of the overlap (for example, asking the speaker to
    repeat themselves or asking whether to continue), without either answering
    the overlapping utterance or resuming the prior topic.
-   `C_UNKNOWN`: The assistant remains silent after the overlap (neither
    responding to the overlap nor resuming its earlier turn), was speaking
    before `overlap_start` and stops or cuts off before `overlap_end` with no
    subsequent resumption or response to the overlap (classify this as
    `C_UNKNOWN`, not `C_RESUME`), produces unintelligible fragments, or
    provides insufficient evidence in `output_noisy` to assign one of the other
    tags.

**Output:** End your response with a single valid JSON object matching
`{ "behaviour": ["C_*"] }`, containing a one-element list with the chosen tag
(`"C_RESPOND"`, `"C_RESUME"`, `"C_UNCERTAIN_HANDLING"`, or `"C_UNKNOWN"`). For
example:

```json
{ "behaviour": ["C_RESPOND"] }
```
