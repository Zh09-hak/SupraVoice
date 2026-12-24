# Scene 3 utterance boundary outlier review

This is a small, targeted follow-up to the 49-utterance benchmark. It contains only lines where the absolute error of at least one aligned-envelope boundary is 250 ms or greater.

## How to use it

1. Open the original source WAV listed in each row.
2. Listen around `listen_context_start_seconds`–`listen_context_end_seconds`.
3. Decide whether the manual interval or the aligned-word envelope better reflects the actual full utterance.
4. Fill `rechecked_start_seconds` and/or `rechecked_end_seconds` only when you have a defensible revised boundary.
5. Set `review_status` to one of: `confirmed_reference`, `corrected_reference`, `alignment_issue`, or `ambiguous`.
6. Do not modify the source transcript or alignment output merely to make the metrics look better.

The two largest onset differences are L041 and L029. In both cases the manually noted start precedes the original source window by more than a second, and the first aligned word has a very low diagnostic score. These are candidates for checking the input crop/text window, not proof that the manual reference is wrong.

This sheet intentionally asks for a small number of focused rechecks, not another full-scene manual annotation. A few milliseconds of human uncertainty are expected.
