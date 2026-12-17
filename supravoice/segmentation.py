"""Reusable word-timestamp to utterance segmentation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def turns_from_words(
    words: Iterable[Mapping[str, object]],
    pause_seconds: float = 0.3,
    split_on_punctuation: bool = True,
    *,
    sentence_endings: tuple[str, ...] = (".", "?", "!"),
) -> list[tuple[float, float]]:
    """Convert timestamped word records into utterance intervals.

    Input records may use either a "word" or "text" field. The input iterable
    is not mutated, and punctuation rules can be adapted for another language.
    """
    if pause_seconds < 0:
        raise ValueError("pause_seconds cannot be negative")
    if split_on_punctuation and not sentence_endings:
        raise ValueError("sentence_endings cannot be empty when punctuation splitting is enabled")

    ordered: list[tuple[float, float, str]] = []
    for index, item in enumerate(words, start=1):
        try:
            start = float(item["start"])
            end = float(item["end"])
            text_value = item.get("word", item.get("text"))
            if text_value is None:
                raise KeyError("word/text")
            text = str(text_value)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid word record #{index}: {item!r}") from exc

        if start < 0 or end <= start:
            raise ValueError(f"Invalid word interval in record #{index}: {start}..{end}")
        ordered.append((start, end, text))

    ordered.sort(key=lambda item: item[0])
    turns: list[tuple[float, float]] = []
    current: list[tuple[float, float, str]] = []

    for word in ordered:
        if current:
            gap = word[0] - current[-1][1]
            last_text = current[-1][2].rstrip('"\\u201d\\u2019')
            sentence_end = split_on_punctuation and last_text.endswith(sentence_endings)
            if gap >= pause_seconds or sentence_end:
                turns.append((current[0][0], max(item[1] for item in current)))
                current = []
        current.append(word)

    if current:
        turns.append((current[0][0], max(item[1] for item in current)))
    return turns
