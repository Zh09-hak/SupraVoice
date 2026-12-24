"""Evaluation utilities for the SupraVoice pipeline."""

from .utterance_timing import (
    convert_word_annotations_to_utterances,
    evaluate_utterance_timing,
)

__all__ = [
    "convert_word_annotations_to_utterances",
    "evaluate_utterance_timing",
]
