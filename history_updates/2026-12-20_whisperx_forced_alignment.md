# 2026-12-20 — WhisperX forced-alignment stage added

## Why

The Parakeet adapter currently returns word starts with estimated token ends marked approximate_token_end. A separate alignment step is required to attach reliable word-level timing to a transcript that has already been reviewed. Forced alignment must not be confused with ASR or transcript correction.

## Implementation

Added a live optional WhisperX alignment adapter:

- supravoice/adapters/whisperx.py — lazy optional import, mono 16 kHz validation, language-specific model loading, requested-window alignment, word timing normalization, explicit unaligned-word metadata, and alignment provenance.
- create_alignment_adapter() in supravoice/adapters/factory.py.
- WhisperXForcedAlignmentAdapter is exported from supravoice/adapters/__init__.py.
- scripts/supravoice_force_align.py — reads the existing dub-script CSV shape or JSON utterance manifests, aligns each row independently, preserves line IDs, flags overlapping windows, and writes a WhisperX-loader-compatible JSON.
- pyproject.toml — optional alignment dependency; Python 3.14 is intentionally excluded by WhisperX's current package compatibility.
- tests/test_whisperx_alignment.py and tests/test_force_align_cli.py — mocked model-output conversion, validation, caching, manifest parsing, and overlap-flag coverage.
- docs/WHISPERX_FORCED_ALIGNMENT.md — dedicated environment and local pilot instructions.
- docs/UNIVERSAL_ARCHITECTURE.md, NEXT_PHASE_PLAN.md, and this history log updated.

The implementation does not change Parakeet ASR, ERes2Net extraction, diarization, the speaker catalog, or Registry v2. The forced-alignment adapter receives transcript text as input and does not modify it. Alignment scores are diagnostics, not probabilities.

## Runtime compatibility

WhisperX 3.8.x requires Python <3.14. The local project smoke-test environment uses Python 3.14.6, so alignment is intentionally isolated in a separate Python 3.13 (or 3.12) environment. CPU is the documented first-run device; no AMD GPU acceleration is claimed.

## Validation status

The adapter and CLI are covered by synthetic/mocked tests and GitHub Actions compile/help checks. CI does not install WhisperX or download acoustic weights. A real WhisperX model run has **not** yet been performed in the owner's environment. The next action is the ten-row Scene 3 pilot described in docs/WHISPERX_FORCED_ALIGNMENT.md, followed by local listening review before full-scene alignment.


## Source timeline offset handling

A final review identified that source CSV intervals can be expressed on the original media timeline while the decoded waveform is zero-based. The CLI now subtracts audio_metadata.timeline_offset_seconds before slicing each utterance and adds the offset back to aligned word and window timestamps. Unit tests cover positive and negative offsets and reject non-finite offsets. This keeps alignment compatible with the timeline mapping already used by the dub-script exporter.
