# 2026-12-21 — assistant branch review and TTS matrix fix

Branch: `assistant/dev` (created from `gpt/supravoice-next-phase` @ d6e4490). No other branches were modified.

## Reviewed
- Full repository state across all 7 branches; `history_of_creating.txt` (2.7 MB, contains a duplicated first
  ~980 KB export block) and `claude_history.txt` (85 KB) from the gpt branch.
- `docs/CLAUDE_HANDOFF.md`, `results/embedding_benchmark/REPORT.md` (claude branch), `NEXT_PHASE_PLAN.md`,
  `SUPRAVOICE_BENCHMARK_PROTOCOL.md`, experiment ledger, ERes2Net cross-scene report, WhisperX alignment and
  word-timing benchmark docs, latest TTS error logs and owner listening scores.

## Findings
1. `cosyvoice3_cross` matrix variant failed on all 19 lines: the generator always passed `--language ru`, but
   CosyVoice3 has no `language` request option (confirmed against audio.cpp `model_specs/cosyvoice3.json`).
2. `qwen3_noref` failed on all 19 lines: ICL clone mode requires `reference_text`; voice-only cloning needs
   `x_vector_only_mode=true` (confirmed against audio.cpp `model_specs/qwen3_tts.json`).
3. Latest TTS variants (drama3_small, fish_audio_s2_pro, confucius4_noref, higgs_noref, voxcpm2_noref) have owner
   listening scores but no automatic metrics: `results/tts_eval/scores.json` is empty.
4. Word-timing benchmark (90 words) is fully pending owner annotation; it blocks the TTS timing-fit decision.
5. Experiment ledger is stale (verified_enrollment row still says "awaiting local execution").

## Changes in this branch
- Added `docs/ASSISTANT_HANDOFF.md` (context map, measured results, blockers, prioritized next steps).
- Copied `scripts/supravoice_tts_generate_audiocpp.py` unchanged from `claude/word-turn-diarization`.
- Patched copy of `scripts/supravoice_tts_matrix.py`: omit `--language` for cosyvoice3_cross; add
  `x_vector_only_mode=true` for qwen3_noref. Syntax-checked; not executed locally (TTS runs on the owner's PC).
