# SupraVoice — Next Phase Plan

**Working branch:** `gpt/supravoice-next-phase`  
**Status:** research pipeline and first speaker-registry prototype exist; dubbing generation is the next product-facing milestone.  
**Scope:** continue with the three existing owner-reviewed Mafia III samples. Do not request or add another scene merely to repeat already completed experiments.

## 1. Current project baseline

The working pipeline is:

1. Parakeet word-level ASR.
2. Word-to-utterance grouping using pauses and sentence boundaries.
3. ERes2Net speaker embeddings.
4. Two-stage clustering: cluster longer utterances first, then attach short utterances with a low-confidence flag.
5. A human-reviewed speaker registry that links confirmed identities between scenes.
6. Export of a time-aligned dialogue table (`*_dub_script.csv`) for downstream dubbing.

Current development settings in the research scripts include a cosine clustering threshold of 0.75 and a 0.8-second boundary between long and short utterances. The six-column sensitivity study reports a mean B-cubed F1 of 0.869 for the two-stage 0.75/0.8s variant (worst column 0.810), compared with 0.830 / 0.762 for flat 0.75 clustering. These are development results on the current three scenes, not an independent final benchmark: the two-stage rule was selected after inspecting scene 3.

The scene-3 reference contains 88 utterances from six named characters. The original flat run reports B-cubed F1 0.909 and Pairwise F1 0.919, with 12 predicted clusters. The reference intervals are based on ASR alignment candidates, so these values should not be presented as DER or as fully independent timing-ground-truth scores.

Cross-scene matching has correctly ranked the owner-confirmed Donovan and Lincoln clips in the small existing evaluation. The registry prototype has also produced useful dialogue exports, but its 0.55 identity-match threshold is not calibrated for open-set recognition. Unknown speakers and short/ambiguous utterances must remain unknown rather than being forced into a known character.

The merged main-line Verified Enrollment implementation is the authoritative pairwise validation path. It should be used instead of treating the older branch-level enrollment script as the final implementation.

## 2. Immediate engineering priorities

### P0 — make corrected dialogue the source of truth

Scene 3 has 35 owner-supplied text corrections in `results/scene3/scene3_text_corrections.txt`. The current `results/dub/scene3_dub_script.csv` still contains the uncorrected ASR text. These corrections must be converted into a structured mapping keyed by stable utterance IDs and then applied when generating the dubbing script.

Requirements:
- Preserve the original ASR hypothesis for audit.
- Store the owner-corrected text separately.
- Apply corrections by stable line/utterance ID, not by broad fuzzy replacement.
- Report unmatched, duplicate, or conflicting correction entries.
- Do not silently guess a correction when a match is ambiguous.

### P1 — stabilize identity labels and confidence

- Normalize canonical character IDs across scenes (for example, `Senator Blade` in scene 3 vs `Senator Blake` in scene 1).
- Keep display names separate from stable character IDs.
- Preserve `unknown`, overlap, and low-confidence states in every export.
- Do not enroll a short or uncertain utterance into the persistent registry.
- Keep the verified speaker registry separate from evaluation-only labels and manifests.

### P2 — produce a reliable dubbing script

For each of the three existing scenes, produce a reviewed table with:
- stable line ID;
- start/end time;
- canonical speaker ID and display name;
- corrected source-language text;
- confidence / review status;
- target-language translation field;
- target audio path and timing status.

The three existing scenes have distinct value and should be retained as complementary development cases, not replaced by new samples.

## 3. First end-to-end dubbing pilot

Use scene 2 as the first controlled pilot because its dialogue is short and its main voices, Donovan and Lincoln, have already been checked across scenes.

Recommended sequence:

1. Finalize the corrected English dialogue and verify speaker IDs.
2. Check whether an authorized Russian subtitle source is available. Otherwise create a draft translation and have the owner review it; do not treat machine translation as final dialogue.
3. Generate a small batch of Russian voice samples for Donovan and Lincoln with a local TTS / voice-cloning candidate.
4. Compare voice identity, pronunciation, intelligibility, emotion, and duration against the original lines.
5. Fit each generated line to its original time window and retain the original timing metadata.
6. Export a separate dubbed WAV/video preview first. Keep the original multichannel audio intact and compare the dialogue replacement against the untouched music/effects channels.

Do not start by modifying the game's packaged files. First prove that the standalone dubbed scene is understandable, correctly attributed, and synchronized. Game-file replacement can be a separate compatibility investigation after the audio pipeline works.

## 4. Evaluation and safety rules

- Do not feed reference character labels into inference, clustering, or embedding matching.
- Keep development/tuning results separate from any future held-out final evaluation.
- Report coverage and abstentions alongside clustering scores.
- Do not call candidate-interval overlap ratios DER.
- Treat cosine similarity as a score, not a calibrated probability.
- Do not automatically merge identities based on a single similarity score.
- Keep copyrighted game audio and generated test material private; repository access and model licenses do not grant redistribution rights.

## 5. Definition of the next milestone

The next milestone is **a corrected, speaker-attributed, time-aligned scene-2 dialogue script plus a short Russian dubbed audio preview**. That gives the project a concrete end-to-end result while keeping diarization, transcript correction, translation, TTS, timing, and mixing independently testable.
