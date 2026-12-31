# ERes2Net three-scene cross-scene validation

This experiment evaluates the exact speaker embedding model configured in the project Registry v2:

- **3dspeaker_speech_eres2net_sv_en_voxceleb_16k**
- Sherpa-ONNX adapter, 192-dimensional L2-normalized embeddings
- Scene 1 is the reference gallery.
- Scene 2 and Scene 3 are held-out query scenes.

It reuses only the three existing reviewed Mafia III samples. It does not run ASR, rerun diarization, change the Registry, or assign identities.

## Annotation sources

| Scene | Audio | Evaluation labels |
|---|---|---|
| Scene 1 | samples/fmv_0200_channel03_full.wav | reference/fmv_0200_channel03_reference_candidates.csv — owner-reviewed rows marked manual_verified |
| Scene 2 | results/cross_scene_validation/fmv_0620_a3_donovan_counterfeiter_0/fmv_0620_channel03.wav | reference/verified_cross_scene_enrollment_anchors.csv — seven owner-confirmed Donovan/Lincoln crops only |
| Scene 3 | samples/fmv_0391_channel03.wav | results/scene3/scene3_reference.csv — manually reviewed utterance labels |

Only clean single_speaker_speech rows are embedded. Multi-speaker phrases, overlaps, events, unreviewed rows, and clips shorter than 1.5 seconds are excluded. The scene-2 manifest also contains scene-1 comparison anchors; those are deliberately skipped because Scene 1 already uses the larger reviewed reference set.

Speaker names are converted to canonical IDs through reference/speaker_catalog.json. The reviewed alias "Senator Blade" resolves to senator_blake, and "Burke" resolves to thomas_burke.

## 1. Update the correct branch

Open Anaconda PowerShell Prompt and run:

~~~powershell
cd C:\SupraVoice_Benchmark
git fetch origin
git switch gpt/supravoice-next-phase
git pull --ff-only origin gpt/supravoice-next-phase
~~~

Do not switch to main or a Claude branch.

## 2. Confirm Python dependencies

Use the same Python environment in which the real Sherpa-ONNX smoke test passed. Check it first:

~~~powershell
python --version
python -c "import sherpa_onnx, soundfile, numpy; print('sherpa-onnx', sherpa_onnx.__version__)"
~~~

If the optional runtime is missing, install it from the repository root:

~~~powershell
python -m pip install -e ".[sherpa]"
~~~

The model should already exist at:

models\sherpa\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx

No new model download is required.

## 3. Validate inputs without running the model

First run:

~~~powershell
python scripts\supravoice_eres2net_cross_scene_validation.py --validate-only
~~~

This checks that all three source WAVs exist, are mono, that annotations are manually reviewed, and that every selected time range is inside its source audio. It does not load ERes2Net or create embeddings.

All three scenes should have non-zero eligible anchors. The exact counts are printed after applying the 1.5-second minimum.

If validation fails, stop and send the complete console output. Do not edit timestamps or lower the minimum just to make the command pass.

## 4. Run ERes2Net

After validation succeeds:

~~~powershell
python scripts\supravoice_eres2net_cross_scene_validation.py --threads 4
~~~

The runner loads each mono WAV, resamples it to 16 kHz through the existing audio layer, and extracts one embedding per reviewed utterance. It does not pass speaker labels or transcript text to the embedding model.

## 5. Inspect the report

Outputs are written to:

results/eres2net_cross_scene_validation/

- summary.json — experiment metadata and aggregate metrics.
- report.md — readable result summary.
- anchors.csv — the exact eligible intervals and post-hoc labels.
- pairwise_cosine.csv — same-speaker/different-speaker cosine scores, grouped by scene relation.
- scene1_gallery_queries.csv — scene-1 gallery rankings for held-out scene-2 and scene-3 utterances.
- exploratory_threshold_sweep.csv — descriptive threshold trade-offs, not a calibration result.
- embedding_failures.csv — any crop that failed embedding extraction.

embeddings.npz is also created locally to support later analysis, but it contains voice-derived biometric vectors and is Git-ignored. Do not force-add or upload it.

## How to interpret this experiment

The first-scene gallery contains characters whose identities are represented in the Scene 1 manual reference. Scene 2 tests the independently reviewed Donovan and Lincoln samples. Scene 3 tests the known characters Lincoln, Donovan, and Senator Blake, as well as open-set characters absent from the gallery (Cassandra, Vito, and Burke).

The main outputs are:

1. Pairwise positive and negative similarity distributions, especially same-speaker cross-scene pairs.
2. Top-1 retrieval accuracy for held-out utterances of gallery-known characters.
3. Similarity scores for open-set characters that should not be assigned to a known Scene 1 speaker.
4. The effect of a range of hypothetical thresholds on known-speaker recall and unknown rejection.

**Do not copy any threshold from this report into project.json.** There are only three scenes, and utterance pairs from one speaker are correlated. This is a useful diagnostic and model validation step, not an independent production calibration set. No identities are assigned and reference/speaker_registry.v2.json remains unchanged.


## Completed local run — 2026-12-20

The full local extraction completed with **98 successful embeddings and zero failures**.

| Metric | Result |
|---|---:|
| Scene 1 gallery anchors | 35 |
| Scene 2 held-out anchors | 7 |
| Scene 3 held-out anchors | 56 |
| Gallery speakers | 8 |
| Held-out queries | 63 |
| Known-speaker queries | 48 |
| Known-speaker Top-1 retrieval | 48/48 (100%) |
| Open-set queries | 15 |

The known-speaker query distribution is imbalanced: Donovan 12, Lincoln 35, Senator Blake 1. This result only demonstrates Top-1 retrieval on those 48 utterances; it does not establish 100% accuracy for the entire registry or for arbitrary games.

The 15 open-set queries are Cassandra (7), Vito (4), and Thomas Burke (4). The highest open-set top score is 0.460079 (Thomas Burke, best candidate Sammy); the lowest known-speaker top score is 0.442735 (Lincoln). Because these ranges overlap, the sweep does not identify a single threshold that accepts every known query and rejects every unknown query.

| Exploratory threshold | Known retained | Open-set rejected |
|---:|---:|---:|
| 0.40 | 48/48 (100%) | 14/15 (93.3%) |
| 0.45 | 46/48 (95.8%) | 14/15 (93.3%) |
| 0.50 | 44/48 (91.7%) | 15/15 (100%) |

**Decision:** retain rank-only behavior. Do not set a production threshold, enable automatic identity assignment, or modify Registry v2 based on this experiment. The sample is limited to three scenes, Scene 2 has only seven confirmed clips, and pairwise comparisons are correlated within speakers/scenes.

