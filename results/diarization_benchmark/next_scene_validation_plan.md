# Next-scene validation plan — SupraVoice Speaker Registry

## What is available in the repository

- The 62-utterance Audacity-reviewed reference and all first-scene model results are committed.
- `Mafia3_inventory/summary.json` records metadata for 88,549 local WAV files (68.801 hours, 29.106 GiB).
- `Mafia3_inventory/benchmark_samples.csv` lists 60 duration-stratified WAV samples.
- The 60 sample WAVs themselves are **not** currently tracked in this Git repository.
- `fmv_channel_probe/channel_01.wav` through `channel_08.wav` are 20-second, single-channel previews from 30–50 seconds of `fmv_0200_a1_cele_at_sammys_3.wav`. They are not a second independent scene.

## Recommended second-scene candidate

`fmv_0620_a3_donovan_counterfeiter_0.wav`

Inventory metadata:
- Duration: 82.793 seconds
- Format: PCM 16-bit WAV
- Sample rate: 48 kHz
- Channels: 8
- File size: 63,585,436 bytes

The name suggests Donovan is relevant, making this a useful candidate for testing cross-scene identity continuity. This is only a filename-based candidate; the actual content and character presence must be confirmed from the audio before it is used as a labeled identity pair.

## Why a second scene is required

The current LOO consensus result is a single-scene diagnostic. Its mappings are estimated from the other utterances in the same scene. It does not prove that anonymous speaker identities can be linked across different scenes, with different acoustics, delivery, noise and speaker combinations.

## Add the second scene

Copy the original WAV from the local Mafia III WAV archive into the repository as:

```text
samples/fmv_0620_a3_donovan_counterfeiter_0.wav
```

Then from the repository root:

```powershell
git add samples/fmv_0620_a3_donovan_counterfeiter_0.wav
git commit -m "Add second FMV scene for speaker registry validation"
git push
```

Do not downmix the source before adding it: preserve all eight channels. We can inspect channel energy and choose the correct dialogue mix during source analysis.

## Validation sequence after the file is available

1. Inspect channel layout, signal activity and speech regions without using the first-scene character reference.
2. Run the chosen diarization pipelines on the second scene.
3. Build local anonymous clusters and compare eligible speaker embeddings against the first-scene registry.
4. Keep candidate cross-scene links provisional until the relevant voices are audibly confirmed.
5. Evaluate correct links, false merges, false splits and abstentions on a small held-out set of manually confirmed same/different speaker pairs.

The user should not have to transcribe the whole second scene. Only a few targeted voice confirmations should be needed after automated matching identifies candidate pairs.
