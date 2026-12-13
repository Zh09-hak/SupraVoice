# Second-scene channel assessment

Source: samples/fmv_0620_a3_donovan_counterfeiter_0.wav

The source file is present on main and its repository size is 63,585,436 bytes. The committed archive-wide channel scan (stage03/fmv_full_scan/fmv_channel_metrics.csv) provides the following measurements:

| Channel | RMS dBFS | Peak dBFS | Fraction above -40 dBFS |
|---:|---:|---:|---:|
| 1 | -42.948 | -9.628 | 0.021421 |
| 2 | -40.611 | -9.324 | 0.019011 |
| **3** | **-26.109** | **-2.342** | **0.494949** |
| 4 | -91.723 | -74.746 | 0 |
| 5 | -45.719 | -12.121 | 0.014538 |
| 6 | -49.525 | -11.822 | 0.008854 |
| 7 | -45.904 | -13.503 | 0.013686 |
| 8 | -45.293 | -14.842 | 0.012496 |

## Current conclusion

Channel 3 is the strongest candidate for speech processing: its RMS is more than 14 dB above the next most active channel and about half of its samples exceed -40 dBFS. Channel 4 is effectively silent.

This does not establish that channel 3 is clean dialogue or prove which character speaks. It is a quantitative reason to extract and inspect channel 3 first. The original multichannel WAV must remain unchanged; do not create a mono mix by averaging all eight channels.

## Next experiment

Extract zero-based channel index 2 (the third channel) as a mono PCM WAV, run NeMo V3 Offline and V3 Streaming, then compare their anonymous cluster prototypes against the existing first-scene ECAPA gallery. No cross-scene cluster is to be merged automatically from cosine similarity alone.
