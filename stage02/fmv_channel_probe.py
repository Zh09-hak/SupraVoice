#!/usr/bin/env python3
"""Export a short, read-only-derived mono preview of each channel in a multichannel WAV."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
import sys

try:
    import numpy as np
    import soundfile as sf
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Activate the SupraVoice venv and run: python -m pip install numpy soundfile"
    ) from exc


def dbfs(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-12))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Path to one multichannel WAV file')
    parser.add_argument('--output', required=True, help='New output directory for channel previews')
    parser.add_argument('--start', type=float, default=0.0, help='Start offset in seconds (default: 0)')
    parser.add_argument('--duration', type=float, default=20.0, help='Preview duration in seconds (default: 20)')
    args = parser.parse_args()

    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not source.is_file():
        print(f'Input file not found: {source}', file=sys.stderr)
        return 2
    if args.start < 0 or args.duration <= 0:
        print('--start must be >= 0 and --duration must be > 0', file=sys.stderr)
        return 2

    info = sf.info(str(source))
    if info.channels < 2:
        print(f'Expected a multichannel WAV, found {info.channels} channel(s).', file=sys.stderr)
        return 2
    if info.format != 'WAV':
        print(f'Expected WAV, found {info.format}.', file=sys.stderr)
        return 2

    start_frame = min(int(args.start * info.samplerate), info.frames)
    frames = min(int(args.duration * info.samplerate), info.frames - start_frame)
    if frames <= 0:
        print('Requested start offset is beyond the end of the file.', file=sys.stderr)
        return 2

    output.mkdir(parents=True, exist_ok=True)
    audio, sr = sf.read(
        str(source), start=start_frame, frames=frames,
        dtype='float32', always_2d=True
    )

    report_rows = []
    for channel_idx in range(audio.shape[1]):
        channel = audio[:, channel_idx]
        rms = float(np.sqrt(np.mean(np.square(channel, dtype=np.float64))))
        peak = float(np.max(np.abs(channel))) if channel.size else 0.0
        active_fraction = float(np.mean(np.abs(channel) >= 0.01)) if channel.size else 0.0
        out_name = f'channel_{channel_idx + 1:02d}.wav'
        sf.write(str(output / out_name), channel, sr, subtype='PCM_16', format='WAV')
        report_rows.append({
            'channel': channel_idx + 1,
            'output_file': out_name,
            'rms_dbfs': round(dbfs(rms), 2),
            'peak_dbfs': round(dbfs(peak), 2),
            'fraction_samples_above_minus_40dbfs': round(active_fraction, 4),
        })

    csv_path = output / 'channel_stats.csv'
    with csv_path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)

    readme = output / 'README.txt'
    readme.write_text(
        f'Source: {source}\n'
        f'Source format: {info.subtype}, {info.samplerate} Hz, {info.channels} channels\n'
        f'Extracted range: {start_frame / sr:.3f}s to {(start_frame + frames) / sr:.3f}s\n'
        f'Preview duration: {frames / sr:.3f}s\n'
        'Each channel_NN.wav is a separate mono preview of one original channel.\n'
        'The source file was only read; it was not modified.\n',
        encoding='utf-8'
    )

    print(f'Created {info.channels} mono previews in: {output}')
    print(f'Channel statistics: {csv_path}')
    for row in report_rows:
        print(f"CH{row['channel']:02d}: RMS {row['rms_dbfs']:7.2f} dBFS | Peak {row['peak_dbfs']:7.2f} dBFS | Active {row['fraction_samples_above_minus_40dbfs']:.1%}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
