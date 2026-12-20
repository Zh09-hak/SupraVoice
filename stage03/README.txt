SUPRAVOICE - STAGE 0.3
Read-only FMV channel scan + AMD HIP runtime inventory

IMPORTANT
- These tools do not modify, rename, move, or delete source WAV files.
- Run the FMV scan with the output folder OUTSIDE the source WAV folder.
- The full FMV scan reads all fmv_*.wav files in small blocks. It can take some time because it reads the audio data, but it does not load whole files into RAM.
- No GitHub repository changes are made.

A) FMV CHANNEL SCAN

1. Extract this archive to:
   C:\SupraVoice_Benchmark\stage03\

2. Activate the existing virtual environment:
   & C:\SupraVoice_Benchmark\.venv\Scripts\Activate.ps1

3. Ensure dependencies are installed:
   python -m pip install numpy soundfile

4. Run a smoke test on the known 8-channel file first:
   python .\fmv_channel_scan.py `
       --source "C:\Users\Zhores\Desktop\Mafia3VO\wav_all" `
       --output "C:\SupraVoice_Benchmark\stage03\smoke_test" `
       --pattern "fmv_0200_a1_cele_at_sammys_3.wav"

5. If the smoke test completes, run the full scan:
   python .\fmv_channel_scan.py `
       --source "C:\Users\Zhores\Desktop\Mafia3VO\wav_all" `
       --output "C:\SupraVoice_Benchmark\stage03\fmv_full_scan"

Reports:
- fmv_channel_metrics.csv: per-file, per-channel measurements
- fmv_channel_summary.csv: cross-file summary for each channel number
- fmv_channel_report.json: overall report and summary
- fmv_scan_errors.csv: only created if files could not be scanned

B) AMD HIP RUNTIME INVENTORY

Run in PowerShell from the extracted folder:
   powershell -NoProfile -ExecutionPolicy Bypass -File .\hip_runtime_check.ps1

It writes hip_runtime_inventory.txt next to the script. This only inventories files,
commands and environment variables. It does not install, remove, or load drivers.

Please send:
- hip_runtime_inventory.txt
- fmv_channel_report.json
- fmv_channel_summary.csv

The full fmv_channel_metrics.csv is optional unless we need to inspect specific files.
