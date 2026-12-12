SUPRAVOICE - STAGE 0.2 DIAGNOSTICS

These tools do not edit the original Mafia 3 audio and do not touch GitHub.

A) Corrected Windows hardware report
1. Unzip this package to C:\SupraVoice_Benchmark\stage02
2. Open PowerShell in that folder.
3. Run:
   powershell -NoProfile -ExecutionPolicy Bypass -File .\hardware_check_v2.ps1
4. Send hardware_report_v2.txt. If created, also send vulkan_summary_v2.txt and vulkan_stderr_v2.txt.

B) Inspect the 8-channel FMV audio
Use the existing environment where soundfile was installed. Example:
   & C:\SupraVoice_Benchmark\.venv\Scripts\Activate.ps1
   python -m pip install numpy
   python .\fmv_channel_probe.py --input "C:\Users\Zhores\Desktop\Mafia3VO\wav_all\fmv_0200_a1_cele_at_sammys_3.wav" --output "C:\SupraVoice_Benchmark\fmv_channel_probe" --start 30 --duration 20

This creates eight 20-second mono WAV previews and channel_stats.csv. Listen to channel_01.wav through channel_08.wav and note what each channel contains (dialogue, music, ambience, effects, silence, etc.). The original file is not modified.

If the selected FMV has an unexpected name or location, use any one of the 172 eight-channel fmv_*.wav files listed in wav_inventory.csv instead.
