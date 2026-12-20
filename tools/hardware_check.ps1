$ErrorActionPreference = 'Continue'
Write-Host "========== WINDOWS =========="
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber, OSArchitecture
Write-Host "`n========== CPU =========="
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed
Write-Host "`n========== MEMORY =========="
$mem = Get-CimInstance Win32_ComputerSystem
[pscustomobject]@{ TotalPhysicalMemory_GB = [math]::Round($mem.TotalPhysicalMemory / 1GB, 2) }
Write-Host "`n========== GPU =========="
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, VideoModeDescription, AdapterRAM
Write-Host "`n========== DISKS =========="
Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | Select-Object DeviceID, FileSystem, @{Name='Size_GB';Expression={[math]::Round($_.Size/1GB,2)}}, @{Name='Free_GB';Expression={[math]::Round($_.FreeSpace/1GB,2)}}
Write-Host "`n========== PYTHON LAUNCHER / VERSIONS =========="
if (Get-Command py -ErrorAction SilentlyContinue) { py -0p } else { Write-Host "Python launcher 'py' not found" }
if (Get-Command python -ErrorAction SilentlyContinue) { python --version; where.exe python }
Write-Host "`n========== AUDIO / GPU TOOLS =========="
foreach ($cmd in @('ffmpeg','ffprobe','vulkaninfo','rocminfo','hipconfig')) {
  $found = Get-Command $cmd -ErrorAction SilentlyContinue
  if ($found) { Write-Host "$cmd => $($found.Source)" } else { Write-Host "$cmd => NOT FOUND in PATH" }
}
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) { ffmpeg -version | Select-Object -First 3 }
if (Get-Command vulkaninfo -ErrorAction SilentlyContinue) { vulkaninfo --summary 2>&1 | Select-Object -First 35 }
Write-Host "`n========== AMD DRIVER REGISTRY =========="
Get-ItemProperty 'HKLM:\SOFTWARE\AMD\CN' -ErrorAction SilentlyContinue | Select-Object DriverVersion, ReleaseVersion
Write-Host "`n========== END =========="
