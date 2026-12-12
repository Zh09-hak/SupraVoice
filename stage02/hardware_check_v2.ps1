$ErrorActionPreference = 'Continue'
$report = Join-Path $PSScriptRoot 'hardware_report_v2.txt'
if (Test-Path $report) { Remove-Item $report -Force }

function Add-Block($title, $content) {
    "`r`n========== $title ==========" | Out-File -FilePath $report -Append -Encoding utf8
    if ($null -eq $content -or ($content | Out-String).Trim().Length -eq 0) {
        '(No data returned)' | Out-File -FilePath $report -Append -Encoding utf8
    } else {
        ($content | Out-String -Width 240) | Out-File -FilePath $report -Append -Encoding utf8
    }
}

Add-Block 'WINDOWS' (Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber, OSArchitecture, LastBootUpTime)
Add-Block 'CPU' (Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed)
$os = Get-CimInstance Win32_OperatingSystem
$memory = [pscustomobject]@{
    TotalRAM_GiB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
    FreeRAM_GiB  = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
}
Add-Block 'MEMORY' $memory
Add-Block 'GPU' (Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate, VideoProcessor, Status, PNPDeviceID)
Add-Block 'PHYSICAL DISKS' (Get-PhysicalDisk -ErrorAction SilentlyContinue | Select-Object FriendlyName, MediaType, BusType, @{Name='Size_GiB';Expression={[math]::Round($_.Size / 1GB, 2)}}, HealthStatus)
Add-Block 'VOLUMES' (Get-Volume -ErrorAction SilentlyContinue | Select-Object DriveLetter, FileSystemLabel, FileSystem, @{Name='Size_GiB';Expression={[math]::Round($_.Size / 1GB, 2)}}, @{Name='Free_GiB';Expression={[math]::Round($_.SizeRemaining / 1GB, 2)}})

$tools = foreach ($name in @('python', 'py', 'pip', 'ffmpeg', 'ffprobe', 'vulkaninfo', 'rocminfo', 'hipconfig', 'nvidia-smi')) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    [pscustomobject]@{ Tool = $name; Found = [bool]$cmd; Path = if ($cmd) { $cmd.Source } else { '' } }
}
Add-Block 'TOOLS IN PATH' $tools

$rocmRoot = Join-Path $env:ProgramFiles 'AMD\ROCm'
$rocmDirs = @()
if (Test-Path $rocmRoot) {
    $rocmDirs = Get-ChildItem $rocmRoot -Directory -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName
}
Add-Block 'ROCM INSTALL DIRECTORIES' $rocmDirs

$vk = Get-Command vulkaninfo.exe -ErrorAction SilentlyContinue
if ($vk) {
    $vkOut = Join-Path $PSScriptRoot 'vulkan_summary_v2.txt'
    $vkErr = Join-Path $PSScriptRoot 'vulkan_stderr_v2.txt'
    try {
        $p = Start-Process -FilePath $vk.Source -ArgumentList '--summary' -RedirectStandardOutput $vkOut -RedirectStandardError $vkErr -NoNewWindow -Wait -PassThru
        Add-Block 'VULKAN COMMAND' ([pscustomobject]@{ ExitCode = $p.ExitCode; OutputFile = $vkOut; ErrorFile = $vkErr })
    } catch {
        Add-Block 'VULKAN COMMAND ERROR' $_.Exception.Message
    }
}

"`r`nReport written to: $report" | Out-File -FilePath $report -Append -Encoding utf8
Write-Host "Report written to $report"
