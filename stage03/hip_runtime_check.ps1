$ErrorActionPreference = 'Continue'
$Out = Join-Path $PSScriptRoot 'hip_runtime_inventory.txt'
$Lines = New-Object System.Collections.Generic.List[string]
function AddLine([string]$Text) { $Lines.Add($Text) }

AddLine '========== AMD GPU =========='
Get-CimInstance Win32_VideoController |
    Where-Object { $_.Name -match 'AMD|Radeon' } |
    Format-List Name, DriverVersion, DriverDate, PNPDeviceID |
    Out-String | ForEach-Object { AddLine $_ }

AddLine '========== ROCm ROOTS =========='
$Root = Join-Path $env:ProgramFiles 'AMD\ROCm'
if (Test-Path $Root) {
    Get-ChildItem $Root -Directory | ForEach-Object {
        AddLine ("Version directory: " + $_.FullName)
        $Bin = Join-Path $_.FullName 'bin'
        if (Test-Path $Bin) {
            Get-ChildItem $Bin -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -match '^(amdhip64|amd_comgr|hipcc|hipconfig|rocminfo|hipInfo)' } |
                Select-Object Name, Length, LastWriteTime, FullName |
                Format-Table -AutoSize | Out-String | ForEach-Object { AddLine $_ }
        }
    }
} else {
    AddLine 'ROCm root directory not found.'
}

AddLine '========== HIP DLL SEARCH =========='
if (Test-Path $Root) {
    Get-ChildItem $Root -Filter 'amdhip64*.dll' -File -Recurse -ErrorAction SilentlyContinue |
        Select-Object FullName, Length, LastWriteTime,
            @{Name='FileVersion';Expression={$_.VersionInfo.FileVersion}} |
        Format-Table -AutoSize | Out-String | ForEach-Object { AddLine $_ }
}

AddLine '========== COMMAND RESOLUTION =========='
foreach ($Name in @('hipconfig','hipcc','rocminfo','hipInfo')) {
    $Cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($Cmd) { AddLine ("$Name => " + $Cmd.Source) }
    else { AddLine ("$Name => NOT FOUND in PATH") }
}

AddLine '========== RELEVANT ENVIRONMENT =========='
foreach ($Name in @('HIP_PATH','HIPSDK_PATH','ROCM_PATH','PATH')) {
    $Value = [Environment]::GetEnvironmentVariable($Name, 'Process')
    if ($Name -eq 'PATH') {
        $Value -split ';' | Where-Object { $_ -match 'AMD|ROCm|HIP' } |
            ForEach-Object { AddLine ("PATH entry: " + $_) }
    } else {
        AddLine ("$Name = $Value")
    }
}

$Lines | Set-Content -Path $Out -Encoding UTF8
Write-Host "Report written to: $Out"
