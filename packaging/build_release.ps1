param(
    [switch]$Clean,
    [switch]$CreateZip
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$DevEnvScript = Join-Path -Path $RepoRoot -ChildPath "scripts\dev_env.ps1"
if (Test-Path -LiteralPath $DevEnvScript) {
    . $DevEnvScript
}

$DevRoot = Join-Path -Path $RepoRoot -ChildPath ".stridit_dev"
$BuildRoot = Join-Path -Path $DevRoot -ChildPath "build"
$WorkPath = Join-Path -Path $BuildRoot -ChildPath "pyinstaller_work"
$DistPath = Join-Path -Path $BuildRoot -ChildPath "dist"
$LicensesFile = Join-Path -Path $BuildRoot -ChildPath "THIRD_PARTY_LICENSES.txt"

New-Item -ItemType Directory -Path $BuildRoot -Force | Out-Null
New-Item -ItemType Directory -Path $WorkPath -Force | Out-Null
New-Item -ItemType Directory -Path $DistPath -Force | Out-Null

$env:STRIDIT_LICENSES_FILE = $LicensesFile
$IconFile = Join-Path -Path $BuildRoot -ChildPath "stridit.ico"
$VersionFile = Join-Path -Path $BuildRoot -ChildPath "version_info.txt"
$env:STRIDIT_ICON_FILE = $IconFile
$env:STRIDIT_VERSION_FILE = $VersionFile

$PythonExe = Join-Path -Path $RepoRoot -ChildPath ".venv\Scripts\python.exe"
$PyInstallerExe = Join-Path -Path $RepoRoot -ChildPath ".venv\Scripts\pyinstaller.exe"
$SpecFile = Join-Path -Path $RepoRoot -ChildPath "packaging\stridit.spec"

Write-Host "[1/4] Generating THIRD_PARTY_LICENSES.txt and PE metadata/icon -> $BuildRoot"
& $PythonExe (Join-Path -Path $RepoRoot -ChildPath "packaging\generate_licenses.py") --output $LicensesFile
if ($LASTEXITCODE -ne 0) {
    throw "generate_licenses.py failed with exit code $LASTEXITCODE"
}
& $PythonExe (Join-Path -Path $RepoRoot -ChildPath "packaging\generate_assets.py") --out-dir $BuildRoot
if ($LASTEXITCODE -ne 0) {
    throw "generate_assets.py failed with exit code $LASTEXITCODE"
}

Write-Host "[2/4] Building PyInstaller onedir bundle -> $DistPath"
$PyInstallerArgs = @("--noconfirm", "--workpath", $WorkPath, "--distpath", $DistPath, $SpecFile)
if ($Clean) {
    $PyInstallerArgs = @("--clean") + $PyInstallerArgs
}
& $PyInstallerExe @PyInstallerArgs
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

$ExeStem = (& $PythonExe -c "from pathlib import Path; from stridit.core.identity import UI_EXECUTABLE_NAME; print(Path(UI_EXECUTABLE_NAME).stem)").Trim()
$BundleDir = Join-Path -Path $DistPath -ChildPath $ExeStem
$TopLicenses = Join-Path -Path $BundleDir -ChildPath "THIRD_PARTY_LICENSES.txt"
Copy-Item -LiteralPath $LicensesFile -Destination $TopLicenses -Force

$PortableJson = Join-Path -Path $BundleDir -ChildPath "portable.json"
$PortablePayload = @{ data_dir = "data" } | ConvertTo-Json
[System.IO.File]::WriteAllText($PortableJson, $PortablePayload, [System.Text.UTF8Encoding]::new($false))

Write-Host "[3/4] Verifying bundle contents in $BundleDir"
$RequiredFiles = @(
    (Join-Path -Path $BundleDir -ChildPath "$ExeStem.exe"),
    (Join-Path -Path $BundleDir -ChildPath "_internal\bin\ffmpeg.exe"),
    (Join-Path -Path $BundleDir -ChildPath "_internal\bin\ffprobe.exe"),
    (Join-Path -Path $BundleDir -ChildPath "_internal\PySide6\Qt6Multimedia.dll"),
    (Join-Path -Path $BundleDir -ChildPath "_internal\PySide6\plugins\multimedia\windowsmediaplugin.dll"),
    $TopLicenses,
    $PortableJson
)
foreach ($Req in $RequiredFiles) {
    if (-not (Test-Path -LiteralPath $Req)) {
        throw "Missing required bundle file: $Req"
    }
}

$PySideDir = Join-Path -Path $BundleDir -ChildPath "_internal\PySide6"
$ForbiddenQtFfmpeg = Get-ChildItem -LiteralPath $PySideDir -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
    $_.Name -ieq "ffmpegmediaplugin.dll" -or (
        $_.Name -match '^(avcodec|avformat|avutil|swresample|swscale)-.*\.dll$'
    )
}
if ($ForbiddenQtFfmpeg) {
    $Names = ($ForbiddenQtFfmpeg | ForEach-Object { $_.FullName }) -join ", "
    throw "Forbidden Qt FFmpeg DLLs found in _internal\PySide6: $Names"
}

$TotalBytes = (Get-ChildItem -LiteralPath $BundleDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$TotalMB = [math]::Round($TotalBytes / 1MB, 1)
$TotalGB = [math]::Round($TotalBytes / 1GB, 2)
Write-Host "Build OK: $BundleDir ($TotalBytes B / $TotalMB MiB / $TotalGB GiB)"
if ($TotalBytes -gt [int64](4.40 * 1GB)) {
    throw "Bundle size $TotalGB GiB exceeds 4.40 GiB cap"
}

if ($CreateZip) {
    $AppVer = (& $PythonExe -c "from stridit.core.identity import APP_VERSION; print(APP_VERSION)").Trim()
    $ZipName = "$ExeStem-$AppVer-win64-portable.zip"
    $ZipPath = Join-Path -Path $BuildRoot -ChildPath $ZipName
    $ShaPath = "$ZipPath.sha256"
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    Write-Host "[4/4] Creating portable ZIP archive -> $ZipPath"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $BundleDir,
        $ZipPath,
        [System.IO.Compression.CompressionLevel]::Fastest,
        $true
    )
    $Hash = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash
    [System.IO.File]::WriteAllText($ShaPath, "$Hash  $ZipName`n", [System.Text.UTF8Encoding]::new($false))
    $ZipBytes = (Get-Item -LiteralPath $ZipPath).Length
    $ZipGB = [math]::Round($ZipBytes / 1GB, 2)
    $ZipMB = [math]::Round($ZipBytes / 1MB, 1)
    Write-Host "Archive OK: $ZipPath ($ZipBytes B / $ZipMB MiB / $ZipGB GiB) SHA256=$Hash"
    if ($ZipBytes -gt [int64](2.75 * 1GB)) {
        throw "Portable ZIP size $ZipGB GiB exceeds 2.75 GiB cap"
    }
}
