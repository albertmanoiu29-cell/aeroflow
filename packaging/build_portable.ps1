# AeroFlow Studio - build the portable version:
#   dist\AeroFlowStudio-Portable-<version>.zip
# Unzip anywhere (a USB stick too) and start "AeroFlow Studio.exe": it brings its own Python (the official
# embeddable distribution) and all libraries, keeps settings and data in its "data" folder and installs nothing.
#
# Requirements: Windows 10/11, a 64-bit Python of the same minor version as -PythonVersion on this machine (to install
# the libraries for it), internet access (python.org and PyPI).
# Usage (PowerShell):
#   powershell -ExecutionPolicy Bypass -File packaging\build_portable.ps1                       (Python 3.12)
#   powershell -ExecutionPolicy Bypass -File packaging\build_portable.ps1 -PythonVersion 3.10.11 -HostPython "py -3.10"

param(
    [string]$PythonVersion = "3.12.10",
    [string]$HostPython = "python"
)

$ErrorActionPreference = "Stop"
$pkg = $PSScriptRoot
$root = Split-Path $pkg -Parent
$dist = Join-Path $root "dist"
New-Item -ItemType Directory -Force $dist | Out-Null

$m = Select-String -Path (Join-Path $root "config\settings.py") -Pattern 'APP_VERSION: Final\[str\] = "([0-9.]+)"'
if (-not $m) { throw "APP_VERSION not found in config\settings.py" }
$version = $m.Matches[0].Groups[1].Value
Write-Host "AeroFlow Studio $version - portable, Python $PythonVersion"

# -- the host Python must match the embedded one (the libraries are binary wheels for that version) --------
$hostParts = $HostPython -split " "
$hostExe, $hostArgs = $hostParts[0], @($hostParts | Select-Object -Skip 1)
$hostVer = (& $hostExe @hostArgs -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
$wantVer = ($PythonVersion -split "\.")[0..1] -join "."
if ($hostVer -ne $wantVer) { throw "The host Python is $hostVer but the portable build needs $wantVer (-HostPython)." }

# -- 1. staging folder ----------------------------------------------------------------------------------
$stage = Join-Path $dist "portable"
$app = Join-Path $stage "AeroFlow Studio"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $app | Out-Null

# -- 2. the embeddable Python (signature checked on python.exe) ----------------------------------------------
$redist = Join-Path $pkg "redist"
New-Item -ItemType Directory -Force $redist | Out-Null
$embedZip = Join-Path $redist "python-$PythonVersion-embed-amd64.zip"
if (-not (Test-Path $embedZip)) {
    Write-Host "Downloading the embeddable Python $PythonVersion..."
    Invoke-WebRequest -UseBasicParsing "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip" -OutFile $embedZip
}
$runtime = Join-Path $app "runtime"
Expand-Archive -Path $embedZip -DestinationPath $runtime
$sig = Get-AuthenticodeSignature (Join-Path $runtime "python.exe")
if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "Python Software Foundation") {
    Remove-Item $embedZip
    throw "The embedded python.exe is not signed by the Python Software Foundation - deleted the download."
}
# search path: the standard library zip, the runtime folder, the program folder and the libraries; 'import site'
# enables site-packages
$pth = Get-ChildItem $runtime -Filter "python*._pth" | Select-Object -First 1
$stdzip = (Get-ChildItem $runtime -Filter "python*.zip" | Select-Object -First 1).Name
@($stdzip, ".", "..", "Lib\site-packages", "import site") | Set-Content -Encoding ascii $pth.FullName

# -- 3. the libraries --------------------------------------------------------------------------------------
$site = Join-Path $runtime "Lib\site-packages"
New-Item -ItemType Directory -Force $site | Out-Null
Write-Host "Installing the libraries (this downloads a few hundred MB the first time)..."
& $hostExe @hostArgs -m pip install --disable-pip-version-check --no-warn-script-location --no-compile `
    --only-binary=:all: --target $site -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
Get-ChildItem $site -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

# -- 4. the program, the launcher and the portable marker ---------------------------------------------------
foreach ($f in @("main.py", "README.md", "CHANGELOG.md", "requirements.txt", "requirements-gpu.txt")) {
    Copy-Item (Join-Path $root $f) $app
}
foreach ($d in @("config", "core", "ui", "utils", "visualization")) {
    New-Item -ItemType Directory -Force (Join-Path $app $d) | Out-Null
    Copy-Item (Join-Path $root "$d\*.py") (Join-Path $app $d)
}
$launcher = Join-Path $dist "AeroFlow Studio.exe"
if (-not (Test-Path $launcher)) {
    $csc = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    $obj = Join-Path $dist "obj"
    New-Item -ItemType Directory -Force $obj | Out-Null
    $versionCs = Join-Path $obj "AssemblyVersion.cs"
    "[assembly: System.Reflection.AssemblyVersion(""$version.0"")]`n[assembly: System.Reflection.AssemblyFileVersion(""$version.0"")]" |
        Set-Content -Encoding UTF8 $versionCs
    & $csc /nologo /target:winexe /optimize+ "/win32icon:$pkg\aeroflow.ico" /r:System.Windows.Forms.dll "/out:$launcher" `
        "$pkg\launcher\AeroFlowLauncher.cs" $versionCs
    if ($LASTEXITCODE -ne 0) { throw "Launcher build failed" }
}
Copy-Item $launcher $app
@"
AeroFlow Studio $version - portable version

This file switches on portable mode: settings and everything you save by default (projects, exports, logs, the
engine, material and propellant libraries) stay in the 'data' folder next to the program, so you can carry the whole
folder on a USB stick. Nothing is installed or written elsewhere on the computer.

Start 'AeroFlow Studio.exe'. Delete this file to use the normal per-user settings instead.
To update: unzip the new portable version next to this one and copy the 'data' folder across.
"@ | Set-Content -Encoding UTF8 (Join-Path $app "portable.txt")
New-Item -ItemType Directory -Force (Join-Path $app "data") | Out-Null

# -- 5. smoke test: the embedded Python finds the program and its libraries ---------------------------------
& (Join-Path $runtime "python.exe") -c "import sys; sys.path.insert(0, r'$app'); import numpy, scipy, PySide6, pyvista, pyqtgraph; import config.portable as p; assert p.is_portable(); print('portable runtime ok', sys.version.split()[0])"
if ($LASTEXITCODE -ne 0) { throw "The portable runtime cannot import the libraries" }

# -- 6. zip -------------------------------------------------------------------------------------------------
$zip = Join-Path $dist "AeroFlowStudio-Portable-$version.zip"
if (Test-Path $zip) { Remove-Item $zip }
& tar.exe -a -c -f $zip -C $stage "AeroFlow Studio"
if ($LASTEXITCODE -ne 0) { throw "Zipping failed" }
Write-Host ("Portable: {0} ({1:N0} MB)" -f $zip, ((Get-Item $zip).Length / 1MB))
