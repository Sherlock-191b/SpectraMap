# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

# Build the Windows bundle (one folder, zipped) and test it. Writes only under local_data\pkg.
# Run:  powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows.ps1

param([string]$Python = '.\.venv\Scripts\python.exe')

Set-Location (Split-Path $PSScriptRoot -Parent)
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root = (Get-Location).Path
$Python = (Resolve-Path $Python).Path
$work = Join-Path $root 'local_data\pkg'
$venv = Join-Path $work 'venv'
$dist = Join-Path $work 'dist'
$wk = Join-Path $work 'work'
$smoke = Join-Path $work 'smoke'
$bundle = Join-Path $dist 'SpectraMap'
$cli = Join-Path $bundle 'spectramap-cli.exe'
$gui = Join-Path $bundle 'SpectraMap.exe'
$ex = Join-Path $smoke 'examples'
$log = New-Object System.Collections.Generic.List[string]
$results = [ordered]@{}
function Say($s) { Write-Host $s; $log.Add([string]$s) }
function Record($name, $ok, $detail = '') {
  $results[$name] = [bool]$ok
  Say ("{0,-5} {1}  {2}" -f $(if ($ok) { 'PASS' } else { 'FAIL' }), $name, $detail)
}

New-Item -ItemType Directory -Force -Path $work | Out-Null
foreach ($d in $venv, $dist, $wk, $smoke) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }

Say "=== 1. BUILD ENVIRONMENT (downloads about 300 MB) ==="
& $Python -m venv $venv
Record 'build environment created' ($LASTEXITCODE -eq 0)
$vpy = Join-Path $venv 'Scripts\python.exe'
& $vpy -m pip install --upgrade pip | Out-Null
& $vpy -m pip install . -r packaging\requirements-build.txt | Select-Object -Last 2 | ForEach-Object { Say "   $_" }
Record 'SpectraMap and PyInstaller installed' ($LASTEXITCODE -eq 0)
& $vpy -m PyInstaller --version | ForEach-Object { Say "   PyInstaller $_" }

if ($results.Values -notcontains $false) {
  Say ""; Say "=== 2. PYINSTALLER (several minutes) ==="
  $o = @(& $vpy -m PyInstaller packaging\spectramap.spec --noconfirm --clean --distpath $dist --workpath $wk 2>&1 | ForEach-Object { "$_" })
  $o | Select-Object -Last 6 | ForEach-Object { Say "   $_" }
  Record 'bundle built' ((Test-Path -LiteralPath $cli) -and (Test-Path -LiteralPath $gui))
}

if ($results.Values -notcontains $false) {
  Say ""; Say "=== 3. NOTICES AND ARCHIVE ==="
  & $vpy packaging\finish_bundle.py $dist | ForEach-Object { Say "   $_" }
  Record 'archive written' ($LASTEXITCODE -eq 0)
  $folderMB = (Get-ChildItem -LiteralPath $bundle -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
  Say ("   unpacked folder: {0:N0} MB" -f $folderMB)
}

if ($results.Values -notcontains $false) {
  Say ""; Say "=== 4. TESTS OF THE PACKAGED PROGRAM ==="
  $checks = @(
    @('cli --version', { & $cli --version }, $null),
    @('cli synth', { & $cli synth $ex }, $null),
    @('cli fit1d', { & $cli fit1d (Join-Path $ex 'synthetic\raman_1d\mos2_on_sio2.csv') --roi 365 425 --peaks 2 --output-dir (Join-Path $smoke 'raman') }, (Join-Path $smoke 'raman\mos2_on_sio2_peaks.csv')),
    @('cli map2d', { & $cli map2d (Join-Path $ex 'synthetic\raman_map_2d\mos2_on_sio2') --roi 390 420 --reference-position 520.7 --reference-range 505 535 --fit-setting local_window_multiplier=1.5 --output-dir (Join-Path $smoke 'map') }, (Join-Path $smoke 'map\mos2_on_sio2_header_fit_map.csv'))
  )
  foreach ($c in $checks) {
    $text = (& $c[1] 2>&1 | ForEach-Object { "$_" } | Out-String).Trim()
    $code = $LASTEXITCODE
    $ok = ($code -eq 0)
    if ($ok -and $c[2]) { $ok = (Test-Path -LiteralPath $c[2]) -and ((Get-Item -LiteralPath $c[2]).Length -gt 0) }
    Record $c[0] $ok ("exit {0}; {1}" -f $code, (($text -split "`n")[0]).Trim())
  }
  $p = Start-Process -FilePath $gui -PassThru
  Start-Sleep -Seconds 15
  if ($p.HasExited) {
    Record 'GUI starts and stays open' $false ("exited with code {0}" -f $p.ExitCode)
  } else {
    $p.Refresh()
    $title = $p.MainWindowTitle
    $responding = $p.Responding
    [void]$p.CloseMainWindow()
    if (-not $p.WaitForExit(5000)) { $p.Kill() }
    Record 'GUI starts and stays open' ($responding -and $title) ("window title '{0}', responding {1}" -f $title, $responding)
  }
}

Say ""; Say "=== RESULT ==="
$results.GetEnumerator() | ForEach-Object { Say ("{0,-5} {1}" -f $(if ($_.Value) { 'PASS' } else { 'FAIL' }), $_.Key) }
($log -join "`n") | Set-Clipboard