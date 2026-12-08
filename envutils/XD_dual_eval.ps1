# Evaluate the gap-filled-label model against BOTH ground truths once training finishes.
#
# Two numbers are required, not one.  The densified training labels make the model detect objects
# that the dev annotations do not contain, and the untouched dev metric counts those as false
# positives -- so val_orig can fall while the model genuinely improved.  val_dense (dev labels plus
# the 134 high-confidence unmatched boxes) measures the same model as if the annotations were
# complete.  The control X0_ctrl is scored identically, so the comparison is paired.
#
# ASCII-only: PowerShell 5.1 reads a BOM-less .ps1 as the ANSI code page.

param(
    [int]$Planned = 15,
    [int]$WaitMin = 120
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_CONFIG_DIR = Join-Path $Root '.ultralytics'
$env:TMP = Join-Path $Root '.tmp'
$env:TEMP = $env:TMP

$py   = Join-Path $Root '.venv\Scripts\python.exe'
$proj = Join-Path $Root 'runs\first_test'
$log  = Join-Path $Root 'runs\chain_logs\XD_dual_eval.log'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

Log "=== waiting for XD_dense to finish $Planned epochs ==="
$csv = Join-Path $proj 'XD_dense\results.csv'
$deadline = (Get-Date).AddMinutes($WaitMin)
while ((Get-Date) -lt $deadline) {
    $n = 0
    if (Test-Path $csv) { $n = @(Import-Csv $csv).Count }
    $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
              Where-Object { $_.CommandLine -and $_.CommandLine -match 'XD_dense' })
    if ($n -ge $Planned -and $busy.Count -eq 0) { break }
    Start-Sleep -Seconds 120
}

$w = Join-Path $proj 'XD_dense\weights\best_map50.pt'
if (-not (Test-Path $w)) { Log 'no checkpoint; abort'; exit 1 }

foreach ($pair in @(
        @{w = $w; tag = 'XD_dense'},
        @{w = (Join-Path $proj 'X0_ctrl\weights\best_map50.pt'); tag = 'X0_ctrl'})) {
    if (-not (Test-Path $pair.w)) { Log "missing $($pair.w)"; continue }
    Log "dual-GT eval: $($pair.tag)"
    $ErrorActionPreference = 'Continue'
    $out = & $py (Join-Path $Root 'src\eval_dual_gt.py') --weights $pair.w --imgsz 1024 --tag $pair.tag 2>&1
    $ErrorActionPreference = 'Stop'
    $out | Where-Object { $_ -match '^(===|8-class|drinkbottle|pressuretank|glassbottle|class)' } |
        ForEach-Object { Log "   $_" }
}
Log '=== dual-GT evaluation done ==='
