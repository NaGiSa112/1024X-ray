# Evaluate the 1280 densified model and test it in the ensemble, automatically after training.
#
# Order matters: the single-model dual-GT score first (is it stronger than 0.7816 at 1024?),
# then the two ensemble placements that matter.  Replacing G was the only placement that gained
# pressuretank (+0.83) at 1024, while adding as an 8th member was the only placement that did not
# lose overall -- so both are retested at 1280 rather than assuming the 1024 ranking carries over.
#
# ASCII-only on purpose: PowerShell 5.1 reads a BOM-less .ps1 as the ANSI code page.

param(
    [int]$Planned = 15,
    [int]$WaitMin = 150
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
$log  = Join-Path $Root 'runs\chain_logs\XD1280_chain.log'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

Log "=== waiting for XD_dense1280 ($Planned epochs) ==="
$csv = Join-Path $proj 'XD_dense1280\results.csv'
$deadline = (Get-Date).AddMinutes($WaitMin)
while ((Get-Date) -lt $deadline) {
    $n = 0
    if (Test-Path $csv) { $n = @(Import-Csv $csv).Count }
    $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
              Where-Object { $_.CommandLine -and $_.CommandLine -match 'XD_dense1280' })
    if ($n -ge $Planned -and $busy.Count -eq 0) { break }
    Start-Sleep -Seconds 120
}

$w = Join-Path $proj 'XD_dense1280\weights\best_map50.pt'
if (-not (Test-Path $w)) { Log 'no checkpoint; abort'; exit 1 }
$best = 0.0
if (Test-Path $csv) {
    $rows = @(Import-Csv $csv)
    $best = [double](($rows | Sort-Object { [double]$_.'metrics/mAP50(B)' } -Descending |
                      Select-Object -First 1).'metrics/mAP50(B)')
}
Log ("training finished, best validation mAP50 {0:N4}" -f $best)

# ---- 1. single model, both ground truths
Log 'dual-GT eval (1024-equivalent protocol at 1280)'
$ErrorActionPreference = 'Continue'
$e = & $py (Join-Path $Root 'src\eval_dual_gt.py') --weights $w --imgsz 1280 --tag 'XD1280' 2>&1
$ErrorActionPreference = 'Stop'
$e | Where-Object { $_ -match '^(===|8-class|class|drinkbottle|pressuretank|glassbottle)' } |
    ForEach-Object { Log "   $_" }

# ---- 2. ensemble placements
$ep = Join-Path $Root 'src\ensemble_eval.py'
$src = [System.IO.File]::ReadAllText($ep, [System.Text.Encoding]::UTF8)
if ($src -notmatch '"XD1280"') {
    $src = $src.Replace('    "SOUP": ROOT / "weights/soup_S1S3T1.pt",',
        '    "SOUP": ROOT / "weights/soup_S1S3T1.pt",' + "`r`n" +
        '    "XD1280": ROOT / "runs/first_test/XD_dense1280/weights/best_map50.pt",')
    [System.IO.File]::WriteAllText($ep, $src, (New-Object System.Text.UTF8Encoding($false)))
}

foreach ($cfg in @(
        @{ name = 'XD1280 as 8th member'; models = 'F,B,H1,D,G,XD1280,S2,SOUP' },
        @{ name = 'XD1280 replaces G';    models = 'F,B,H1,D,XD1280,S2,SOUP' },
        @{ name = 'XD1280 replaces D';    models = 'F,B,H1,G,XD1280,S2,SOUP' })) {
    Log "ensemble: $($cfg.name)"
    $ErrorActionPreference = 'Continue'
    $f = & $py (Join-Path $Root 'src\ensemble_eval.py') --models $cfg.models `
        --imgsz-map 'F=1280,B=1280,S2=1280,SOUP=1280,XD1280=1280' --iou-grid '0.5,0.55' 2>&1
    $ErrorActionPreference = 'Stop'
    @($f | Where-Object { $_ -match 'FUSED' }) | ForEach-Object { Log "   $_" }
}

Log '=== XD1280 chain finished ==='
