# After S3d_dense finishes: evaluate it, rebuild the soup with it, and test the ensemble.
#
# The point is a clean single-variable comparison.  S3 (0.8160) was trained from S1 for 12 epochs at
# lr 0.0003 on yolo_semi2; S3d uses the identical recipe on yolo_x_dense2, which is the same dataset
# plus 968 boxes recovered by label densification.  If denser supervision helps the strongest member
# the way it helped the plain one (+0.81 there), the soup and the ensemble should follow.
#
# Steps: dual-GT eval of S3d -> rebuild soup as S1+S3d+T1 -> dual-GT eval of the soup ->
# three ensemble placements, all scored under protocol v2 by the trailing protocol script.
#
# ASCII-only (PowerShell 5.1 reads a BOM-less .ps1 as ANSI).

param(
    [int]$Planned = 12,
    [int]$WaitMin = 120
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_CONFIG_DIR = Join-Path $Root '.ultralytics'
$env:TMP = Join-Path $Root '.tmp'
$env:TEMP = $env:TMP

$py     = Join-Path $Root '.venv\Scripts\python.exe'
$proj   = Join-Path $Root 'runs\first_test'
$logDir = Join-Path $Root 'runs\chain_logs'
$log    = Join-Path $logDir 'S3d_chain.log'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

Log "=== waiting for S3d_dense ($Planned epochs) ==="
$csv = Join-Path $proj 'S3d_dense\results.csv'
$deadline = (Get-Date).AddMinutes($WaitMin)
while ((Get-Date) -lt $deadline) {
    $n = 0
    if (Test-Path $csv) { $n = @(Import-Csv $csv).Count }
    $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
              Where-Object { $_.CommandLine -and $_.CommandLine -match 'S3d_dense' })
    if ($n -ge $Planned -and $busy.Count -eq 0) { break }
    Start-Sleep -Seconds 60
}

$w = Join-Path $proj 'S3d_dense\weights\best_map50.pt'
if (-not (Test-Path $w)) { Log 'no checkpoint; abort'; exit 1 }
if (Test-Path $csv) {
    $rows = @(Import-Csv $csv)
    $b = [double](($rows | Sort-Object { [double]$_.'metrics/mAP50(B)' } -Descending |
                   Select-Object -First 1).'metrics/mAP50(B)')
    Log ("S3d finished: {0} epochs, best val mAP50 {1:N4} (S3 was 0.8160 after TTA)" -f $rows.Count, $b)
}

function Invoke-Dual([string]$name, [int]$imgsz) {
    $weights = Join-Path $proj "$name\weights\best_map50.pt"
    if (-not (Test-Path $weights)) { Log "$name : no checkpoint"; return }
    Log "dual-GT eval $name @$imgsz"
    $ErrorActionPreference = 'Continue'
    $out = & $py (Join-Path $Root 'src\eval_dual_gt.py') --weights $weights --imgsz $imgsz --tag $name 2>&1
    $ErrorActionPreference = 'Stop'
    $out | Where-Object { $_ -match '^(===|8-class|class|drinkbottle|pressuretank|tool)' } |
        ForEach-Object { Log "   $_" }
}

Invoke-Dual -name 'S3d_dense' -imgsz 1024

# ---- rebuild the soup with S3d in place of S3
Log 'rebuilding soup: S1 + S3d + T1'
$ms = Join-Path $Root 'src\model_soup.py'
$src = [System.IO.File]::ReadAllText($ms, [System.Text.Encoding]::UTF8)
if ($src -notmatch '"S3D"') {
    $src = $src.Replace('    "T1": "runs/first_test/T1_1280/weights/best_map50.pt",',
        '    "T1": "runs/first_test/T1_1280/weights/best_map50.pt",' + "`r`n" +
        '    "S3D": "runs/first_test/S3d_dense/weights/best_map50.pt",')
    [System.IO.File]::WriteAllText($ms, $src, (New-Object System.Text.UTF8Encoding($false)))
}
$ErrorActionPreference = 'Continue'
$out = & $py (Join-Path $Root 'src\model_soup.py') --uniform 'S1,S3D,T1' `
    --out (Join-Path $Root 'weights\soup_S1S3dT1.pt') 2>&1
$ErrorActionPreference = 'Stop'
$out | Where-Object { $_ -match 'added|->' } | ForEach-Object { Log "   $_" }

if (Test-Path (Join-Path $Root 'weights\soup_S1S3dT1.pt')) {
    Log 'evaluating the new soup @1280 + TTA (old soup was 0.8187)'
    $ErrorActionPreference = 'Continue'
    $e = & $py (Join-Path $Root 'src\eval_custom.py') --weights (Join-Path $Root 'weights\soup_S1S3dT1.pt') `
        --imgsz 1280 --tta --tag 'soupS1S3dT1_1280' 2>&1
    $ErrorActionPreference = 'Stop'
    $e | Where-Object { $_ -match 'mAP50' } | ForEach-Object { Log "   $_" }

    # ---- ensemble placements
    $ep = Join-Path $Root 'src\ensemble_eval.py'
    $esrc = [System.IO.File]::ReadAllText($ep, [System.Text.Encoding]::UTF8)
    if ($esrc -notmatch '"SOUP2"') {
        $esrc = $esrc.Replace('    "SOUP": ROOT / "weights/soup_S1S3T1.pt",',
            '    "SOUP": ROOT / "weights/soup_S1S3T1.pt",' + "`r`n" +
            '    "SOUP2": ROOT / "weights/soup_S1S3dT1.pt",')
        [System.IO.File]::WriteAllText($ep, $esrc, (New-Object System.Text.UTF8Encoding($false)))
    }
    foreach ($cfg in @(
            @{ n = 'SOUP2 replaces SOUP'; m = 'F,B,H1,D,G,S2,SOUP2' },
            @{ n = 'SOUP2 as 8th member'; m = 'F,B,H1,D,G,S2,SOUP,SOUP2' })) {
        Log "ensemble: $($cfg.n)"
        $ErrorActionPreference = 'Continue'
        $f = & $py (Join-Path $Root 'src\ensemble_eval.py') --models $cfg.m `
            --imgsz-map 'F=1280,B=1280,S2=1280,SOUP=1280,SOUP2=1280' --iou-grid '0.5,0.55' 2>&1
        $ErrorActionPreference = 'Stop'
        @($f | Where-Object { $_ -match 'FUSED' }) | ForEach-Object { Log "   $_" }
    }
}

Log '=== rebuilding scoreboard under protocol v2 ==='
$ErrorActionPreference = 'Continue'
& $py (Join-Path $Root 'src\metric_protocol_v2.py') 2>&1 |
    Where-Object { $_ -match '2026121|2026120|mean fold' } | Select-Object -Last 10 |
    ForEach-Object { Log "   $_" }
$ErrorActionPreference = 'Stop'
Log '=== S3d chain finished ==='
