# Long-training continuation for YOLOv8x: 30 -> 100 epochs, automatically after the 30-epoch run.
#
# Why this is the experiment worth the GPU hours.  The large-backbone runs are ~6-8 points behind
# the EDS-1-initialised YOLOv8l at the same epoch, and the obvious explanation is the missing
# X-ray pretraining.  But those large runs are also still climbing, so the fair question is not
# "which is better at 30 epochs" but "does the domain-pretraining advantage survive a long
# schedule".  The project already knows the answer for the SMALL model: YOLOv8l went 40 -> 80
# epochs and gained 0.0003 (0.7838 -> 0.7835), i.e. it saturated.  If the large model keeps
# climbing past 0.78 while the small one was flat, then the deficit was schedule, not domain
# pretraining; if it plateaus near 0.75 too, domain pretraining is worth ~8 points and cannot be
# bought back with compute.
#
# Design choices that make the result interpretable:
#   * continue from the 30-epoch AP50-selected checkpoint instead of restarting, so the comparison
#     at equal total epochs is direct and the cost is only the extra epochs
#   * lower the learning rate to 0.0004 and let the built-in cosine schedule anneal to zero, which
#     is what a longer schedule would have done anyway
#   * keep every other augmentation identical to the 30-epoch run, so the only variable is length
#   * 70 extra epochs at ~6.5 min = ~7.6 h on the 4090; results.csv gives the whole curve, so the
#     trajectory can be extrapolated without waiting for the end
#
#   powershell -ExecutionPolicy Bypass -File envutils\v8x_long.ps1
#   powershell -ExecutionPolicy Bypass -File envutils\v8x_long.ps1 -ExtraEpochs 50 -Lr 0.0006
#
# ASCII-only: PowerShell 5.1 reads a BOM-less .ps1 as the ANSI code page.

param(
    [int]$BaseEpochs = 30,
    [int]$ExtraEpochs = 70,
    [double]$Lr = 0.0004,
    [int]$WaitMin = 240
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
$log    = Join-Path $logDir 'v8x_long.log'
$csv    = Join-Path $proj 'X_v8x\results.csv'
$seed   = Join-Path $proj 'X_v8x\weights\best_map50.pt'
$data   = Join-Path $Root 'data\yolo_x_semi\data.yaml'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

Log "=== v8x long-training continuation queued (base $BaseEpochs + extra $ExtraEpochs) ==="

# ---- 1. wait for the 30-epoch run to finish
$deadline = (Get-Date).AddMinutes($WaitMin)
while ((Get-Date) -lt $deadline) {
    $n = 0
    if (Test-Path $csv) { $n = @(Import-Csv $csv).Count }
    $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
              Where-Object { $_.CommandLine -and $_.CommandLine -match 'X_v8x' })
    if ($n -ge $BaseEpochs -and $busy.Count -eq 0) { break }
    Log ("waiting: {0}/{1} epochs, training processes {2}" -f $n, $BaseEpochs, $busy.Count)
    Start-Sleep -Seconds 120
}
if (-not (Test-Path $seed)) { Log "missing seed checkpoint; abort"; exit 1 }

$done = 0
if (Test-Path $csv) { $done = @(Import-Csv $csv).Count }
$best = 0.0
if (Test-Path $csv) {
    $rows = @(Import-Csv $csv)
    if ($rows.Count -gt 0) {
        $best = [double](($rows | Sort-Object { [double]$_.'metrics/mAP50(B)' } -Descending |
                          Select-Object -First 1).'metrics/mAP50(B)')
    }
}
Log ("base run finished: {0} epochs, best validation mAP50 {1:N4}" -f $done, $best)

# ---- 2. continue
$out = Join-Path $proj 'X_v8x_long\weights\best_map50.pt'
if (Test-Path $out) {
    Log 'continuation already trained, skipping'
} else {
    Log ("continuing for {0} more epochs at lr {1}" -f $ExtraEpochs, $Lr)
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\train_map50.py') `
        --weights $seed --data $data --name 'X_v8x_long' --project $proj `
        --epochs $ExtraEpochs --imgsz 1024 --batch 4 --lr0 $Lr --workers 2 --seed 0 `
        --cls 0.625 --box 7.5 --scale 0.3 --mosaic 0.5 --mixup 0.05 --fliplr 0.5 --flipud 0.5 `
        --erasing 0.4 --close-mosaic 10 --warmup-epochs 3 --save-period 20 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir 'X_v8x_long-train.log') | Out-Null
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($rc -ne 0) { Log "continuation FAILED (exit $rc)"; exit 1 }
    Log 'continuation finished'
}

# ---- 3. evaluate at 1024 and 1280
foreach ($imgsz in @(1024, 1280)) {
    $tag = "XV8XLONG_$imgsz"
    Log "evaluating @$imgsz"
    $ErrorActionPreference = 'Continue'
    $r = & $py (Join-Path $Root 'src\eval_custom.py') --weights $out --imgsz $imgsz --tta --tag $tag 2>&1
    $ErrorActionPreference = 'Stop'
    @($r | Where-Object { $_ -match 'mAP50' }) | Select-Object -Last 1 | ForEach-Object { Log "   $_" }
}

# ---- 4. fusion test (replace G, the weakest member)
Log 'testing long-trained v8x inside the ensemble (replace G)'
$ep = Join-Path $Root 'src\ensemble_eval.py'
$src = [System.IO.File]::ReadAllText($ep, [System.Text.Encoding]::UTF8)
if ($src -notmatch '"XV8XL"') {
    $src = $src.Replace('    "SOUP": ROOT / "weights/soup_S1S3T1.pt",',
        '    "SOUP": ROOT / "weights/soup_S1S3T1.pt",' + "`r`n" +
        '    "XV8XL": ROOT / "runs/first_test/X_v8x_long/weights/best_map50.pt",')
    [System.IO.File]::WriteAllText($ep, $src, (New-Object System.Text.UTF8Encoding($false)))
}
$ErrorActionPreference = 'Continue'
$f = & $py (Join-Path $Root 'src\ensemble_eval.py') --models 'F,B,H1,D,XV8XL,S2,SOUP' `
    --imgsz-map 'F=1280,B=1280,S2=1280,SOUP=1280,XV8XL=1024' --iou-grid '0.5,0.55' 2>&1
$ErrorActionPreference = 'Stop'
$fused = @($f | Where-Object { $_ -match 'FUSED' }) | Select-Object -Last 1
Log "   $fused"

Log '=== v8x long-training chain finished ==='
