# Screen the three most distinct heterogeneous architectures, then report.
#
# Candidate selection is driven by our own measured weaknesses, not by novelty:
#   DOAM      de-occlusion attention -- pressuretank co-occurs with glassbottle in 59.6%
#             of its images, umbrella 50.5%, laptop 49.9%, so occlusion is the norm
#   HR        UpsampleAdd high-resolution neck -- glassbottle still has 4% of boxes
#             below 32 px at native resolution
#   NextYOLO  NextViT transformer backbone -- the largest architectural distance from
#             every current member (all of which are CNN YOLOv8l variants)
# LIM is skipped (efficiency-oriented, no mechanism for our weaknesses) and
# NextRTDETR is skipped (RT-DETR scored 0.6456 when undertrained; 12 epochs would repeat
# that failure).
#
# All three keep the EDS-1 X-ray pretraining, which the 11-30 run identified as the
# ingredient H1 had and YOLO11l lacked (+1.15 vs -1.15 in fusion).
#
# Each model: fine-tune 12 epochs at 1024, then score at 1024 and 1280 with pycocotools
# on the same 489-image split every other number uses.
#
#   powershell -ExecutionPolicy Bypass -File envutils\hetero_screen.ps1
#   powershell -ExecutionPolicy Bypass -File envutils\hetero_screen.ps1 -Models DOAM -Epochs 10
#
# ASCII-only on purpose (PowerShell 5.1 reads BOM-less .ps1 as the ANSI code page).

param(
    [string[]]$Models = @('DOAM', 'HR', 'NextYOLO'),
    [int]$Epochs = 12,
    [int]$Batch = 6,
    [int]$Workers = 2
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_CONFIG_DIR = Join-Path $Root '.ultralytics'
$env:TMP = Join-Path $Root '.tmp'
$env:TEMP = $env:TMP
$env:OMP_NUM_THREADS = '1'

$py     = Join-Path $Root '.venv\Scripts\python.exe'
$proj   = Join-Path $Root 'runs\first_test'
$logDir = Join-Path $Root 'runs\chain_logs'
$logFile = Join-Path $logDir 'hetero_screen.log'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

# Write-Host, not Write-Output: a logger must not put strings on the pipeline, or the
# surrounding function's return value becomes an array (this broke the 11-30 run).
function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $logFile -Value $line -Encoding utf8
}

# -File invocation passes "A,B" as one string, so split here to accept both forms
$Models = @($Models | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

Log "=== heterogeneous architecture screen: $($Models -join ', ') $Epochs epochs batch $Batch ==="

foreach ($m in $Models) {
    $runName = "HT_$m"
    $done = Join-Path $proj "$runName\weights\best.pt"
    if (-not (Test-Path $done)) {
        Log "training $runName ($Epochs epochs)"
        $ErrorActionPreference = 'Continue'
        & $py (Join-Path $Root 'src\train_hetero.py') --model $m --epochs $Epochs `
            --batch $Batch --workers $Workers --name $runName 2>&1 |
            Tee-Object -FilePath (Join-Path $logDir "$runName-train.log") | Out-Null
        $rc = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($rc -ne 0) {
            Log "$runName TRAINING FAILED (exit $rc)"
            Get-Content (Join-Path $logDir "$runName-train.log") -Tail 10 -ErrorAction SilentlyContinue |
                ForEach-Object { Log "   $_" }
            continue
        }
        Log "$runName training done"
    } else {
        Log "$runName already trained, skipping"
    }

    Log "evaluating $runName"
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\eval_custom.py') --weights $done --imgsz 1024,1280 `
        --tag $runName 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir "$runName-eval.log") | Out-Null
    $ErrorActionPreference = 'Stop'
    Get-Content (Join-Path $logDir "$runName-eval.log") -Tail 4 -ErrorAction SilentlyContinue |
        ForEach-Object { if ($_ -match 'mAP50') { Log "   $_" } }
}

Log '=== screening finished; singles in runs/audit/hetero_eval/custom_singles.json ==='
