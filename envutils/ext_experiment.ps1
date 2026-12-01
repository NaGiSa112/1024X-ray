# Controlled A/B: does OPIXray data help the weak classes?
#
# Question: knife has 399 boxes and tool 378 in the base set; OPIXray adds 5015 knife
# and 3904 tool boxes of REAL annotated airport-security data.  Does that help, and does
# it hurt anything else?
#
# Design (only one variable changes):
#   X0_ctrl : yolo_night75b alone                  15 epochs, EDS-1 init
#   X1_ext  : yolo_night75b + OPIXray (14513 img)  15 epochs, EDS-1 init
# Same init, same epochs, same augmentation, same val split (489 images).
#
# Why a control run is mandatory: without it, any difference could be attributed to the
# 2.6x more images, not to the external data itself.  The earlier sample-weighting and
# copy-paste experiments were both judged without proper controls and both misled.
#
# Acceptance: X1 must beat X0 on the overall AP50 AND on knife/tool per-class AP50.
# Single-model comparison only -- the 2026-11-25 ensemble-selection episode showed that
# picking among configurations on this 489-image split does not transfer online.
#
#   powershell -ExecutionPolicy Bypass -File envutils\ext_experiment.ps1
#   powershell -ExecutionPolicy Bypass -File envutils\ext_experiment.ps1 -SkipTrain
#
# ASCII-only on purpose (PowerShell 5.1 reads BOM-less .ps1 as the ANSI code page).

param(
    [int]$Epochs = 15,
    [switch]$SkipTrain,
    [int[]]$Resolutions = @(1024, 1280)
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
$init   = Join-Path $Root 'weights\yolov8_eds1.pt'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Stamp([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Output $line
    Add-Content -Path (Join-Path $logDir 'ext_experiment.log') -Value $line -Encoding utf8
}

$runs = @(
    @{ name = 'X0_ctrl'; data = 'data\yolo_night75b\data.yaml'; note = 'base only (5628 img)' },
    @{ name = 'X1_ext';  data = 'data\yolo_ext\data.yaml';      note = 'base + OPIXray (14513 img)' }
)

if (-not $SkipTrain) {
    foreach ($r in $runs) {
        $done = Join-Path $proj "$($r.name)\weights\best_map50.pt"
        if (Test-Path $done) { Stamp "$($r.name) already trained, skipping"; continue }
        Stamp "training $($r.name) -- $($r.note), $Epochs epochs"
        $ErrorActionPreference = 'Continue'
        & $py (Join-Path $Root 'src\train_map50.py') `
            --weights $init --data (Join-Path $Root $r.data) --name $r.name --project $proj `
            --epochs $Epochs --imgsz 1024 --batch 6 --lr0 0.0008 --workers 8 --seed 0 `
            --cls 0.625 --box 7.5 --scale 0.5 --mosaic 0.8 --mixup 0.05 --flipud 0.5 `
            --close-mosaic 5 --warmup-epochs 2 --save-period 50 2>&1 |
            Tee-Object -FilePath (Join-Path $logDir "$($r.name)-train.log") | Out-Null
        $rc = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($rc -ne 0) {
            Stamp "$($r.name) training FAILED (exit $rc)"
            Get-Content (Join-Path $logDir "$($r.name)-train.log") -Tail 12 |
                ForEach-Object { Stamp "  $_" }
            continue
        }
        Stamp "$($r.name) training done"
    }
}

# ---------------------------------------------------------------- evaluation
$rows = @()
foreach ($r in $runs) {
    $w = Join-Path $proj "$($r.name)\weights\best_map50.pt"
    if (-not (Test-Path $w)) { Stamp "$($r.name): no weights, skipped"; continue }
    $best = $null
    foreach ($sz in $Resolutions) {
        $tag = "$($r.name)_single_$sz"
        Stamp "evaluating $tag"
        $ErrorActionPreference = 'Continue'
        & $py (Join-Path $Root 'src\evaluate.py') --weights $w --data (Join-Path $Root $r.data) `
            --tag $tag --imgsz $sz --batch 4 --skip-cm --square --augment 2>&1 |
            Tee-Object -FilePath (Join-Path $logDir "$tag.log") | Out-Null
        $ErrorActionPreference = 'Stop'
        $jf = Join-Path $proj "$($r.name)\metrics_$tag.json"
        if (Test-Path $jf) {
            $j = Get-Content $jf -Raw -Encoding utf8 | ConvertFrom-Json
            $rec = [pscustomobject]@{
                run = $r.name; imgsz = $sz; mAP50 = [double]$j.mAP50
                knife = [double]$j.per_class.knife.ap50
                tool = [double]$j.per_class.tool.ap50
                drink = [double]$j.per_class.drinkbottle.ap50
                glass = [double]$j.per_class.glassbottle.ap50
            }
            $rows += $rec
            Stamp ("  {0} @{1}: mAP50 {2:N4}  knife {3:N4}  tool {4:N4}  drinkbottle {5:N4}  glassbottle {6:N4}" -f `
                $r.name, $sz, $rec.mAP50, $rec.knife, $rec.tool, $rec.drink, $rec.glass)
            if (-not $best -or $rec.mAP50 -gt $best.mAP50) { $best = $rec }
        } else { Stamp "  $tag : no metrics" }
    }
    if ($best) { Stamp ("BEST for {0}: @{1} mAP50 {2:N4}" -f $best.run, $best.imgsz, $best.mAP50) }
}

if ($rows.Count -ge 2) {
    Stamp '=== A/B summary (best resolution per run) ==='
    $bestByRun = @{}
    foreach ($row in $rows) {
        if (-not $bestByRun.ContainsKey($row.run) -or $row.mAP50 -gt $bestByRun[$row.run].mAP50) {
            $bestByRun[$row.run] = $row
        }
    }
    $a = $bestByRun['X0_ctrl']; $b = $bestByRun['X1_ext']
    if ($a -and $b) {
        Stamp ("  overall : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $a.mAP50, $b.mAP50, ($b.mAP50 - $a.mAP50))
        Stamp ("  knife   : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $a.knife, $b.knife, ($b.knife - $a.knife))
        Stamp ("  tool    : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $a.tool, $b.tool, ($b.tool - $a.tool))
        Stamp ("  drink   : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $a.drink, $b.drink, ($b.drink - $a.drink))
        $ok = ($b.mAP50 -gt $a.mAP50) -and ($b.knife -ge $a.knife) -and ($b.tool -ge $a.tool)
        Stamp ("  verdict : {0}" -f $(if ($ok) { 'external data HELPS (all three criteria)' } else { 'does NOT meet all criteria' }))
    }
    $rows | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $logDir 'ext_experiment.json') -Encoding utf8
    Stamp ("-> " + (Join-Path $logDir 'ext_experiment.json'))
}
