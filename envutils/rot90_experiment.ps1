# Rotation + occlusion augmentation experiment, launched on top of the A/B winner.
#
# Rationale, from this project's own measurements:
#   * aspect-ratio p90 / max: umbrella 4.30 / 7.85, glassbottle 3.00 / 8.72,
#     knife 3.49 / 7.30 -- elongated objects whose appearance depends heavily on
#     orientation
#   * X-ray baggage arrives on the belt in an arbitrary orientation, yet every model
#     trained so far used only flipud; `degrees` was hard-wired to 0 in the trainer
#   * `erasing` simulates one object occluding another, which our co-occurrence audit
#     showed is the normal case (pressuretank appears with glassbottle in 59.6% of
#     images, umbrella 50.5%, laptop 49.9%)
#
# Design: same init, same epochs, same everything, only degrees/erasing change.
#   R0 : the A/B winner re-run with degrees=0,  erasing=0.0   (control)
#   R1 : the A/B winner re-run with degrees=90, erasing=0.2   (treatment)
# Run R0 only if the A/B winner has no stored checkpoint with these exact settings;
# otherwise reuse the A/B run itself as the control and skip R0 to save an hour.
#
#   powershell -ExecutionPolicy Bypass -File envutils\rot90_experiment.ps1 -Base X1_ext -ReuseBaseAsControl
#   powershell -ExecutionPolicy Bypass -File envutils\rot90_experiment.ps1 -Base X1_ext -Epochs 12
#
# ASCII-only on purpose (PowerShell 5.1 reads BOM-less .ps1 as the ANSI code page).

param(
    [ValidateSet('X0_ctrl', 'X1_ext')]
    [string]$Base = 'X1_ext',
    [int]$Epochs = 15,
    [double]$Degrees = 90,
    [double]$Erasing = 0.2,
    [switch]$ReuseBaseAsControl,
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

$dataOf = @{ 'X0_ctrl' = 'data\yolo_night75b\data.yaml'; 'X1_ext' = 'data\yolo_ext\data.yaml' }
$data = Join-Path $Root $dataOf[$Base]
if (-not (Test-Path $data)) { Write-Output "missing data.yaml for $Base : $data"; exit 1 }

$runName = "R1_$($Base)_rot$([int]$Degrees)"

function Stamp([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Output $line
    Add-Content -Path (Join-Path $logDir 'rot90_experiment.log') -Value $line -Encoding utf8
}

Stamp "base=$Base data=$($dataOf[$Base]) epochs=$Epochs degrees=$Degrees erasing=$Erasing"

if (-not $SkipTrain) {
    $done = Join-Path $proj "$runName\weights\best_map50.pt"
    if (Test-Path $done) {
        Stamp "$runName already trained, skipping"
    } else {
        Stamp "training $runName (rotation $Degrees deg, erasing $Erasing)"
        $ErrorActionPreference = 'Continue'
        & $py (Join-Path $Root 'src\train_map50.py') `
            --weights $init --data $data --name $runName --project $proj `
            --epochs $Epochs --imgsz 1024 --batch 6 --lr0 0.0008 --workers 8 --seed 0 `
            --cls 0.625 --box 7.5 --scale 0.5 --mosaic 0.8 --mixup 0.05 --flipud 0.5 `
            --degrees $Degrees --erasing $Erasing `
            --close-mosaic 5 --warmup-epochs 2 --save-period 50 2>&1 |
            Tee-Object -FilePath (Join-Path $logDir "$runName-train.log") | Out-Null
        $rc = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($rc -ne 0) {
            Stamp "$runName training FAILED (exit $rc)"
            Get-Content (Join-Path $logDir "$runName-train.log") -Tail 15 |
                ForEach-Object { Stamp "  $_" }
            exit 1
        }
        Stamp "$runName training done"
    }
}

# ---------------------------------------------------------------- evaluation
$targets = @()
if ($ReuseBaseAsControl) {
    $targets += @{ name = $Base; note = 'control (degrees=0, from the A/B run)' }
} else {
    $targets += @{ name = "R0_${Base}_norot"; note = 'control (degrees=0)' }
}
$targets += @{ name = $runName; note = "treatment (degrees=$Degrees, erasing=$Erasing)" }

$rows = @()
foreach ($t in $targets) {
    $w = Join-Path $proj "$($t.name)\weights\best_map50.pt"
    if (-not (Test-Path $w)) { Stamp "$($t.name): no weights, skipped"; continue }
    foreach ($sz in $Resolutions) {
        $tag = "$($t.name)_single_$sz"
        Stamp "evaluating $tag"
        $ErrorActionPreference = 'Continue'
        & $py (Join-Path $Root 'src\evaluate.py') --weights $w --data $data --tag $tag `
            --imgsz $sz --batch 4 --skip-cm --square --augment 2>&1 |
            Tee-Object -FilePath (Join-Path $logDir "$tag.log") | Out-Null
        $ErrorActionPreference = 'Stop'
        $jf = Join-Path $proj "$($t.name)\metrics_$tag.json"
        if (Test-Path $jf) {
            $j = Get-Content $jf -Raw -Encoding utf8 | ConvertFrom-Json
            $rows += [pscustomobject]@{
                run = $t.name; note = $t.note; imgsz = $sz; mAP50 = [double]$j.mAP50
                knife = [double]$j.per_class.knife.ap50
                tool = [double]$j.per_class.tool.ap50
                drink = [double]$j.per_class.drinkbottle.ap50
                umbrella = [double]$j.per_class.umbrella.ap50
            }
            Stamp ("  {0} @{1}: mAP50 {2:N4}  knife {3:N4}  tool {4:N4}  drink {5:N4}  umbrella {6:N4}" -f `
                $t.name, $sz, [double]$j.mAP50, [double]$j.per_class.knife.ap50, `
                [double]$j.per_class.tool.ap50, [double]$j.per_class.drinkbottle.ap50, `
                [double]$j.per_class.umbrella.ap50)
        }
    }
}

if ($rows.Count -ge 2) {
    $best = @{}
    foreach ($row in $rows) {
        if (-not $best.ContainsKey($row.run) -or $row.mAP50 -gt $best[$row.run].mAP50) { $best[$row.run] = $row }
    }
    $ctrl = $best[$targets[0].name]; $treat = $best[$runName]
    if ($ctrl -and $treat) {
        Stamp '=== rotation experiment summary ==='
        Stamp ("  overall  : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $ctrl.mAP50, $treat.mAP50, ($treat.mAP50 - $ctrl.mAP50))
        Stamp ("  knife    : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $ctrl.knife, $treat.knife, ($treat.knife - $ctrl.knife))
        Stamp ("  umbrella : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $ctrl.umbrella, $treat.umbrella, ($treat.umbrella - $ctrl.umbrella))
        Stamp ("  tool     : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $ctrl.tool, $treat.tool, ($treat.tool - $ctrl.tool))
        $ok = ($treat.mAP50 -gt $ctrl.mAP50)
        Stamp ("  verdict  : {0}" -f $(if ($ok) { 'rotation HELPS overall' } else { 'rotation does not help overall' }))
    }
    $rows | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $logDir 'rot90_experiment.json') -Encoding utf8
}
