# Attack drinkbottle: mine the misses, oversample those images, retrain, compare.
#
# Why drinkbottle and not another augmentation sweep: it is the weakest class (AP 0.65
# against an 8-class mean of 0.865) and its failure mode is measured, not guessed --
# on the validation split 60 of 148 instances are missed outright while only 2 are
# misclassified.  The model does not confuse bottles with something else; it does not
# see them.  Of the levers left, the only one aimed at that specific behaviour is
# showing the model the images where it happens, more often.
#
# Steps:
#   1. mine_hard_examples.py : run a strong model over the TRAINING images and record
#                              every ground-truth box it fails to cover
#   2. build_hard_oversample.py : add extra copies of only those images
#   3. retrain from the same EDS-1 init, same epochs, same augmentation
#   4. compare against X0_ctrl (same recipe, no extra copies) on drinkbottle AP AND
#      overall AP -- both must improve, otherwise it is the same trap as the external
#      data run, which bought +6 tool points and lost 7 knife points
#
#   powershell -ExecutionPolicy Bypass -File envutils\drinkbottle_experiment.ps1
#   powershell -ExecutionPolicy Bypass -File envutils\drinkbottle_experiment.ps1 -SkipMine
#
# ASCII-only on purpose (PowerShell 5.1 reads BOM-less .ps1 as the ANSI code page).

param(
    [string]$Spotter = 'runs\first_test\S3_semi_round2\weights\best_map50.pt',
    [int]$SpotterImgsz = 1280,
    [string]$Class = 'drinkbottle',
    [int]$Repeat = 3,
    [int]$Epochs = 25,
    [switch]$SkipMine,
    [switch]$SkipTrain,
    [int[]]$Resolutions = @(1024)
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
$runName = "H1hard_$Class"
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Stamp([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Output $line
    Add-Content -Path (Join-Path $logDir 'drinkbottle_experiment.log') -Value $line -Encoding utf8
}

# ---------------------------------------------------------------- 1. mine
if (-not $SkipMine) {
    Stamp "mining hard examples with $Spotter at $SpotterImgsz"
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\mine_hard_examples.py') --weights (Join-Path $Root $Spotter) `
        --imgsz $SpotterImgsz --conf 0.05 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir 'mine_hard_examples.log') | Out-Null
    $ErrorActionPreference = 'Stop'
    if ($LASTEXITCODE -ne 0) { Stamp 'mining FAILED'; exit 1 }
    Stamp 'mining done'
}

# ---------------------------------------------------------------- 2. build
Stamp "building oversampled set for $Class (repeat $Repeat)"
$ErrorActionPreference = 'Continue'
& $py (Join-Path $Root 'src\build_hard_oversample.py') --class $Class --repeat $Repeat 2>&1 |
    Tee-Object -FilePath (Join-Path $logDir 'build_hard_oversample.log') | Out-Null
$ErrorActionPreference = 'Stop'
if ($LASTEXITCODE -ne 0) { Stamp 'build FAILED'; exit 1 }

$yamlGen = Join-Path $Root 'src\make_dataset_yaml.py'
$ErrorActionPreference = 'Continue'
& $py $yamlGen --base yolo_night75b --extra yolo_hard --out yolo_hard 2>&1 |
    Tee-Object -FilePath (Join-Path $logDir 'make_dataset_yaml.log') | Out-Null
$ErrorActionPreference = 'Stop'
if ($LASTEXITCODE -ne 0) { Stamp 'yaml generation FAILED'; exit 1 }
Stamp 'data/yolo_hard/data.yaml written'

# ---------------------------------------------------------------- 3. train
if (-not $SkipTrain) {
    $done = Join-Path $proj "$runName\weights\best_map50.pt"
    $runDir = Join-Path $proj $runName
    # a previous attempt may abort after creating the run directory (bad yaml, missing
    # dataset, ...).  ultralytics refuses to reuse a non-empty run dir, so clear it when
    # it holds no checkpoint -- never delete a run that actually trained.
    if ((Test-Path $runDir) -and -not (Test-Path $done)) {
        $hasCkpt = @(Get-ChildItem (Join-Path $runDir 'weights') -Filter *.pt -ErrorAction SilentlyContinue).Count -gt 0
        if (-not $hasCkpt) {
            Remove-Item $runDir -Recurse -Force
            Stamp "cleared stale run dir $runName (no checkpoint inside)"
        }
    }
    if (Test-Path $done) {
        Stamp "$runName already trained, skipping"
    } else {
        Stamp "training $runName ($Epochs epochs, oversampled hard images)"
        $ErrorActionPreference = 'Continue'
        & $py (Join-Path $Root 'src\train_map50.py') `
            --weights $init --data (Join-Path $Root 'data\yolo_hard\data.yaml') `
            --name $runName --project $proj `
            --epochs $Epochs --imgsz 1024 --batch 6 --lr0 0.0008 --workers 8 --seed 0 `
            --cls 0.625 --box 7.5 --scale 0.3 --mosaic 0.5 --mixup 0.05 --flipud 0.5 `
            --close-mosaic 6 --warmup-epochs 2 --save-period 50 2>&1 |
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

# ---------------------------------------------------------------- 4. evaluate
$targets = @(
    @{ name = 'X0_ctrl'; note = 'control (no oversampling, 15 ep)' },
    @{ name = $runName; note = "hard-image oversampling for $Class" }
)
$rows = @()
$dataFor = @{ 'X0_ctrl' = 'data\yolo_night75b\data.yaml'; $runName = 'data\yolo_hard\data.yaml' }
foreach ($t in $targets) {
    $w = Join-Path $proj "$($t.name)\weights\best_map50.pt"
    if (-not (Test-Path $w)) { Stamp "$($t.name): no weights, skipped"; continue }
    $data = Join-Path $Root $dataFor[$t.name]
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
                run = $t.name; imgsz = $sz; mAP50 = [double]$j.mAP50
                drink = [double]$j.per_class.drinkbottle.ap50
                glass = [double]$j.per_class.glassbottle.ap50
                tool = [double]$j.per_class.tool.ap50
                knife = [double]$j.per_class.knife.ap50
            }
            Stamp ("  {0} @{1}: mAP50 {2:N4}  drinkbottle {3:N4}  glassbottle {4:N4}  tool {5:N4}  knife {6:N4}" -f `
                $t.name, $sz, [double]$j.mAP50, [double]$j.per_class.drinkbottle.ap50, `
                [double]$j.per_class.glassbottle.ap50, [double]$j.per_class.tool.ap50, `
                [double]$j.per_class.knife.ap50)
        }
    }
}

if ($rows.Count -ge 2) {
    $a = ($rows | Where-Object { $_.run -eq 'X0_ctrl' } | Sort-Object mAP50 -Descending)[0]
    $b = ($rows | Where-Object { $_.run -eq $runName } | Sort-Object mAP50 -Descending)[0]
    if ($a -and $b) {
        Stamp '=== drinkbottle experiment summary ==='
        Stamp ("  overall     : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $a.mAP50, $b.mAP50, ($b.mAP50 - $a.mAP50))
        Stamp ("  drinkbottle : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $a.drink, $b.drink, ($b.drink - $a.drink))
        Stamp ("  glassbottle : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $a.glass, $b.glass, ($b.glass - $a.glass))
        Stamp ("  tool        : {0:N4} -> {1:N4}  ({2:+0.0000;-0.0000})" -f $a.tool, $b.tool, ($b.tool - $a.tool))
        $okA = $b.drink -gt $a.drink
        $okB = $b.mAP50 -gt $a.mAP50
        Stamp ("  verdict     : {0}" -f $(if ($okA -and $okB) { 'HELPS on both criteria' } elseif ($okA) { 'improves drinkbottle but loses overall' } else { 'does not help' }))
    }
    $rows | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $logDir 'drinkbottle_experiment.json') -Encoding utf8
    Stamp ("-> " + (Join-Path $logDir 'drinkbottle_experiment.json'))
}
