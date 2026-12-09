# Overnight chain starting 01:00: P2 detection head, then a second round of label densification.
#
# Why these two, and why in this order.
#
#   Stage 1 -- YOLOv8l with a P2/4 detection head (yolov8l-p2.yaml).  Every historical gain came from
#   resolution or supervision, and the smallest objects in this task (knife median ~68 px, tool is
#   1.9% of instances) are exactly what a stride-4 feature map is for.  This is the only untested
#   ARCHITECTURAL axis left: the large-backbone experiments were about capacity, and they failed for
#   a reason that has nothing to do with the head (no X-ray pretraining).  A P2 head keeps the
#   EDS-1 backbone -- the thing that the large backbones lacked -- and only adds a finer output.
#
#   Stage 2 -- a second densification round using the stronger teacher (XD40, orig8 0.8003) at a
#   lower confidence floor.  Round 1 filled 520 boxes and gave the single model +0.81 mAP50 and
#   pressuretank +4.25, the only real gain of 12-08; a better teacher at a lower floor should find
#   more of the same kind of missing annotation.
#
# Evaluation uses the NEW protocol (评分口径v2): dual ground truth (orig8 / dense8) for single models,
# and paired 5-fold dense8 deltas for any ensemble change, because a raw score difference under 1.5
# points is inside the noise floor.
#
# ASCII-only on purpose: PowerShell 5.1 reads a BOM-less .ps1 as the ANSI code page.

param(
    [int]$P2Epochs = 40,
    [int]$Dense2Epochs = 30,
    [double]$Dense2Conf = 0.45,
    [string]$Report = '跨夜结果_20261209.md'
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
$log    = Join-Path $logDir 'overnight_1209.log'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Invoke-Train([string]$name, [string]$init, [string]$data, [int]$epochs, [int]$imgsz,
                      [int]$batch, [double]$lr, [double]$scale, [double]$mosaic, [int]$closeMosaic,
                      [int]$warmup) {
    Log "train $name | init=$init | data=$data | ${epochs}ep ${imgsz}px batch=$batch lr=$lr"
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\train_map50.py') `
        --weights $init --data $data --name $name --project $proj `
        --epochs $epochs --imgsz $imgsz --batch $batch --lr0 $lr --workers 2 --seed 0 `
        --cls 0.625 --box 7.5 --scale $scale --mosaic $mosaic --mixup 0.05 --fliplr 0.5 --flipud 0.5 `
        --erasing 0.4 --close-mosaic $closeMosaic --warmup-epochs $warmup --save-period 20 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir "$name-train.log") | Out-Null
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($rc -ne 0) { Log "$name TRAINING FAILED (exit $rc)"; return $false }
    $csv = Join-Path $proj "$name\results.csv"
    if (Test-Path $csv) {
        $rows = @(Import-Csv $csv)
        $b = [double](($rows | Sort-Object { [double]$_.'metrics/mAP50(B)' } -Descending |
                       Select-Object -First 1).'metrics/mAP50(B)')
        Log ("{0} finished: {1} epochs, best val mAP50 {2:N4}" -f $name, $rows.Count, $b)
    }
    return $true
}

function Invoke-Dual([string]$name, [int]$imgsz) {
    $w = Join-Path $proj "$name\weights\best_map50.pt"
    if (-not (Test-Path $w)) { Log "$name : no checkpoint, skip eval"; return }
    Log "dual-GT eval $name @$imgsz"
    $ErrorActionPreference = 'Continue'
    $out = & $py (Join-Path $Root 'src\eval_dual_gt.py') --weights $w --imgsz $imgsz --tag $name 2>&1
    $ErrorActionPreference = 'Stop'
    $out | Where-Object { $_ -match '^(===|8-class|class|drinkbottle|pressuretank|tool|knife)' } |
        ForEach-Object { Log "   $_" }
}

function Invoke-Fuse([string]$label, [string]$models, [string]$imgszMap) {
    Log "ensemble: $label"
    $ErrorActionPreference = 'Continue'
    $out = & $py (Join-Path $Root 'src\ensemble_eval.py') --models $models `
        --imgsz-map $imgszMap --iou-grid '0.5,0.55' 2>&1
    $ErrorActionPreference = 'Stop'
    @($out | Where-Object { $_ -match 'FUSED' }) | ForEach-Object { Log "   $_" }
}

Log '=== overnight chain: P2 head, then densification round 2 ==='

# ---------------- Stage 1: P2 detection head ----------------
$p2yaml = Join-Path $Root 'weights\yolov8l-p2.yaml'
if (Test-Path $p2yaml) {
    if (Invoke-Train -name 'P2_dense' -init $p2yaml -data (Join-Path $Root 'data\yolo_x_dense\data.yaml') `
            -epochs $P2Epochs -imgsz 1024 -batch 4 -lr 0.0008 -scale 0.3 -mosaic 0.5 `
            -closeMosaic 10 -warmup 3) {
        Invoke-Dual -name 'P2_dense' -imgsz 1024
        $ep = Join-Path $Root 'src\ensemble_eval.py'
        $src = [System.IO.File]::ReadAllText($ep, [System.Text.Encoding]::UTF8)
        if ($src -notmatch '"P2"') {
            $src = $src.Replace('    "SOUP": ROOT / "weights/soup_S1S3T1.pt",',
                '    "SOUP": ROOT / "weights/soup_S1S3T1.pt",' + "`r`n" +
                '    "P2": ROOT / "runs/first_test/P2_dense/weights/best_map50.pt",')
            [System.IO.File]::WriteAllText($ep, $src, (New-Object System.Text.UTF8Encoding($false)))
        }
        Invoke-Fuse -label 'P2 as 8th member' -models 'F,B,H1,D,G,P2,S2,SOUP' `
            -imgszMap 'F=1280,B=1280,S2=1280,SOUP=1280,P2=1024'
        Invoke-Fuse -label 'P2 replaces G' -models 'F,B,H1,D,P2,S2,SOUP' `
            -imgszMap 'F=1280,B=1280,S2=1280,SOUP=1280,P2=1024'
    }
} else {
    Log "missing $p2yaml -- stage 1 skipped"
}

# ---------------- Stage 2: densification round 2 ----------------
$teacher = Join-Path $proj 'XD_dense40\weights\best_map50.pt'
if (Test-Path $teacher) {
    Log "densification round 2: teacher XD_dense40, conf $Dense2Conf"
    $ErrorActionPreference = 'Continue'
    $out = & $py (Join-Path $Root 'src\fill_train_label_gaps.py') --conf $Dense2Conf `
        --classes 'drinkbottle,pressuretank' --weights $teacher `
        --out 'data/yolo_x_dense2' --cache 'runs/audit/gap_fill_preds_r2.json' 2>&1
    $ErrorActionPreference = 'Stop'
    $out | Where-Object { $_ -match 'boxes added|images that would|total added|->' } |
        ForEach-Object { Log "   $_" }

    if (Invoke-Train -name 'Dense2_40' -init (Join-Path $Root 'weights\yolov8_eds1.pt') `
            -data (Join-Path $Root 'data\yolo_x_dense2\data.yaml') -epochs $Dense2Epochs `
            -imgsz 1024 -batch 6 -lr 0.0008 -scale 0.3 -mosaic 0.5 -closeMosaic 10 -warmup 3) {
        Invoke-Dual -name 'Dense2_40' -imgsz 1024
    }
} else {
    Log "missing teacher $teacher -- stage 2 skipped"
}

Log '=== chain finished; rebuilding the scoreboard under protocol v2 ==='
$ErrorActionPreference = 'Continue'
& $py (Join-Path $Root 'src\metric_protocol_v2.py') 2>&1 |
    Where-Object { $_ -match 'run|2026120|mean fold' } | Select-Object -Last 14 |
    ForEach-Object { Log "   $_" }
$ErrorActionPreference = 'Stop'

Log "report -> $Report (see runs/chain_logs/overnight_1209.log for the full transcript)"
