# Corrected daytime chain: P2 head WITH backbone transfer, then densification round 2.
#
# What the overnight run got wrong, and why this repeats it properly:
#
#   1. P2 was trained from `yolov8l-p2.yaml` alone.  Passing a yaml to --weights builds a RANDOMLY
#      initialised model -- the same cold-start mistake that invalidated the HR result.  The measured
#      0.6671 therefore describes "P2 from scratch, 40 epochs", not the architecture.  Verified fix:
#      `YOLO(yaml).load(eds1.pt)` transfers 419/725 tensors, and a 1-epoch smoke run reaches
#      mAP50 0.204 versus ~0.026 for the random start, so the backbone really is transferred now.
#
#   2. The densification script ignored its own --out flag and wrote round-2 labels over the round-1
#      dataset, then the chain pointed at a directory that was never created.  Fixed; round 2 now
#      writes to data/yolo_x_dense2 and the round-1 directory is left alone.
#
# Both stages are re-run from scratch under the corrected code.  Evaluation stays on protocol v2:
# dual ground truth for single models, paired 5-fold dense8 deltas for ensemble changes.
#
# ASCII-only (PowerShell 5.1 reads a BOM-less .ps1 as ANSI).

param(
    [int]$P2Epochs = 40,
    [int]$Dense2Epochs = 30,
    [double]$Dense2Conf = 0.45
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
$log    = Join-Path $logDir 'daytime_1209.log'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Invoke-Train([string]$name, [string]$init, [string]$initFrom, [string]$data, [int]$epochs,
                      [int]$imgsz, [int]$batch, [double]$lr, [double]$scale, [double]$mosaic,
                      [int]$closeMosaic, [int]$warmup) {
    Log "train $name | init=$init | init-from=$initFrom | ${epochs}ep ${imgsz}px batch=$batch"
    $argv = @('--weights', $init, '--data', $data, '--name', $name, '--project', $proj,
              '--epochs', $epochs, '--imgsz', $imgsz, '--batch', $batch, '--lr0', $lr,
              '--workers', '2', '--seed', '0', '--cls', '0.625', '--box', '7.5',
              '--scale', $scale, '--mosaic', $mosaic, '--mixup', '0.05', '--fliplr', '0.5',
              '--flipud', '0.5', '--erasing', '0.4', '--close-mosaic', $closeMosaic,
              '--warmup-epochs', $warmup, '--save-period', '20')
    if ($initFrom) { $argv += @('--init-from', $initFrom) }
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\train_map50.py') @argv 2>&1 |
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
    if (-not (Test-Path $w)) { Log "$name : no checkpoint"; return }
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

Log '=== daytime chain: corrected P2 (with backbone transfer) then densification round 2 ==='

# ---------------- Stage 1: P2 with EDS backbone ----------------
if (Invoke-Train -name 'P2_eds' -init (Join-Path $Root 'weights\yolov8l-p2.yaml') `
        -initFrom (Join-Path $Root 'weights\yolov8_eds1.pt') `
        -data (Join-Path $Root 'data\yolo_x_dense\data.yaml') `
        -epochs $P2Epochs -imgsz 1024 -batch 4 -lr 0.0008 -scale 0.3 -mosaic 0.5 `
        -closeMosaic 10 -warmup 3) {
    Invoke-Dual -name 'P2_eds' -imgsz 1024
    $ep = Join-Path $Root 'src\ensemble_eval.py'
    $src = [System.IO.File]::ReadAllText($ep, [System.Text.Encoding]::UTF8)
    if ($src -notmatch '"P2EDS"') {
        $src = $src.Replace('    "SOUP": ROOT / "weights/soup_S1S3T1.pt",',
            '    "SOUP": ROOT / "weights/soup_S1S3T1.pt",' + "`r`n" +
            '    "P2EDS": ROOT / "runs/first_test/P2_eds/weights/best_map50.pt",')
        [System.IO.File]::WriteAllText($ep, $src, (New-Object System.Text.UTF8Encoding($false)))
    }
    Invoke-Fuse -label 'P2_eds as 8th member' -models 'F,B,H1,D,G,P2EDS,S2,SOUP' `
        -imgszMap 'F=1280,B=1280,S2=1280,SOUP=1280,P2EDS=1024'
    Invoke-Fuse -label 'P2_eds replaces G' -models 'F,B,H1,D,P2EDS,S2,SOUP' `
        -imgszMap 'F=1280,B=1280,S2=1280,SOUP=1280,P2EDS=1024'
}

# ---------------- Stage 2: densification round 2 ----------------
$teacher = Join-Path $proj 'XD_dense40\weights\best_map50.pt'
if (Test-Path $teacher) {
    Log "densification round 2 -> data/yolo_x_dense2 (teacher XD_dense40, conf $Dense2Conf)"
    $ErrorActionPreference = 'Continue'
    $out = & $py (Join-Path $Root 'src\fill_train_label_gaps.py') --conf $Dense2Conf `
        --classes 'drinkbottle,pressuretank' --weights $teacher `
        --out 'data/yolo_x_dense2' --cache 'runs/audit/gap_fill_preds_r2.json' 2>&1
    $ErrorActionPreference = 'Stop'
    $out | Where-Object { $_ -match 'boxes added|images that would|total added|-> ' } |
        ForEach-Object { Log "   $_" }

    if (Test-Path (Join-Path $Root 'data\yolo_x_dense2\data.yaml')) {
        if (Invoke-Train -name 'Dense2_40' -init (Join-Path $Root 'weights\yolov8_eds1.pt') `
                -initFrom '' -data (Join-Path $Root 'data\yolo_x_dense2\data.yaml') `
                -epochs $Dense2Epochs -imgsz 1024 -batch 6 -lr 0.0008 -scale 0.3 -mosaic 0.5 `
                -closeMosaic 10 -warmup 3) {
            Invoke-Dual -name 'Dense2_40' -imgsz 1024
        }
    } else {
        Log 'round-2 dataset was not created; stage 2 skipped'
    }
} else {
    Log "missing teacher $teacher"
}

Log '=== rebuilding the scoreboard under protocol v2 ==='
$ErrorActionPreference = 'Continue'
& $py (Join-Path $Root 'src\metric_protocol_v2.py') 2>&1 |
    Where-Object { $_ -match '2026121|2026120|mean fold' } | Select-Object -Last 8 |
    ForEach-Object { Log "   $_" }
$ErrorActionPreference = 'Stop'
Log '=== daytime chain finished ==='
