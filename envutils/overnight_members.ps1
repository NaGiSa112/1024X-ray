# Overnight project: can a heterogeneous architecture (YOLO11) join the ensemble?
#
# Context. The submitted model is 7 members at local mAP50 0.8489 (online 77.312):
#   F, B, H1, D, G, S2, S3   with F/B/S2/S3 inferred at 1280 and H1/D/G at 1024.
# Every lever tried on 2026-11-25 and 2026-11-30 returned zero or negative:
#   greedy member selection  : +1.34 local  -> -0.26 ONLINE (selection overfitting)
#   external OPIXray data    : -0.85 overall, -7.2 knife
#   rotation + erasing aug   : -2.81 overall
#   drinkbottle oversampling : drinkbottle -2.36
# The one positive precedent is architectural: H1 (HGNetV2 backbone, single-model 0.7566,
# the WEAKEST member) contributes +1.15 to the fusion purely because its errors are
# decorrelated.  YOLO11 uses C3k2 + C2PSA attention and no C2f, a deeper difference than
# a different backbone, so it is the one remaining lever with a positive precedent.
#
# Method, deliberately narrow to stay honest on a 489-image split:
#   * every candidate is judged FIRST as a single model (selection-free, trustworthy)
#   * only a pre-specified set of fusion hypotheses is tested -- no greedy search, since
#     100+ trials on this split produced an improvement that reversed online
#   * export happens only when the fused score beats 0.8489 by more than 0.10
#
# Schedule (starts at 00:00, all times approximate):
#   00:00  stage 1  Y11_semi_b : continue YOLO11l from its ep13 checkpoint, 20 epochs
#   01:45  stage 2  evaluate it at 1024 and 1280
#   02:00  stage 3  Y11X_semi  : YOLO11x (57M) from COCO, 20 epochs
#   04:30  stage 4  evaluate it
#   04:45  stage 5  fusion hypotheses H1/H2/H3 (at most three, pre-specified)
#   05:05  stage 6  export if it clears the margin, then validate
#   05:35  stage 7  write the morning report
#
#   powershell -ExecutionPolicy Bypass -File envutils\overnight_members.ps1
#   powershell -ExecutionPolicy Bypass -File envutils\overnight_members.ps1 -StartAt 00:00
#
# ASCII-only on purpose (PowerShell 5.1 reads BOM-less .ps1 as the ANSI code page; a
# Chinese path inside this file would be mangled into E:\X<garbage>).

param(
    [string]$StartAt = '00:00',
    [int]$EpochsB = 20,
    [int]$EpochsX = 20,
    [double]$Baseline = 0.8489,
    [double]$Margin = 0.10,
    [switch]$NoWait,
    [switch]$IncludeX
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_CONFIG_DIR = Join-Path $Root '.ultralytics'
$env:TMP = Join-Path $Root '.tmp'
$env:TEMP = $env:TMP
$env:OMP_NUM_THREADS = '1'          # fewer OpenCV allocations; OOM killed two runs on 11-30

$py      = Join-Path $Root '.venv\Scripts\python.exe'
$proj    = Join-Path $Root 'runs\first_test'
$logDir  = Join-Path $Root 'runs\chain_logs'
$dataSem = Join-Path $Root 'data\yolo_semi2\data.yaml'
$logFile = Join-Path $logDir 'overnight_members.log'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    # Write-Host, NOT Write-Output: a function that logs must not put strings on the
    # pipeline, or its return value becomes an array and callers get null entries.
    Write-Host $line
    Add-Content -Path $logFile -Value $line -Encoding utf8
}

function Wait-Until([string]$hhmm) {
    $target = [datetime]::ParseExact($hhmm, 'HH:mm', $null)
    if ($target -lt (Get-Date)) { $target = $target.AddDays(1) }
    $wait = ($target - (Get-Date)).TotalSeconds
    if ($wait -gt 0) {
        Log ("waiting until {0:HH:mm} ({1:N0} min)" -f $target, ($wait/60))
        Start-Sleep -Seconds ([int]$wait)
    }
}

# a previous run may have aborted after creating the directory; ultralytics refuses to
# reuse a non-empty run dir, and it must never delete a run that actually produced a
# checkpoint.
function Clear-StaleRun([string]$name) {
    $dir = Join-Path $proj $name
    if (-not (Test-Path $dir)) { return }
    $ckpt = @(Get-ChildItem (Join-Path $dir 'weights') -Filter *.pt -ErrorAction SilentlyContinue).Count
    if ($ckpt -eq 0) {
        try { Remove-Item $dir -Recurse -Force; Log "cleared stale run dir $name" }
        catch { Log "could not clear $name : $($_.Exception.Message)" }
    }
}

function Invoke-Train([string]$name, [string]$init, [int]$epochs, [double]$lr, [int]$batch) {
    $done = Join-Path $proj "$name\weights\best_map50.pt"
    if (Test-Path $done) { Log "$name already has a checkpoint, skipping training"; return $true }
    Clear-StaleRun $name
    Log "training $name  init=$init  epochs=$epochs  lr=$lr  batch=$batch  workers=2"
    $before = 'Continue'
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\train_map50.py') `
        --weights $init --data $dataSem --name $name --project $proj `
        --epochs $epochs --imgsz 1024 --batch $batch --lr0 $lr --workers 2 --seed 0 `
        --cls 0.625 --box 7.5 --scale 0.3 --mosaic 0.5 --mixup 0.05 --flipud 0.5 `
        --close-mosaic 6 --warmup-epochs 2 --save-period 10 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir "$name-train.log") | Out-Null
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($rc -ne 0) {
        Log "$name TRAINING FAILED (exit $rc)"
        Get-Content (Join-Path $logDir "$name-train.log") -Tail 12 -ErrorAction SilentlyContinue |
            ForEach-Object { Log "   $_" }
        return $false
    }
    Log "$name training finished"
    return $true
}

function Get-SingleScore([string]$name, [int]$imgsz) {
    $w = Join-Path $proj "$name\weights\best_map50.pt"
    if (-not (Test-Path $w)) { return $null }
    $tag = "$($name)_single_$imgsz"
    Log "evaluating $tag"
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\evaluate.py') --weights $w --data $dataSem --tag $tag `
        --imgsz $imgsz --batch 4 --skip-cm --square --augment 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir "$tag.log") | Out-Null
    $ErrorActionPreference = 'Stop'
    $jf = Join-Path $proj "$name\metrics_$tag.json"
    if (-not (Test-Path $jf)) { Log "  $tag : no metrics"; return $null }
    $j = Get-Content $jf -Raw -Encoding utf8 | ConvertFrom-Json
    $rec = [pscustomobject]@{
        model = $name; imgsz = $imgsz; mAP50 = [double]$j.mAP50
        drink = [double]$j.per_class.drinkbottle.ap50
        tool = [double]$j.per_class.tool.ap50
        knife = [double]$j.per_class.knife.ap50
        glass = [double]$j.per_class.glassbottle.ap50
        umbrella = [double]$j.per_class.umbrella.ap50
    }
    Log ("  {0} @{1}: mAP50 {2:N4}  drink {3:N4}  tool {4:N4}  knife {5:N4}  glass {6:N4}  umbrella {7:N4}" -f `
        $name, $imgsz, $rec.mAP50, $rec.drink, $rec.tool, $rec.knife, $rec.glass, $rec.umbrella)
    return $rec
}

function Invoke-Fusion([string]$label, [string]$models, [string]$imgszMap) {
    Log "fusion $label : $models   (imgsz $imgszMap)"
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\ensemble_eval.py') --models $models --imgsz-map $imgszMap `
        --iou-grid 0.5,0.55 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir "overnight-fusion-$label.log") | Out-Null
    $ErrorActionPreference = 'Stop'
    $run = Get-ChildItem (Join-Path $Root 'runs\audit\ensemble') -Directory |
           Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $cfg = Join-Path $run.FullName 'fusion_config.json'
    if (-not (Test-Path $cfg)) { Log "  $label : no fusion config"; return $null }
    $j = Get-Content $cfg -Raw -Encoding utf8 | ConvertFrom-Json
    Log ("  {0}: fused {1:N4}  (baseline {2:N4}, delta {3:+0.0000;-0.0000})" -f `
        $label, [double]$j.expected_mAP50, $Baseline, ([double]$j.expected_mAP50 - $Baseline))
    return [pscustomobject]@{ label = $label; models = ($j.models -join ',')
                              fused = [double]$j.expected_mAP50; cfg = $cfg }
}

# ---------------------------------------------------------------- run
Log "=== overnight members project starting (baseline $Baseline, margin $Margin) ==="
if (-not $NoWait) { Wait-Until $StartAt }

# preflight: never start while another training is alive (two runs shared a directory on
# 11-30 and produced a stuck process that could not be killed from this session)
$limit = (Get-Date).AddMinutes(45)
while ((Get-Date) -lt $limit) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
              Where-Object { $_.CommandLine -match 'train_map50' -and $_.CommandLine -notmatch 'spawn_main' })
    $freeVram = 0
    try {
        $raw = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits
        $freeVram = [int]($raw | Select-Object -First 1)
    } catch { $freeVram = 0 }
    if ($busy.Count -eq 0 -and $freeVram -ge 8500) { break }
    if ($busy.Count -gt 0) { Log "another training is active ($($busy.Count) process); waiting 3 min" }
    else { Log "only $freeVram MiB VRAM free (need 8500); waiting 3 min" }
    Start-Sleep -Seconds 180
}

$scores = @()
$fusion = @()

# ---- stage 1+2: YOLO11l continued from its ep13 checkpoint
$initB = Join-Path $proj 'Y11_semi\weights\best_map50.pt'
if (Test-Path $initB) {
    if (Invoke-Train -name 'Y11_semi_b' -init $initB -epochs $EpochsB -lr 0.0004 -batch 6) {
        foreach ($sz in 1024, 1280) {
            $r = Get-SingleScore -name 'Y11_semi_b' -imgsz $sz
            if ($r) { $scores += $r }
        }
    }
} else {
    Log "missing Y11_semi checkpoint; skipping stage 1+2"
}

# ---- stage 3+4: YOLO11x from COCO (57M params, larger than every current member)
$initX = Join-Path $Root 'weights\yolo11x_coco.pt'
if ($IncludeX -and (Test-Path $initX)) {
    if (Invoke-Train -name 'Y11X_semi' -init $initX -epochs $EpochsX -lr 0.0008 -batch 4) {
        foreach ($sz in 1024, 1280) {
            $r = Get-SingleScore -name 'Y11X_semi' -imgsz $sz
            if ($r) { $scores += $r }
        }
    }
} elseif (-not $IncludeX) {
    Log 'YOLO11x skipped (-IncludeX not set): only ~11 GB VRAM free while StableDiffusionWebUI holds 13 GB'
} else {
    Log 'missing yolo11x checkpoint; skipping stage 3+4'
}

if ($scores.Count -gt 0) {
    $scores | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $logDir 'overnight_singles.json') -Encoding utf8
    Log '=== single-model summary (selection-free, trustworthy) ==='
    $scores | Sort-Object mAP50 -Descending | ForEach-Object {
        Log ("  {0,-12} @{1,-5} {2:N4}" -f $_.model, $_.imgsz, $_.mAP50)
    }
    Log '  reference: S3 0.8160 | B 0.8007 | F 0.7873 | H1 0.7566 | RT-DETR 0.6456'
}

# ---- stage 5: pre-specified fusion hypotheses only
$baseModels = 'F,B,H1,D,G,S2,S3'
$baseMap = 'F=1280,B=1280,S2=1280,S3=1280'
$best = @{}
foreach ($r in $scores) {
    if (-not $best.ContainsKey($r.model) -or $r.mAP50 -gt $best[$r.model].mAP50) { $best[$r.model] = $r }
}
# a member must at least look like a detector worth voting with; below this the RT-DETR
# experience says the fusion loses more than it gains
$threshold = 0.74
$candidates = @()
foreach ($k in @('Y11_semi_b', 'Y11X_semi')) {
    if ($best.ContainsKey($k) -and $best[$k].mAP50 -ge $threshold) {
        $candidates += $k
    } elseif ($best.ContainsKey($k)) {
        Log ("{0} single {1:N4} below {2:N2}; excluded from fusion" -f $k, $best[$k].mAP50, $threshold)
    }
}

$keyOf = @{ 'Y11_semi_b' = 'Y11B'; 'Y11X_semi' = 'Y11X' }
foreach ($c in $candidates) {
    $key = $keyOf[$c]
    # H: replace G (weakest member, and a 1280 finetune of F, i.e. redundant lineage)
    $res = Invoke-Fusion -label "replaceG_$key" -models "F,B,H1,D,$key,S2,S3" `
                         -imgsz-map "$baseMap,$key=1280"
    if ($res) { $fusion += $res }
}
if ($candidates.Count -ge 2) {
    $better = ($candidates | Sort-Object { -$best[$_].mAP50 })[0]
    $key = $keyOf[$better]
    $res = Invoke-Fusion -label "add8_$key" -models "$baseModels,$key" -imgsz-map "$baseMap,$key=1280"
    if ($res) { $fusion += $res }
}

# ---- stage 6: export only when clearly better
if ($fusion.Count -gt 0) {
    $fusion | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $logDir 'overnight_fusion.json') -Encoding utf8
    $top = $fusion | Sort-Object fused -Descending | Select-Object -First 1
    Log ("best fusion {0} = {1:N4}  vs baseline {2:N4}" -f $top.label, $top.fused, $Baseline)
    if ($top.fused -gt ($Baseline + $Margin)) {
        Log "clears the margin; exporting"
        $out = Join-Path $Root 'results_test2_submit_y11.json'
        $ErrorActionPreference = 'Continue'
        & $py (Join-Path $Root 'src\export_fused.py') --config $top.cfg --batch 8 --out $out 2>&1 |
            Tee-Object -FilePath (Join-Path $logDir 'overnight-export.log') | Out-Null
        $ErrorActionPreference = 'Stop'
        if (Test-Path $out) {
            & $py (Join-Path $Root 'src\validate_submission.py') $out 2>&1 |
                Tee-Object -FilePath (Join-Path $logDir 'overnight-validate.log') | Out-Null
            if ($LASTEXITCODE -eq 0) { Log 'DONE: results_test2_submit_y11.json is valid' }
            else { Log 'submission INVALID -- do not upload' }
        } else { Log 'export produced no file' }
    } else {
        Log "does not clear baseline+$Margin; keeping the existing submission (online 77.312)"
    }
}

# ---- stage 7: morning report
$ErrorActionPreference = 'Continue'
& $py (Join-Path $Root 'src\overnight_report.py') 2>&1 | ForEach-Object { Log "  $_" }
$ErrorActionPreference = 'Stop'
Log '=== overnight members project finished ==='
