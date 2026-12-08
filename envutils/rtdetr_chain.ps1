# RT-DETR long training chain: complete 60 epochs, then attempt 120.
#
# Why this is worth GPU hours after everything else: RT-DETR is the only architecture family
# whose test was never finished.  The stored run stopped at epoch 23 of a planned 50 with
# mAP50 0.6476 and the curve still rising; the four reviewers all flagged it as "not fairly
# tested", so the fair conclusion is still open.  DETR-family models converge late, so 60 and
# then 120 epochs is the experiment that settles it.
#
# Continuation instead of resume: ultralytics' resume replays the ORIGINAL 50-epoch schedule
# and would stop at 50.  Continuing from the stored best checkpoint with a fresh, shorter
# schedule reaches 23+37=60 cumulative epochs, and a second segment reaches 120.  The learning
# rate is lowered for each segment because the model is no longer at the start of training.
#
# Augmentation is copied EXACTLY from the original run (mosaic 0, mixup 0, erasing 0.4,
# scale 0.3, imgsz 640, AdamW, cos_lr) so the only differences are epoch count and lr.
#
#   powershell -ExecutionPolicy Bypass -File envutils\rtdetr_chain.ps1
#   powershell -ExecutionPolicy Bypass -File envutils\rtdetr_chain.ps1 -SkipStageB
#
# ASCII-only on purpose (PowerShell 5.1 reads a BOM-less .ps1 as the ANSI code page).

param(
    [int]$EpochsA = 37,          # 23 (already trained) + 37 = 60 cumulative
    [int]$EpochsB = 60,          # 60 + 60 = 120 cumulative
    [double]$LrA = 0.0004,
    [double]$LrB = 0.0002,
    [switch]$SkipStageB,
    [int]$WaitMin = 180,
    [string]$Deadline = '07:30'      # stage B shrinks so a usable checkpoint exists by then
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_CONFIG_DIR = Join-Path $Root '.ultralytics'
$env:TMP = Join-Path $Root '.tmp'
$env:TEMP = $env:TMP

$py      = Join-Path $Root '.venv\Scripts\python.exe'
$proj    = Join-Path $Root 'runs\first_test'
$logDir  = Join-Path $Root 'runs\chain_logs'
$logFile = Join-Path $logDir 'rtdetr_chain.log'
$data    = Join-Path $Root 'data\yolo_night75b\data.yaml'
$seed    = Join-Path $proj 'R1_rtdetr1024\weights\best_map50.pt'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $logFile -Value $line -Encoding utf8
}

function Wait-GpuFree([int]$minutes) {
    $deadline = (Get-Date).AddMinutes($minutes)
    while ((Get-Date) -lt $deadline) {
        $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
                  Where-Object { $_.CommandLine -and $_.CommandLine -match 'train_map50|overnight_tool_eval' })
        $free = 0
        try { $free = [int]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1)) } catch { }
        if ($busy.Count -eq 0 -and $free -ge 14000) { return $true }
        Log ("waiting for GPU: busy processes {0}, free {1} MiB" -f $busy.Count, $free)
        Start-Sleep -Seconds 120
    }
    return $false
}

function Invoke-Train([string]$name, [string]$init, [int]$epochs, [double]$lr) {
    Log "train $name : init=$init epochs=$epochs lr=$lr imgsz=640 batch=8"
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\train_map50.py') `
        --arch rtdetr --weights $init --data $data --name $name --project $proj `
        --epochs $epochs --imgsz 640 --batch 8 --lr0 $lr --workers 4 --seed 0 `
        --scale 0.3 --mosaic 0.0 --mixup 0.0 --erasing 0.4 --fliplr 0.5 --flipud 0.5 `
        --close-mosaic 10 --warmup-epochs 3 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir "$name-train.log") | Out-Null
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($rc -ne 0) {
        Log "$name TRAINING FAILED (exit $rc)"
        Get-Content (Join-Path $logDir "$name-train.log") -Tail 12 | ForEach-Object { Log "   $_" }
        return $false
    }
    Log "$name training finished"
    return $true
}

function Invoke-Eval([string]$name, [string]$tag) {
    $w = Join-Path $proj "$name\weights\best_map50.pt"
    if (-not (Test-Path $w)) { Log "$name : no weights, skip eval"; return }
    Log "eval $tag"
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\eval_custom.py') --weights $w --imgsz 640 --tta --tag $tag 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir "$tag-eval.log") | Out-Null
    $ErrorActionPreference = 'Stop'
    Get-Content (Join-Path $logDir "$tag-eval.log") -Tail 4 -ErrorAction SilentlyContinue |
        ForEach-Object { if ($_ -match 'mAP50') { Log "   $_" } }
}

Log "=== RT-DETR chain: stage A completes 60 epochs, stage B attempts 120 ==="
if (-not (Test-Path $seed)) { Log "missing seed checkpoint $seed"; exit 1 }

if (-not (Wait-GpuFree $WaitMin)) { Log 'GPU never freed up; aborting'; exit 1 }

# ---- stage A: 23 -> 60 cumulative epochs
$stageA = Join-Path $proj 'RT_detr60\weights\best_map50.pt'
if (Test-Path $stageA) {
    Log 'stage A already trained, skipping'
} else {
    if (Invoke-Train -name 'RT_detr60' -init $seed -epochs $EpochsA -lr $LrA) {
        Invoke-Eval -name 'RT_detr60' -tag 'RT_detr60_640'
    }
}

# ---- stage B: 60 -> 120 cumulative epochs
if (-not $SkipStageB) {
    $stageB = Join-Path $proj 'RT_detr120\weights\best_map50.pt'
    if (Test-Path $stageB) {
        Log 'stage B already trained, skipping'
    } elseif (Test-Path $stageA) {
        # Fit the segment to the remaining wall clock: one RT-DETR epoch on 5,628 images at
        # 640/batch 8 measured ~358 s, so budget epochs = floor(remaining / 358) - 1 eval slot.
        $secPerEpoch = 358
        $deadlineAt = [datetime]::ParseExact($Deadline, 'HH:mm', $null)
        if ($deadlineAt -lt (Get-Date)) { $deadlineAt = $deadlineAt.AddDays(1) }
        $remain = ($deadlineAt - (Get-Date)).TotalSeconds
        $fit = [int][math]::Floor(($remain - 600) / $secPerEpoch)
        $stageBEpochs = [math]::Min($EpochsB, [math]::Max(0, $fit))
        Log ("stage B: {0:N1} h left before {1}, fitting {2} epochs (cap {3})" -f `
              ($remain/3600), $Deadline, $stageBEpochs, $EpochsB)
        if ($stageBEpochs -ge 3) {
            if (Invoke-Train -name 'RT_detr120' -init $stageA -epochs $stageBEpochs -lr $LrB) {
                Invoke-Eval -name 'RT_detr120' -tag 'RT_detr120_640'
            }
        } else {
            Log 'stage B skipped: not enough time for a meaningful segment'
        }
    } else {
        Log 'stage A produced no checkpoint; stage B skipped'
    }
}

Log '=== RT-DETR chain finished ==='
$report = Join-Path $Root 'DETR长训结果.md'
$lines = @(
    '# RT-DETR 长训练结果',
    '',
    "生成时间: $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
    '',
    '## 设计',
    '',
    '| 阶段 | 累计轮数 | lr | 起点 |',
    '| --- | ---: | ---: | --- |',
    "| 原始 R1 | 23 | 0.0008 | rtdetr_hixray.pt（HiXray X 光预训练） |",
    "| A | 23 + $EpochsA = $(23 + $EpochsA) | $LrA | R1 最佳检查点 |",
    "| B | $(23 + $EpochsA) + $EpochsB = $(23 + $EpochsA + $EpochsB) | $LrB | A 的最佳检查点 |",
    '',
    '增强参数严格复制原始运行：mosaic 0、mixup 0、erasing 0.4、scale 0.3、imgsz 640、AdamW、cos_lr。',
    '',
    '## 结果',
    ''
)
foreach ($n in @('RT_detr60', 'RT_detr120')) {
    $csv = Join-Path $proj "$n\results.csv"
    if (Test-Path $csv) {
        $d = @(Import-Csv $csv)
        $best = $d | Sort-Object { [double]$_.'metrics/mAP50(B)' } -Descending | Select-Object -First 1
        $lines += "- **$n**: $($d.Count) 轮，训练内最佳 $($best.'metrics/mAP50(B)') (ep$($best.epoch))"
        $lines += ''
        $lines += '| ep | mAP50 |'
        $lines += '| ---: | ---: |'
        foreach ($r in ($d | Select-Object -Last 8)) {
            $lines += "| $($r.epoch) | $($r.'metrics/mAP50(B)') |"
        }
        $lines += ''
    } else {
        $lines += "- $n : 未产出"
    }
}
$lines += '## 判定门槛'
$lines += ''
$lines += '- 单模型 mAP50 需要达到 0.75 以上才考虑进融合（现有成员最弱 H1 = 0.7566）'
$lines += '- 进融合需要超过 0.8489（v3）；用 5 折配对比较，门槛 0.8 分'
$lines += '- 若 DETR 到 0.75 但融合无增益，结论即为"该架构在本数据规模下无法与 YOLOv8l 竞争"'
$lines += ''
$lines += '## 日志'
$lines += ''
$lines += '```'
$lines += (Get-Content $logFile -Tail 30 -ErrorAction SilentlyContinue)
$lines += '```'
$lines | Set-Content -Path $report -Encoding utf8
Log "report -> $report"
