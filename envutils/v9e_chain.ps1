# Conditional fallback chain: if YOLOv8x does not clearly beat the existing members, train YOLOv9-E.
#
# Why a condition instead of starting immediately.  The GPU is a single 24 GB card and YOLOv8x is
# already using 11.7 GB; two large trainings cannot share it.  YOLOv9-E is only worth its hours if
# the wide-backbone hypothesis FAILED, so this waits for the v8x evaluation, reads its single-model
# score, and decides:
#
#   v8x single >= 0.80  -> the hypothesis worked, no need for a second large backbone
#   v8x single <  0.80  -> try YOLOv9-E (GELAN + programmable gradient information), a genuinely
#                          different architecture, which is the property that could still add
#                          ensemble diversity even if its single-model score is unremarkable
#
# Both models share the same confound and the report must repeat it: they initialise from COCO,
# while every current member initialised from EDS-1 X-ray pretraining, so a loss is evidence about
# "large backbone without domain pretraining", not about large backbones in general.
#
#   powershell -ExecutionPolicy Bypass -File envutils\v9e_chain.ps1
#   powershell -ExecutionPolicy Bypass -File envutils\v9e_chain.ps1 -Threshold 0.78
#
# BOM-saved on purpose: PowerShell 5.1 reads a BOM-less .ps1 as the ANSI code page and mangles CJK.

param(
    [double]$Threshold = 0.80,     # v8x must reach this to cancel the fallback
    [int]$Epochs = 30,
    [int]$Batch = 3,
    [int]$WaitMin = 300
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
$log    = Join-Path $logDir 'v9e_chain.log'
$data   = Join-Path $Root 'data\yolo_x_semi\data.yaml'
$init   = Join-Path $Root 'weights\yolov9e_coco.pt'
$v8x    = Join-Path $proj 'X_v8x\weights\best_map50.pt'
New-Item -ItemType Directory -Force -Path $logDir, $env:TMP | Out-Null

function Log([string]$m) {
    $line = "[{0:MM-dd HH:mm:ss}] {1}" -f (Get-Date), $m
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

Log "=== v9e fallback chain started (threshold $Threshold) ==="

# ---- 1. wait for the v8x evaluation chain to finish
$v8xReport = Join-Path $Root 'V8X大骨干结果.md'
$deadline = (Get-Date).AddMinutes($WaitMin)
while ((Get-Date) -lt $deadline) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
              Where-Object { $_.CommandLine -and $_.CommandLine -match 'overnight_x_eval' })
    if ($busy.Count -eq 0 -and (Test-Path $v8xReport)) { break }
    Log ("waiting for the v8x evaluation to finish (eval processes: {0})" -f $busy.Count)
    Start-Sleep -Seconds 120
}

# ---- 2. read the v8x single-model score
$score = 0.0
$csv = Join-Path $proj 'X_v8x\results.csv'
if (Test-Path $csv) {
    $rows = @(Import-Csv $csv)
    if ($rows.Count -gt 0) {
        $score = [double](($rows | Sort-Object { [double]$_.'metrics/mAP50(B)' } -Descending |
                           Select-Object -First 1).'metrics/mAP50(B)')
    }
}
Log ("v8x best validation mAP50: {0:N4} (training-time; TTA numbers are in the report)" -f $score)

if ($score -ge $Threshold) {
    Log "v8x cleared the threshold; YOLOv9-E fallback NOT needed"
    exit 0
}

# ---- 3. train YOLOv9-E
$v9 = Join-Path $proj 'X_v9e\weights\best_map50.pt'
if (Test-Path $v9) {
    Log 'v9e already trained, skipping training'
} else {
    Log "training YOLOv9-E: $Epochs epochs, batch $Batch, imgsz 1024"
    $ErrorActionPreference = 'Continue'
    & $py (Join-Path $Root 'src\train_map50.py') `
        --weights $init --data $data --name 'X_v9e' --project $proj `
        --epochs $Epochs --imgsz 1024 --batch $Batch --lr0 0.0008 --workers 2 --seed 0 `
        --cls 0.625 --box 7.5 --scale 0.3 --mosaic 0.5 --mixup 0.05 --fliplr 0.5 --flipud 0.5 `
        --erasing 0.4 --close-mosaic 10 --warmup-epochs 3 --save-period 100 2>&1 |
        Tee-Object -FilePath (Join-Path $logDir 'X_v9e-train.log') | Out-Null
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($rc -ne 0) { Log "v9e TRAINING FAILED (exit $rc)"; exit 1 }
    Log 'v9e training finished'
}

# ---- 4. evaluate
foreach ($imgsz in @(1024, 1280)) {
    $tag = "XV9E_$imgsz"
    Log "evaluating v9e @$imgsz"
    $ErrorActionPreference = 'Continue'
    $out = & $py (Join-Path $Root 'src\eval_custom.py') --weights $v9 --imgsz $imgsz --tta --tag $tag 2>&1
    $ErrorActionPreference = 'Stop'
    $line = @($out | Where-Object { $_ -match 'mAP50' }) | Select-Object -Last 1
    Log "   $line"
}

# ---- 5. fusion test (replace G, the weakest member)
Log 'testing v9e inside the ensemble (replace G)'
$ep = Join-Path $Root 'src\ensemble_eval.py'
$src = [System.IO.File]::ReadAllText($ep, [System.Text.Encoding]::UTF8)
if ($src -notmatch '"XV9E"') {
    $src = $src.Replace('    "SOUP": ROOT / "weights/soup_S1S3T1.pt",',
        '    "SOUP": ROOT / "weights/soup_S1S3T1.pt",' + "`r`n" +
        '    "XV9E": ROOT / "runs/first_test/X_v9e/weights/best_map50.pt",')
    [System.IO.File]::WriteAllText($ep, $src, (New-Object System.Text.UTF8Encoding($false)))
}
$ErrorActionPreference = 'Continue'
$fout = & $py (Join-Path $Root 'src\ensemble_eval.py') --models 'F,B,H1,D,XV9E,S2,SOUP' `
    --imgsz-map 'F=1280,B=1280,S2=1280,SOUP=1280,XV9E=1024' --iou-grid '0.5,0.55' 2>&1
$ErrorActionPreference = 'Stop'
$fused = @($fout | Where-Object { $_ -match 'FUSED' }) | Select-Object -Last 1
Log "   $fused"

$report = Join-Path $Root 'V9E大骨干结果.md'
$lines = @(
    '# YOLOv9-E 大骨干结果',
    '',
    "生成时间: $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
    '',
    '触发原因: YOLOv8x 未达到阈值 ' + $Threshold + '（实际 ' + $score.ToString('N4') + '）',
    '',
    '## 结果',
    '',
    "| 项 | 值 |",
    "| --- | --- |",
    "| 骨干 | YOLOv9-E（58.2M 参数，43 层，GELAN + PGI） |",
    "| 初始化 | COCO（无 X 光预训练） |",
    "| 轮数 / batch | $Epochs / $Batch |",
    "| 数据 | yolo_x_semi（5023 + 2277 伪标签 + 人工纠错） |",
    '',
    '### 单模型评测'
)
Get-Content $log -Encoding utf8 | Where-Object { $_ -match 'mAP50' -and $_ -match 'XV9E' } |
    ForEach-Object { $lines += "- $_" }
$lines += ''
$lines += '### 融合（替换 G）'
$lines += "- $fused"
$lines += ''
$lines += '## 混淆声明'
$lines += ''
$lines += '与 v8x 相同：COCO 初始化 vs 现有成员的 EDS-1 X 光预训练。'
$lines += '且 YOLOv9-E 原文训练 500 轮，30 轮远未收敛，本轮结果只能当"短预算下能否成立"的证据。'
$lines += ''
$lines += '## 日志'
$lines += ''
$lines += '```'
$lines += (Get-Content $log -Tail 25)
$lines += '```'
$lines | Set-Content -Path $report -Encoding utf8
Log "report -> $report"
Log '=== v9e fallback chain finished ==='
