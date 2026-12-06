# 웹캠 조건 흉내 증강으로 단어·문장 모델 미세조정 → 평가 (끊기면 다시 실행: 끝난 단계는 건너뛰고 last.pt 에서 이어서)
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
Add-Type -Namespace Win32 -Name Power4 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power4]::SetThreadExecutionState(0x80000001) | Out-Null
$py   = 'C:\repos\handTalk-main\.venv\Scripts\python.exe'
$log  = 'E:\handtalk_data\logs\webcam_finetune.log'
$eval = 'E:\handtalk_data\tools\eval_webcam.py'
Set-Location 'C:\repos\handTalk-git'
function Run($title, [string[]]$a) {
    "`n##### $title  ($(Get-Date -Format s))" | Out-File -Append -Encoding utf8 $log
    & $py -W ignore @a 2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
}

$done = if (Test-Path 'E:\handtalk_data\logs\eval_webcam.jsonl') { Get-Content 'E:\handtalk_data\logs\eval_webcam.jsonl' -Raw } else { '' }

# 0) 기준선
if ($done -notmatch '"baseline"') {
    Run 'baseline eval' @($eval, 'E:\handtalk_data\models\best_model.pt', 'E:\handtalk_data\models_sentence\best_model.pt', 'baseline')
}

# 1) 단어 미세조정
$wd = 'E:\handtalk_data\models_webcam'
if (-not (Test-Path "$wd\sign_recognizer.onnx")) {
    $a = @('-m', 'ml.training.train', '--data_dir', 'E:\handtalk_data\npy_train', '--model_dir', $wd,
           '--packed', '--no_test_split', '--num_workers', '2', '--log_every', '500', '--export',
           '--epochs', '8', '--lr', '1e-4', '--webcam_aug', '0.7')
    $a += @('--resume', $(if (Test-Path "$wd\last.pt") { "$wd\last.pt" } else { 'E:\handtalk_data\models\best_model.pt' }))
    Run 'word finetune' $a
}

# 2) 문장 미세조정
$sd = 'E:\handtalk_data\models_sentence_webcam'
if (-not (Test-Path "$sd\sentence_recognizer.onnx")) {
    $a = @('-m', 'ml.training.train_sentence', '--data_dir', 'E:\handtalk_data\sentence', '--model_dir', $sd,
           '--val_signers', 'REAL12', '--test_signers', 'REAL17,REAL18', '--num_workers', '2', '--export',
           '--epochs', '6', '--lr', '5e-5', '--webcam_aug', '0.7',
           '--init_from', 'E:\handtalk_data\models_sentence\best_model.pt')
    if (Test-Path "$sd\last.pt") { $a += '--resume' }
    Run 'sentence finetune' $a
}

# 3) 미세조정 후 평가
Run 'webcam eval' @($eval, "$wd\best_model.pt", "$sd\best_model.pt", 'webcam_finetuned')
"`n##### ALL DONE  ($(Get-Date -Format s))" | Out-File -Append -Encoding utf8 $log
