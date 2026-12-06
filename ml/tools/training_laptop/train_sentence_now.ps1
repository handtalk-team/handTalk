# 지금까지 추출된 문장 데이터로 문장 인식 학습 (끊기면 다시 실행 → last.pt 에서 이어서)
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
Add-Type -Namespace Win32 -Name Power3 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power3]::SetThreadExecutionState(0x80000001) | Out-Null
$models = 'E:\handtalk_data\models_sentence'
$a = @('-W', 'ignore', '-m', 'ml.training.train_sentence', '--data_dir', 'E:\handtalk_data\sentence',
       '--model_dir', $models, '--init_word', 'E:\handtalk_data\models\best_model.pt',
       '--val_signers', 'REAL12', '--test_signers', 'REAL17,REAL18', '--epochs', '40',
       '--num_workers', '2', '--export')
if (Test-Path "$models\last.pt") { $a += '--resume' }
Set-Location 'C:\repos\handTalk-git'
& 'C:\repos\handTalk-main\.venv\Scripts\python.exe' @a 2>&1 | ForEach-Object { "$_" } |
    Tee-Object -FilePath 'E:\handtalk_data\logs\sentence_train.log' -Append
