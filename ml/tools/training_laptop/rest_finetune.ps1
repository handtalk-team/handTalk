# 한 손 쉬는 손/0 증강 + 웹캠 증강 미세조정 (끊기면 다시 실행 -> last.pt 에서 이어서)
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
Add-Type -Namespace Win32 -Name Power5 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power5]::SetThreadExecutionState(0x80000001) | Out-Null
$py  = 'C:\repos\handTalk-main\.venv\Scripts\python.exe'
$log = 'E:\handtalk_data\logs\rest_finetune.log'
$wd  = 'E:\handtalk_data\models_webcam_rest'
Set-Location 'C:\repos\handTalk-git'
$a = @('-W','ignore','-m','ml.training.train','--data_dir','E:\handtalk_data\npy_train','--model_dir',$wd,
       '--packed','--no_test_split','--num_workers','2','--log_every','500','--export','--ckpt_every_epoch',
       '--epochs','3','--lr','5e-5','--webcam_aug','0.7','--rest_aug','0.5',
       '--rest_pose','E:\handtalk_data\webcam_retrain\data\rest_pose.json')
$a += @('--resume', $(if (Test-Path "$wd\last.pt") { "$wd\last.pt" } else { 'E:\handtalk_data\models_webcam\best_model.pt' }))
"`n##### start $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
& $py @a 2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
"##### end $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
