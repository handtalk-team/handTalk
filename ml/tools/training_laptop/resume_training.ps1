# 일시중지한 문장 학습 프로세스 다시 실행 (일시중지 상태로 남아 있을 때만 효과 있음)
Add-Type -Namespace W -Name Nt -MemberDefinition '[DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h);'
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'train_sentence|multiprocessing' } |
    ForEach-Object { [W.Nt]::NtResumeProcess((Get-Process -Id $_.ProcessId).Handle) | Out-Null; "resumed $($_.ProcessId)" }
