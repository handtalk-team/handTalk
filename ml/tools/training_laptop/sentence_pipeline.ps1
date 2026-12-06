# 문장 키포인트 zip 이 다운로드되는 대로 추출 → 전부 끝나면 문장 인식 학습 시작
# 다시 실행하면 이미 처리한 zip 은 건너뜀 (done 목록), 학습은 last.pt 에서 이어서
# -NoTrain: 추출만 하고 끝냄 (학습을 따로 돌리는 중일 때)
param([switch]$NoTrain)
$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = 'utf-8'
Add-Type -Namespace Win32 -Name Power2 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power2]::SetThreadExecutionState(0x80000001) | Out-Null

$py   = 'C:\repos\handTalk-main\.venv\Scripts\python.exe'
$repo = 'C:\repos\handTalk-git'
$dl   = 'E:\wordmorpheme\_downloads'
$out  = 'E:\handtalk_data\sentence'
$done = Join-Path $out '_done_zips.txt'
$log  = 'E:\handtalk_data\logs\sentence_pipeline.log'
$morph = @("$dl\Training__01_real_sen_morpheme.zip", "$dl\Validation__01_real_sen_morpheme.zip")
New-Item -ItemType File -Force -Path $done -ErrorAction SilentlyContinue | Out-Null
function L($m) { "$(Get-Date -Format s)  $m" | Tee-Object -FilePath $log -Append }

Set-Location $repo
while ($true) {
    $dlog = Get-Content "$dl\_download_log.txt" -Encoding UTF8 -Raw
    $ready = [regex]::Matches($dlog, 'OK\s+(\S*real_sen_keypoint\.zip)') | ForEach-Object { $_.Groups[1].Value } | Select-Object -Unique
    $already = Get-Content $done -Encoding UTF8
    $todo = $ready | Where-Object { $already -notcontains $_ }
    foreach ($z in $todo) {
        L "extract $z"
        & $py -W ignore -m ml.preprocessing.extract_aihub_sentence --zip "$dl\$z" --morpheme $morph --out $out --workers 4 2>&1 |
            ForEach-Object { "$_" } | Select-String 'done:|clips in zip|Error' | ForEach-Object { L $_ }
        if ($LASTEXITCODE -eq 0) { Add-Content -Path $done -Value $z -Encoding UTF8 }
    }
    if ($dlog -match '  끝' -and -not $todo) { break }
    Start-Sleep 60
}

if ($NoTrain) { L 'all zips extracted (no train)'; exit }
L 'all zips extracted → training'
$models = 'E:\handtalk_data\models_sentence'
$args2 = @('-W', 'ignore', '-m', 'ml.training.train_sentence', '--data_dir', $out, '--model_dir', $models,
           '--init_word', 'E:\handtalk_data\models\best_model.pt', '--test_signers', 'REAL17,REAL18',
           '--num_workers', '2', '--export')
if (Test-Path "$models\last.pt") { $args2 += '--resume' }
& $py @args2 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath 'E:\handtalk_data\logs\sentence_train.log' -Append
L 'training finished'
