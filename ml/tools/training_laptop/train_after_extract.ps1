# 문장 zip 추출이 모두 끝나면(파이프라인 로그에 'no train') 전체 수어자로 문장 인식 학습 시작
$log = 'E:\handtalk_data\logs\sentence_pipeline.log'
while (-not ((Get-Content $log -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'no train')) { Start-Sleep 60 }
& 'E:\handtalk_data\tools\train_sentence_now.ps1'
