# AI Hub 수어 영상(dataSetSn=103) 중 아직 없는 문장 관련 라벨(키포인트/형태소) 파일 다운로드
# 이어받기 지원: 이미 다 받은 파일은 건너뛰고, 중간에 끊긴 파일은 curl -C - 로 이어받음
param(
    [Parameter(Mandatory=$true)][string]$Token,
    [string]$Out   = 'E:\wordmorpheme\_downloads'
)
$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState(0x80000001) | Out-Null

New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out '_download_log.txt'
$listUrl = "https://sftp.aihub.or.kr/file/downloadList.do?dataSetSn=103&dataSe=aidata&dwldTkn=$Token"

function Get-Text($resp) { $b = $resp.Content; if ($b -is [byte[]]) { return [Text.Encoding]::UTF8.GetString($b).Trim() }; return ([string]$b).Trim() }

function Get-List {
    $r = Invoke-WebRequest $listUrl -UseBasicParsing -SessionVariable s -TimeoutSec 60
    $html = $r.Content
    $k = $html.IndexOf('$([{')
    if ($k -lt 0) { throw "파일 목록을 못 읽음 (토큰 만료 또는 로그아웃): $($html.Substring(0, [Math]::Min(200, $html.Length)))" }
    $a = $k + 2
    $depth = 0; $i = $a
    while ($true) { $ch = $html[$i]; if ($ch -eq '[') { $depth++ } elseif ($ch -eq ']') { $depth--; if ($depth -eq 0) { break } }; $i++ }
    $files = $html.Substring($a, $i - $a + 1) | ConvertFrom-Json
    return @($files, $s)
}

# 받을 대상: 라벨링데이터 중 문장(sen) 키포인트/형태소 + 아직 없는 crowd 02
$want = { param($f) $p = $f.filePath; ($p -match '라벨링데이터') -and ($p -match 'sen_' -or $p -match '02_crowd_keypoint') }

$files, $session = Get-List
$targets = $files | Where-Object { & $want $_ } | Sort-Object fileSize
"$(Get-Date -Format s)  대상 $($targets.Count)개, 총 {0:N1} GB" -f (($targets | Measure-Object fileSize -Sum).Sum / 1GB) | Tee-Object -FilePath $log -Append

# 토큰은 몇 시간 안에 만료되지만 받아 둔 서명 주소는 30시간 유효 → 시작하자마자 남은 파일 주소를 전부 받아 둠
$signedMap = @{}
foreach ($f in $targets) {
    $u = 'https://sftp.aihub.or.kr/file/s3Download.do?bucket=' + $f.bucket + '&dataSetSn=103&fileNm=' + [uri]::EscapeDataString($f.printFileName) + '&_filePath=' + [uri]::EscapeDataString($f.filePath)
    try { $s = Get-Text (Invoke-WebRequest $u -WebSession $session -UseBasicParsing -TimeoutSec 60) } catch { $s = '' }
    if ($s -match '^https://') { $signedMap[$f.filePath] = $s }
}
"$(Get-Date -Format s)  서명 주소 $($signedMap.Count)개 미리 받음" | Tee-Object -FilePath $log -Append

foreach ($f in $targets) {
    $split = if ($f.filePath -match 'Validation') { 'Validation' } else { 'Training' }
    $name = "${split}__" + ($f.filePath.Split('/')[-1])
    $dest = Join-Path $Out $name
    if ((Test-Path -LiteralPath $dest) -and ((Get-Item -LiteralPath $dest).Length -eq [int64]$f.fileSize)) {
        "$(Get-Date -Format s)  SKIP $name (이미 받음)" | Tee-Object -FilePath $log -Append; continue
    }
    $u = 'https://sftp.aihub.or.kr/file/s3Download.do?bucket=' + $f.bucket + '&dataSetSn=103&fileNm=' + [uri]::EscapeDataString($f.printFileName) + '&_filePath=' + [uri]::EscapeDataString($f.filePath)
    $signed = $signedMap[$f.filePath]
    if ($signed -notmatch '^https://') {
        try { $signed = Get-Text (Invoke-WebRequest $u -WebSession $session -UseBasicParsing -TimeoutSec 60) } catch { $signed = '' }
    }
    if ($signed -notmatch '^https://') {
        # 세션 만료 → 목록 다시 열고 한 번 더
        try { $files, $session = Get-List } catch { }
        try { $signed = Get-Text (Invoke-WebRequest $u -WebSession $session -UseBasicParsing -TimeoutSec 60) } catch { $signed = '' }
    }
    if ($signed -notmatch '^https://') { "$(Get-Date -Format s)  FAIL $name : 다운로드 주소를 못 받음 (토큰 만료?)" | Tee-Object -FilePath $log -Append; continue }
    "$(Get-Date -Format s)  GET  $name ({0:N2} GB)" -f ($f.fileSize / 1GB) | Tee-Object -FilePath $log -Append
    for ($try = 1; $try -le 5; $try++) {
        & curl.exe -s -S -L -C - --retry 5 --retry-delay 10 -o $dest $signed
        $len = if (Test-Path -LiteralPath $dest) { (Get-Item -LiteralPath $dest).Length } else { 0 }
        if ($len -eq [int64]$f.fileSize) { break }
        Start-Sleep 15
    }
    $ok = (Test-Path -LiteralPath $dest) -and ((Get-Item -LiteralPath $dest).Length -eq [int64]$f.fileSize)
    "$(Get-Date -Format s)  $(if ($ok) {'OK  '} else {'FAIL'}) $name" | Tee-Object -FilePath $log -Append
}
"$(Get-Date -Format s)  끝" | Tee-Object -FilePath $log -Append
