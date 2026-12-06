# 학습 노트북(DESKTOP-1VNAFPC) 보조 스크립트

AI Hub 수어 데이터로 단어·문장 인식 모델을 학습/평가할 때 쓴 스크립트. 경로는 학습 노트북 기준(E:\handtalk_data).
AI Hub 데이터·키포인트·모델 가중치는 저장소에 넣지 않는다 (라이선스).

| 파일 | 용도 |
|---|---|
| aihub_download.ps1 | AI Hub 파일 다운로드 (`-Token` = AI Hub 다운로드 화면의 dwldTkn, 1~2시간 만료) |
| remote_zip.py | 원격 zip 에서 필요한 항목만 HTTP Range 로 받기 (예: 정면 `_F.mp4` 만) |
| sentence_pipeline.ps1 / train_after_extract.ps1 / train_sentence_now.ps1 / resume_training.ps1 | 문장 모델 추출·학습 |
| webcam_finetune.ps1, eval_webcam.py | 웹캠 흉내 증강 미세조정과 평가 |
| rest_finetune.ps1 | 한 손을 쉬는 손/0 으로 바꾸는 증강 미세조정 (`--rest_aug`) |
| eval_windows.py | 실제 웹캠 윈도우(`<ms>_<단어>.npy`, 60x272)로 전체/덱 내 top-1 측정 |

실제 웹캠 측정 (2026-12-06, 기본 표현 5단어 48윈도우): 웹캠 미세조정 모델 전체 4.2% / 덱 내 47.9%,
rest_aug 미세조정 4.2% / 45.8%. 원인은 학습(OpenPose 3D)과 실시간(MediaPipe) 좌표 차이 →
`ml/preprocessing/extract_mediapipe_video.py` 로 AI Hub 정면 영상에서 MediaPipe 특징을 다시 뽑아 학습할 예정.
