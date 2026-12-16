# ✋ 핸드톡 (handTalk) — 손으로 말하면 수어로 답하는 AI 수어 선생님

> 웹캠(+ 스마트 장갑)으로 내 수어를 알아보고, LLM이 한국수어 어순으로 답을 만들고,
> 브라우저 속 메타휴먼 선생님이 수어와 표정으로 대답하는 1:1 실시간 수어 학습 플랫폼입니다.
>
> 졸업프로젝트 1·2 (2026) · 팀 핸드톡

---

## 1. 프로젝트 소개

### 왜 만들었나
- 한국수어는 2016년 「한국수화언어법」으로 농인의 공용어가 되었지만, 수어를 배울 곳은 많지 않고 대부분 단기 과정입니다.
- 혼자 영상 교재로 연습하면 **맞았는지 알 수 없고**, 교재는 **대답하지 않으며**, 수어 문법의 상당 부분인 **표정(비수지 신호)** 은 익히기 어렵습니다.
- 핸드톡은 **인식 → 대화 → 동작 생성 → 표정**을 하나의 대화 루프로 묶어, 농인 가족·친구, 병원·역 같은 현장 직원 등 청인 학습자가 혼자서도 대화하며 수어를 연습할 수 있게 합니다.

### 주요 기능
| 기능 | 설명 |
|---|---|
| 3단계 학습 | **단어 연습**(기본 표현·병원·일상·감정) → **상황별 문장**(병원 접수처, 진료실, 입원 상담, 친구와 안부, 지하철역, 물건 분실, 택시·버스) → **자유 대화**(프리토킹) |
| 실시간 수어 인식 | 브라우저에서 MediaPipe로 손·얼굴 좌표만 뽑아 서버로 전송(영상은 밖으로 나가지 않음). 단어·문장·비수지 신호(예/아니오 질문, 의문사 질문, 부정) 인식 |
| 스마트 장갑 (선택) | ESP32 + 굽힘 센서 장갑을 USB로 연결하면 손가락 굽힘을 함께 사용. 없어도 카메라만으로 동작 |
| 내 손 등록 | 단어마다 몇 번만 등록하면 사용자 맞춤 kNN으로 실제 웹캠 정확도 향상 |
| AI 선생님 아바타 | 메타휴먼을 GLB로 변환해 **브라우저(three.js)에서 바로 재생**. 13가지 표정 + 눈 깜빡임 |
| 클립 없는 동작 생성 | 녹화 클립을 이어 붙이지 않고, 글로스(수어 단어) 순서로부터 생성 모델이 관절 움직임을 매번 새로 만듦. IK·관절 한계·몸 충돌 보정 |
| 수업 리포트 | 정답률, 텍스트 피드백, 단어별 오답노트, 내 동작 리플레이, 선생님 동작 다시 보기 |

### 성능 (요약)
| 항목 | 결과 |
|---|---|
| 단어 인식 (Transformer, 2,947개 단어) | 처음 보는 수어자 Top-1 **87.0%** |
| 문장 인식 (Transformer + CTC, 글로스 450개) | 문장 완전 일치 **97.3%**, WER **1.0%** |
| 동작 생성 (FastSpeech 방식 Transformer) | 글로스 **3,311개** 표현 |
| 실제 웹캠 5단어 × 6회 (Leave-One-Out) | 0% → 66.7% → 83.3% → **96.7%** |
| 아바타 몸 관통 프레임 | 19.53% → **0.29%** |
| 노트북 CPU 추론 시간 | 단어 5.08 ms · 문장 12.45 ms · 동작 생성 355 ms |
| 자유 대화 응답 | 0.5초 안에 맞장구, 내용 답변 평균 3.9초 |

### 카메라만으로, 등록 없이 (마감 전 개선)
장갑 없이 웹캠만 쓰고 '내 손 등록'도 하지 않은 처음 보는 사람이 가장 약했습니다. 원인은 학습 좌표(AI Hub OpenPose 3D)와 웹캠 좌표(MediaPipe)의 차이였습니다.
그래서 AI Hub **정면 영상을 앱과 똑같은 MediaPipe Hands 설정으로 다시 뽑아**(193단어 3,657클립, 상황 문장 217클립, 수어자 18명) 다음 두 가지를 더했습니다.

- **카메라 단어 인식기** (`server/app/services/recognition/camera_words.py`, 학습 `ml/training/train_camera_words.py`): 손 모양에 *손이 화면 어디에 있는지*(손목 위치·손 크기)를 더하고, 웹캠에서 화면 밖으로 내린 손을 학습 데이터처럼 '쉬는 손'으로 채움. 단어 연습 판정에 사용
- **상황 문장 예시 비교** (`server/app/services/recognition/sentence_match.py`): 문장 인식기가 목표 순서를 못 읽으면, 같은 구간을 이 상황 문장들의 여러 수어자 예시와 비교해 판정 (닮지 않은 동작은 거리 한도로 거름)

측정 (실제 서버 코드에 좌표를 그대로 흘려 넣음, `ml/tools/eval_camera_words.py`, `ml/tools/eval_camera_sentences.py`):

| 항목 | 기존 | 개선 |
|---|---|---|
| 수업 단어 판정, 처음 보는 수어자 (수어자 3분할 교차검증, 4개 덱 445클립) | 51.5% | **89.4%** |
| ├ 기본 표현 / 병원 / 일상 / 감정 | 52.8 / 39.9 / 88.9 / 50.0% | 95.1 / 79.8 / 96.3 / 96.7% |
| 다른 단어를 했는데 통과되는 비율 | 4.8% | **1.9%** |
| 상황 문장 판정, 처음 보는 수어자 (지하철·분실물·택시 10문장 217클립) | 49.3% | **93.1%** |
| 엉뚱한 동작(단어 클립 300개)이 목표 문장으로 통과 | - | 7.3% |
| 시연 영상 속 실제 웹캠 단어 5개 (참고, 표본 작음) | 1/5 | 3/5 |

한계: AI Hub 수어자 18명은 모두 스튜디오 정면 촬영이라, 조명·각도가 다른 실제 웹캠에서는 위 숫자보다 낮게 나올 수 있습니다(시연 영상 5개 중 3개). 문장 예시 비교는 **정해진 상황 문장 안에서 고르는 판정**이고, 자유 대화의 열린 문장 인식은 기존 모델 그대로입니다.

---

## 2. 시스템 구조

```
[웹캠] ─영상→ [브라우저: camera.js · face-worker.js (MediaPipe)] ─좌표만→ session.js
                                                                    ║ WebSocket (30fps)
[스마트 장갑] ─USB 시리얼→ glove.py ──┐                    server/app/api/ws/session.py
                                      ▼                                ▼
                              services/sync/fusion.py  (프레임당 272차원 특징)
                                      │
      ┌───────────────┬───────────────┼───────────────┐
      ▼               ▼               ▼               ▼
  engine.py       sentence.py     personal.py       nms.py          ← services/recognition
  (단어)          (문장, CTC)     (내 손 kNN)       (표정 신호)
      └───────────────┴───────┬───────┴───────────────┘
                              ▼
          curriculum.py → tutors.py (판정·교정·리포트) ⇄ llm.py ⇄ Claude Code CLI (자유 대화만)
                              │ 글로스 + 표정 태그                ← services/tutor
                              ▼
          motion_synth.py → expression.py → arm_ik · hand_limits · body_collision → controller.py
                              │ 관절 회전 + 표정 (WebSocket)       ← services/avatar
                              ▼
                  브라우저 three.js 메타휴먼 선생님
```

- **실행**: 노트북 한 대(외장 GPU 없음, CPU 추론). 브라우저 웹앱 + FastAPI 서버(`localhost:8000`).
- **인터넷**: 자유 대화의 LLM 답변에만 사용. 단어 연습·상황별 문장은 오프라인으로 동작합니다.
- **언리얼 엔진은 실행 시 사용하지 않습니다.** 아바타 제작에만 썼고, 실행은 브라우저가 합니다.

### 사용 기술
| 구분 | 기술 |
|---|---|
| 웹 클라이언트 | HTML/JavaScript, MediaPipe Hands · Face Landmarker(WASM, Web Worker), three.js, WebSocket |
| 서버 | Python 3.11, FastAPI, uvicorn, ONNX Runtime |
| 모델 학습 | PyTorch (AI Hub 수어 데이터로 처음부터 학습) → ONNX 변환 |
| 대화 | Claude Code CLI (프롬프트에 한국수어 문법과 AI Hub 문장 2,000개 어순, 어휘 제한) |
| 아바타 | Unreal Engine 5 + MetaHuman → GLB 변환 |
| 하드웨어 | ESP32, 굽힘(플렉스) 센서, CP2102 USB 시리얼 (`firmware/esp32`) |

---

## 3. 설치 및 실행 (Windows 10/11)

### 준비물
- Windows 10/11 노트북, 웹캠 (장갑은 선택)
- 인터넷 (첫 설치와 자유 대화에만 필요)
- **모델·아바타 묶음** `handtalk_demo_assets.zip.001 ~ .008` — 아래 「저장소에 없는 파일」 참고
- 자유 대화를 쓰려면 [Claude Code](https://docs.claude.com/en/docs/claude-code) CLI 설치 후 로그인 (`claude` 명령으로 한 번 로그인)

### 방법 A. 원클릭 설치 (권장)
1. `handtalk_demo_assets.zip.001 ~ .008` 을 모두 **다운로드 폴더**에 받습니다.
2. 이 저장소의 [`tools/install_demo.ps1`](tools/install_demo.ps1) 을 받아 PowerShell에서 실행합니다.
   ```powershell
   powershell -ExecutionPolicy Bypass -File install_demo.ps1
   ```
3. 스크립트가 순서대로 처리합니다.
   1. Python 3.11 설치(없으면, winget) 및 가상환경 생성
   2. GitHub에서 코드 받기
   3. 서버 패키지 설치 (`server/requirements.txt`)
   4. 공개 웹 라이브러리 받기 (three.js, MediaPipe, 글꼴 → `client/vendor`, 이후 오프라인 동작)
   5. 모델·아바타 묶음 합치고 풀기
   6. 서버 실행 후 브라우저로 **http://localhost:8000/app/** 열기
4. 바탕화면에 **「handTalk 시작」** 바로가기가 생깁니다. 다음부터는 이것만 더블클릭하면 됩니다.

설치 위치는 기본 `%USERPROFILE%\handtalk_demo` 입니다. 옵션:

| 옵션 | 뜻 |
|---|---|
| `-Glove` | 스마트 장갑 사용 (가장 마지막 COM 포트를 자동 선택) |
| `-GlovePort COM5` | 장갑 포트를 직접 지정 |
| `-Update` | 코드를 GitHub 최신으로 다시 받기 (모델·아바타는 유지) |
| `-NoRun` | 설치만 하고 서버는 켜지 않기 |
| `-Assets D:\files` | 묶음 파일이 다운로드 폴더가 아닌 곳에 있을 때 |

### 방법 B. 저장소를 받아서 실행
```powershell
git clone https://github.com/handtalk-team/handTalk.git
cd handTalk
# 모델·아바타 묶음을 다운로드 폴더에 둔 뒤
start_demo.bat
```
`start_demo.bat` 은 `tools\install_demo.ps1` 을 실행합니다. 처음에는 설치를 하고, 두 번째부터는 바로 서버를 켭니다.

### 방법 C. 수동 실행 (개발용)
```powershell
cd server
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python ..\client\tools\fetch_vendor.py          # 웹 라이브러리 (처음 한 번)
# server\ml\models, client\assets\avatar 에 모델·아바타 파일을 넣은 뒤
echo LLM_PROVIDER=claude_code> .env
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
브라우저에서 **http://localhost:8000/app/** 을 엽니다.

### 사용 방법
1. 처음 화면에서 카메라 사용을 허용합니다. 손이 화면에 잘 보이도록 상반신이 나오게 앉습니다.
2. **단어 연습 / 상황별 문장 / 자유 대화** 중 하나를 고릅니다.
3. 선생님 동작을 보고 따라 한 뒤 손을 내리면 판정과 교정 피드백이 나옵니다.
4. 정확도를 높이려면 **데이터 수집 → 내 손 등록**에서 단어마다 몇 번 등록합니다.
5. 장갑을 쓸 때는 **기기 점검 → 장갑 보정**으로 손에 맞춥니다.
6. 수업이 끝나면 리포트(오답노트, 내 동작 리플레이, 선생님 동작 다시 보기)를 확인합니다.

### 문제 해결
| 증상 | 해결 |
|---|---|
| 화면에 `서버: 끊김` | 노트북이 절전에서 깨어난 경우입니다. 브라우저에서 F5 |
| 웹캠이 안 잡힘 | 다른 앱(Teams, Zoom 등)을 닫고, 안 되면 Shift를 누른 채 시스템 종료 후 다시 켜기 |
| 자유 대화가 답을 안 함 | 터미널에서 `claude` 를 실행해 로그인 상태 확인 |
| `모델 묶음이 없습니다` | `handtalk_demo_assets.zip.001 ~ .008` 을 모두 받았는지 확인 |

---

## 4. 저장소에 없는 파일 (라이선스)

이 공개 저장소에는 **코드만** 있습니다. 아래 파일은 AI Hub 데이터로 학습했거나 메타휴먼에서 나온 것이라 라이선스상 공개하지 않습니다.

- `server/ml/models/` — 단어 인식(`sign_recognizer.onnx`, `labels.txt`), 카메라 단어 인식(`camera_words.onnx`, `camera_words.json`), 상황 문장 예시(`sentence_templates.npz`), 문장 인식(`sentence_recognizer.onnx`, `glosses.json`), 수어 동작 생성(`sign_motion/`), 손 모양(`handshapes.json`, `handshape_lexicon.npz`), 쉬는 손 자세(`rest_pose.json`), 문장 예시(`ksl_sentences.json`)
- `client/assets/avatar/` — 웹 메타휴먼(GLB), 기준 포즈, 몸 충돌 높이맵(`body_grid.json`), `client/assets/lexicon.json`
- `client/vendor/` — 공개 라이브러리 (`python client/tools/fetch_vendor.py` 로 받을 수 있음)

평가·검증용 묶음(`handtalk_demo_assets.zip.*`)이 필요하면 팀에 요청해 주세요. 직접 학습하려면 [AI Hub 수어 영상 데이터](https://aihub.or.kr) 사용 신청 후 `ml/` 의 학습 스크립트를 사용합니다 ([`ml/README.md`](ml/README.md), [`ml/TRAINING.md`](ml/TRAINING.md)).

---

## 5. 폴더 구조
```
handTalk/
├── start_demo.bat              # 원클릭 설치·실행
├── tools/install_demo.ps1      # 설치 스크립트
├── client/                     # 웹앱 (http://localhost:8000/app/)
│   ├── index.html
│   ├── src/core/               # camera.js, face-worker.js, session.js, ws.js, ble_glove.js …
│   ├── src/views/              # home, learn, lab, devices, history, settings, studio
│   ├── styles/  assets/  tools/fetch_vendor.py
├── server/                     # FastAPI 서버
│   └── app/
│       ├── api/ws/session.py   # WebSocket 세션
│       └── services/
│           ├── sync/fusion.py          # 카메라 + 장갑 → 272차원 특징
│           ├── recognition/            # 단어·문장·내 손(kNN)·비수지 신호, 장갑 수신
│           ├── tutor/                  # 커리큘럼, 판정·교정, LLM, 한국수어 문법, 리포트
│           └── avatar/                 # 동작 생성, 표정, IK, 관절 한계, 몸 충돌
├── ml/                         # 학습 코드 (전처리, 단어·문장 모델, 동작 생성)
└── firmware/esp32/             # 스마트 장갑 펌웨어
```

---

## 6. 팀

| 이름 | 역할 |
|---|---|
| 오성현 | 인식 모델, 아바타, 동작 생성, 웹앱, 대화(LLM), 발표자료 |
| 김경환 | 스마트 장갑 하드웨어(ESP32·굽힘 센서), 펌웨어, 연결·테스트 |
| 김동성 | 데이터 검증, 정량 실험, 앱 검수, 시연 영상 촬영, 수어 엔진 초기 버전 |

## 7. 데이터 출처
- 한국지능정보사회진흥원(NIA) AI Hub 「수어 영상」 데이터
- 단어 설명: 국립국어원 「한국수어사전」
