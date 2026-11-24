# 인수인계 메모 (2026-11-24 저녁 기준)

다른 컴퓨터의 Claude에게: 이 파일과 README.md를 먼저 읽고 이어서 도와주세요.

## 나에 대해 / 작업 규칙
- 08년생, 코딩 배우는 중. 설명은 **한국어로, 초보자도 이해할 수 있게** 해 주세요.
- 모르는 용어는 설명해 주고, **정확한 정보만** 알려 주세요. 짐작이면 짐작이라고 말해 주세요.
- 커밋 전에 무엇이 바뀌었는지 먼저 알려 주세요. 커밋 메시지는 한국어로.
- 모델 파일(`*.xml`, `*.bin`), 영상(`*.mp4`), 사진 파일은 커밋하지 않아요. (사진은 출처 목록 CSV만)
- 발표 자료에는 **한 것만, 부풀림 없이** 써요. 자랑하는 말투나 화려한 꾸밈은 싫어해요.

## 과제
- MLOps 실습: Raw data 300장 이상(3MB 이하), 라벨 3개 이상, Intel Geti에 올려 학습·배포, PPT 제작
- **발표: 2026-11-24 15시, 5분 이내**

## 지금까지 한 것 (자세한 숫자는 README.md)
1. Geti에 Ultralytics Construction-PPE 사진 990장, 라벨 4개(helmet, no_helmet, vest, no_vest)
2. 모델 비교: ATSS 84.3% / YOLOX-S 640 86% / **YOLOX-S 800 89.2% (V4)**
3. INT8 양자화: 점수 −0.7%p, CPU 모델 추론 약 1.9배 빠름 (약 21 FPS, Ryzen 5 5600)
4. `geti_infer.py`: Geti 예제가 Python 3.12까지만 돼서, OpenVINO로 직접 돌리는 코드 작성 (사진·영상·웹캠)
5. 클로즈업 영상(Mixkit 1440)에서 V4가 안전모를 vest로 틀림 → 앞 2/3에서 26장 추가 라벨링 → **V5** 재학습
   → 학습에 안 쓴 뒤 1/3에서 helmet 0% → 100%
6. Geti testing set `test_videos` (영상 4개 × 8장 = 32장, 학습에 안 쓴 장면) 직접 만들어 채점
7. (11-24) V7·V8 확인, 틀린 장면과 비슷한 사진 62장 추가해 **V9** 학습
8. (11-24) 2단계 방식(사람 감지 → 착용 분류) 시도 → 대표 모델은 **V9 유지**

| 버전 | 바꾼 것 | Geti 기본 테스트 | 영상 32장 (INT8) |
|---|---|---|---|
| V4 | 기준 (990장, 입력 800, Patience 10) | 89% | 76% |
| V5 | + 클로즈업 26장 (1015장) | 89% | 89% |
| V6 | V5 + Patience 20 | 88% | 74% |
| V7 | V5 + 입력 1024 | 89% | 76% |
| V8 | V5와 같은 설정으로 재학습 | 87% | 81% (50% 미만 10장: 전화 5장 50%, 사다리 4장 40%, 클로즈업 1장 0%) |
| **V9** | V5 + Roboflow 46장 + Mixkit 1442 16장 (1077장) | 89% | **94%** (50% 미만 1장, 전화) |

- V9: Roboflow 사진은 원래 라벨을 버리고 직접 라벨링. 1442는 시험지 1443과 같은 촬영으로 보여 유리한 조건 → 발표 때 함께 말하기.
- V9의 94%는 "약점 장면 32장" 점수. 일반 공사장 사진 점수(Geti 기본 89%)는 유지 → "기존 성능은 유지하면서 약점 장면이 좋아짐"으로 말하기.
- 같은 설정(V5 89%, V8 81%)에서도 영상 점수가 흔들림 → V9도 한 번 학습한 결과.
- 웹캠(실내, 가까이 앉은 상태)에서는 no_helmet만 찾고 no_vest는 못 찾음 → 웹캠 데모는 하지 않음.

### 2단계 방식 시도 (11-24)
- 이유: 모든 모델에서 `no_vest`(0.73)·`no_helmet`(0.82)가 가장 낮음 → "없는 것 찾기" 대신 "사람 찾고 → 착용 여부 고르기"
- 데이터: `geti_helmet`에 47장(Roboflow PPE_Kit 3, 직접 라벨링) 추가 후 내보냄(1122장) → `pair_person.py`로 머리·몸 박스를 짝지어 사람 박스로 변환 (다시 라벨링 안 함)
- Geti 작업 연결(Detection→Classification) 프로젝트는 데이터 가져오기가 안 돼서 **프로젝트를 따로** 만들고 코드(`two_stage_infer.py`)로 연결
- 같은 시험지·사람 단위 채점(`compare_eval.py`, 사람 42명):

| | 안전모 | 조끼 | 둘 다 |
|---|---|---|---|
| V9 (1단계) | **90%** | 90% | **90%** |
| 2단계 | 79% | **95%** | 79% |
| 2단계 + 안전모 모델(머리만 잘라 판단) | 79% | 95% | 79% |
| **2단계 + 짧은 박스 보정(1.9)** | **90%** | **95%** | **90%** |

- 원인: 정답 사람 박스로 자르면 기존 분류 모델이 안전모 95% → **분류가 아니라 사람 감지 박스 위치가 문제**
- 틀린 건 모두 1459(어두운 실내, 두 사람 겹침): 가려진 사람의 감지 박스가 짧음(정답의 약 68%)
- 보정: 박스가 납작하면 분류용으로 자를 때만 아래로 늘림. 기준 1.9 = 학습 데이터 사람 박스 세로/가로 중간값 (재학습 없음)
- 2.1이 93%로 더 높았지만 시험지를 보고 고른 값이라 결과로 쓰지 않음
- 보정 후 2단계 = V9와 같은 90%, 조끼는 95%, 놓친 사람 2명(V9 4명), 대신 정답에 없는 사람 6명
- 참고: 47장을 넣은 1단계 모델(V10)은 학습하지 않았음

### 웹 데모 (11-24 오후, 추가 설치 없이 파이썬 기본 기능만)
- 선생님 조언: Geti에서는 모델을 합칠 수 없으니, 웹에서 사람 박스를 그리고 그 안에 착용 여부를 표시하는 식으로 이어 붙이면 됨
- `web_demo.py`: 사진 올리기·웹캠 → 사람마다 박스 + 안전모/조끼 O·X 표 (http://127.0.0.1:8000)
- `cctv_demo.py`: CCTV 관제처럼 2×2 화면, 미착용이 보이면 그 화면만 빨간 테두리 + 경고 (http://127.0.0.1:8001)
  - 지금 화면: Pexels 높은 각도 영상 3개(3992248 어두운 공장, 32243444 공장, 34521509 철근 공사 현장) + Mixkit 1443
  - 모델이 눈높이 사진으로 학습해서, 높은 각도·어두운 공장(3992248)에서는 사람을 놓치거나 틀림
  - Pexels 4280921(창고 회의)은 털모자를 안전모로 착각해서 뺌
- 둘 다 127.0.0.1(내 컴퓨터)에서만 열림

### 'No' 라벨 없는 방식 (진행 중)
- 아이디어: 감지 모델 1개로 `person`, `helmet`, `vest`만 찾고, 사람 박스 안에 helmet/vest 박스가 없으면 '안 씀' (규칙)
- `make_presence.py`로 데이터 변환(사진 946장, person 1,915 / helmet 1,245 / vest 1,424), `presence_infer.py`가 규칙 판단
- 규칙 자체는 정답 박스로 시험해서 42/42 맞음 → 점수는 모델이 박스를 얼마나 잘 찾느냐에 달림
- Geti 프로젝트 `geti_presence`(YOLOX-S)로 학습 중이었음 → **INT8 받아서 `compare_eval.py --presence <model.xml>`로 채점해야 함**

## 남은 일
0. **`geti_presence` 학습 결과 INT8 받기 → 같은 시험지로 V9·2단계·No 없는 방식 비교 → README 반영**
1. 발표 연습 (대본 약 3분 30초로 줄여 둠)
2. (발표 뒤) 2단계 개선: 박스 보정이 1459 한 영상에서만 확인됨 → 다른 장면(새 시험 영상)에서도 확인. 정답에 없는 사람 6명 줄이기(감지 기준 점수 조정). 어두운 실내 사진 추가
3. (발표 뒤) 47장 추가한 1단계 모델(V10) 학습해서 V9와 비교
4. (선택) DFine-X는 학습하지 않음. 하려면 같은 데이터에서 모델만 바꿔 V9와 비교
5. (정리) Geti의 빈 프로젝트 `geti_helmet_2stage`는 지워도 됨

## 파일 위치
- **코드·README**: 이 저장소 (비공개 `k-ty0/geti-ppe-detection`), main에 모두 합쳐 둠
- **발표 자료 (최신)**: claude.ai 슬라이드 5장 https://claude.ai/artifact/WfUdkB3x9x4GqtSiCLjFsy (장마다 발표자 노트에 대본, 5장 노트 끝에 예상 질문)
  - 예전 10장짜리: https://claude.ai/artifact/Hcx2w6n5QyQmGfJuW8bTvY
- **Geti** (학교 서버) 프로젝트:
  - `geti_helmet`: 1단계 모델 (V4~V9), testing set `test_videos`
  - `geti_person`: 사람 감지 (YOLOX-S, 94%)
  - `geti_ppe_cls`: 착용 4가지 분류 (EfficientNet-B0, 84%)
  - `geti_helmet_cls`: 안전모만 분류 (EfficientNet-B0, 92.9%)
  - `geti_presence`: person/helmet/vest 감지 (No 없는 방식, 11-24 오후 학습 시작)
  - 다른 컴퓨터에서는 각 프로젝트 Models → Model variants → **INT8 다운로드**로 모델을 다시 받으면 됨
- 추가 사진 출처: `data/v9_sources.csv`, `data/v10_sources.csv` (Roboflow 사진 ID)

### 원래 컴퓨터에만 있는 것 (저장소에 없음)
- 바탕화면 `geti_work`: Geti에서 내보낸 데이터, 변환한 데이터(zip), 내려받은 모델(V9·사람 감지·분류·안전모 INT8), `test_videos`
- 바탕화면 `v10_upload`: 추가한 47장
- 바탕화면 `geti_work\pexels`: Pexels 영상 원본과 800px 사본 (다시 받을 곳: https://www.pexels.com/video/<번호>/ — 3992248, 32243444, 34521509)
- 바탕화면 `geti_work\presence_import.zip`: No 없는 방식 데이터 (집에서는 `make_presence.py`로 다시 만들 수 있음, Geti에서 Dataset을 Datumaro로 내보낸 폴더 필요)
- 데모 영상: `demo/demo_int8.mp4`, `demo/demo_danger_int8.mp4` (**V4 INT8**으로 만든 것) — 발표 때 영상은 틀지 않기로 함
- 테스트 영상: Mixkit 1436, 1440, 1443, 1459 (+ 학습에 쓴 1442) — https://mixkit.co/free-stock-video/construction/ 에서 다시 받을 수 있음
- 다른 컴퓨터에서는 모델을 Geti Model variants에서 다시 내려받으면 됨

## 다른 컴퓨터에서 코드 돌리기
```powershell
git clone https://github.com/k-ty0/geti-ppe-detection.git
cd geti-ppe-detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 1단계 (V9)
.\.venv\Scripts\python.exe geti_infer.py --model <model.xml 경로> --source <영상 경로> --save demo\demo.mp4
# 2단계 (사람 감지 + 착용 분류, 안전모 모델은 선택)
.\.venv\Scripts\python.exe two_stage_infer.py --det <사람감지 model.xml> --cls <분류 model.xml> --source <사진 경로>
# 웹 데모 (사진·웹캠) -> http://127.0.0.1:8000
.\.venv\Scripts\python.exe web_demo.py --det <사람감지 model.xml> --cls <분류 model.xml>
# CCTV 관제 화면 (최대 4개) -> http://127.0.0.1:8001
.\.venv\Scripts\python.exe cctv_demo.py --det <...> --cls <...> --cam "CAM 1=<영상.mp4>" --cam "CAM 2=<영상 또는 사진 폴더>"
# 같은 시험지로 비교 채점
.\.venv\Scripts\python.exe compare_eval.py --test <test_videos 폴더> --v9 <V9 model.xml> --det <...> --cls <...>
```
- 저장소 폴더 경로가 길면 Windows 260자 제한 때문에 `git clone`이 실패할 수 있음 → `git -c core.longpaths=true clone ...`
