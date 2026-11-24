# 인수인계 메모 (2026-11-24 새벽 기준)

다른 컴퓨터의 Claude에게: 이 파일과 README.md를 먼저 읽고 이어서 도와주세요.

## 나에 대해 / 작업 규칙
- 08년생, 코딩 배우는 중. 설명은 **한국어로, 초보자도 이해할 수 있게** 해 주세요.
- 모르는 용어는 설명해 주고, **정확한 정보만** 알려 주세요. 짐작이면 짐작이라고 말해 주세요.
- 커밋 전에 무엇이 바뀌었는지 먼저 알려 주세요. 커밋 메시지는 한국어로.
- 모델 파일(`*.xml`, `*.bin`), 영상(`*.mp4`)은 커밋하지 않아요.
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

| 버전 | 바꾼 것 | Geti 기본 테스트 | 영상 32장 (INT8) |
|---|---|---|---|
| V4 | 기준 (990장, 입력 800, Patience 10) | 89% | 76% |
| **V5** | + 클로즈업 26장 (1015장) | 89% | **89%** |
| V6 | V5 + Patience 20 | 88% | 74% |
| V7 | V5 + 입력 1024 | 89% | 76% |
| V8 | V5와 같은 설정으로 재학습 | 87% | 81% (50% 미만 10장: 전화 5장 50%, 사다리 4장 40%, 클로즈업 1장 0%) |
| **V9** | V5 + Roboflow 46장 + Mixkit 1442 16장 (1077장) | 89% | **94%** (50% 미만 1장, 전화) |

- V9: Roboflow 사진은 원래 라벨을 버리고 직접 라벨링. 1442는 시험지 1443과 같은 촬영으로 보여 유리한 조건 → 발표 때 함께 말하기.
- 업로드에 쓴 사진 62장은 원래 컴퓨터에만 있음 (`data/v9_sources.csv`로 Roboflow 사진 다시 찾을 수 있음)

- V4→V5 향상은 대부분 클로즈업 8장 덕분. 뒷모습+전화(1443) 장면은 50% 사진이 2→5장으로 늘어남.
- 같은 설정(V5, V8)인데 Geti 점수가 2%p 달라짐 → 1~2%p 차이는 흔들림일 수 있음.
- 웹캠(실내, 가까이 앉은 상태)에서는 no_helmet만 찾고 no_vest는 못 찾음 → 웹캠 데모는 하지 않음.

## 남은 일
1. ~~V8 영상 점수 확인~~ → **81%** (50% 미만 10장). V5 89%와 V4 76% 사이 → V5 점수에 운이 일부 섞였을 수 있음. 발표 자료 영상 시험 슬라이드에 반영
2. **DFine-X**: 11-24 V8 채점 뒤에 학습 걸기로 함 (같은 1015장, 모델만 바꿈). 끝나면 INT8 만들어 같은 방법(`test_videos`)으로 채점, 발표 전에 안 끝나면 발표에서는 뺌
3. ~~V7 Geti 기본 테스트 점수~~ → 89% (입력 1024 확인)
4. 발표 자료 5분 안에 끝나는지 연습 (지금 10장 → 줄이면 배포+영상결과 슬라이드 합치기). 미리캔버스로 직접 다시 만들 수도 있음
5. ~~README 표의 V7, V8 칸 채우기~~ → 완료

## 파일 위치
- **코드·README**: 이 저장소 (비공개 `k-ty0/geti-ppe-detection`)
- **발표 자료**: claude.ai 슬라이드 https://claude.ai/artifact/Hcx2w6n5QyQmGfJuW8bTvY (같은 claude 계정으로 로그인하면 열림, PPT로 내보내기 가능)
- **Geti**: 학교 Geti 서버, 프로젝트 이름 `geti_helmet`

### 원래 컴퓨터에만 있는 것 (저장소에 없음)
- 데모 영상: `demo/demo_int8.mp4`, `demo/demo_danger_int8.mp4` (**V4 INT8**으로 만든 것, V5 아님)
  - 발표 때 영상은 틀지 않기로 함 (슬라이드의 장면 사진만 사용)
- Geti 모델 파일: `Downloads/geti_yolox/int8_v5` (V5 INT8) 등 → 다른 컴퓨터에서는 Geti Model variants에서 다시 내려받으면 됨
- 테스트 영상: Mixkit 1436, 1440, 1443, 1459 (https://mixkit.co/free-stock-video/construction/ 에서 다시 받을 수 있음)

## 다른 컴퓨터에서 코드 돌리기
```powershell
git clone https://github.com/k-ty0/geti-ppe-detection.git
cd geti-ppe-detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe geti_infer.py --model <model.xml 경로> --source <영상 경로> --save demo\demo.mp4
```
