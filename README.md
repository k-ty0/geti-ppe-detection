# Geti 안전장비 착용 감지 (MLOps 실습)

Intel Geti로 공사장 사진의 **안전모 · 안전조끼 착용 여부**를 감지하는 모델을 학습하고,
내려받은 OpenVINO 모델을 **CPU에서 실행**한 실습입니다.

![예시 사진 결과](images/result.jpg)

## 데이터

| 항목 | 내용 |
|---|---|
| 사진 수 | 990장 (박스가 있는 사진 989장) |
| 라벨 | `helmet`, `no_helmet`, `vest`, `no_vest` (4개) |
| 라벨별 박스 수 (약) | vest 1,800 · helmet 1,570 · no_helmet 800 · no_vest 570 |

- 라벨 수는 Geti Statistics 그래프에서 읽은 대략값입니다.
- 원본 데이터셋의 12개 라벨 중 4개만 사용했고, 원본 라벨은 바꾸지 않았습니다.

## 학습 결과 (Geti)

| 모델 | 입력 크기 | 점수 | 모델 크기 (FP32) |
|---|---|---|---|
| ATSS-MobileNetV2 | 992×800 | 84.3% | 10.21 MB |
| YOLOX-S | 640×640 | 86% | 36.15 MB |
| YOLOX-S | 800×800 | 89.2% | 36.15 MB |

라벨별 점수 (F-measure, test)

| 라벨 | ATSS-MobileNetV2 | YOLOX-S 640 | YOLOX-S 800 |
|---|---|---|---|
| vest | 0.91 | 0.93 | 0.94 |
| helmet | 0.85 | 0.88 | 0.90 |
| no_helmet | 0.78 | 0.71 | 0.81 |
| no_vest | 0.67 | 0.76 | 0.78 |

- 세 모델 모두 박스 수가 적은 `no_helmet`, `no_vest` 점수가 낮았습니다.
- 입력을 640에서 800으로 키우자 `no_helmet`이 0.71 → 0.81로 가장 많이 올랐습니다. (작게 찍힌 머리를 더 잘 찾을 것이라는 예상과 같은 방향)
- 테스트 사진이 약 100장이라 몇 %p 차이는 확실한 차이라고 보기 어렵습니다.

## INT8 양자화와 CPU 속도

Geti의 Post-training optimization으로 INT8 모델을 만들고, CPU 속도를 직접 측정했습니다.

| 모델 | 정밀도 | 점수 | 크기 | 모델 추론 | 사진 준비 + 추론 |
|---|---|---|---|---|---|
| ATSS-MobileNetV2 | FP16 | 84.3% | 5.74 MB | 약 54 ms | 약 68~73 ms (약 14 FPS) |
| YOLOX-S 800 | FP16 | 89.2% | 18.4 MB | 약 75 ms | 약 86 ms (약 12 FPS) |
| YOLOX-S 800 | INT8 | 88.5% | 9.75 MB | 약 39 ms | 약 48 ms (약 21 FPS) |

- 측정 환경: AMD Ryzen 5 5600, 1920×1080 사진, 100번 측정의 중간값을 3번 반복
- INT8로 바꾸니 점수는 0.7%p 낮아지고, 모델 추론은 약 1.9배 빨라졌습니다.

## 실패 장면을 데이터에 추가해 다시 학습

![클로즈업 실패 사례](images/fail_closeup_int8.jpg)

YOLOX-S 800 INT8 모델(V4)은 얼굴을 가까이 찍은 영상(Mixkit 1440)에서 안전모를 `vest`로 판단하고 `helmet`은 찾지 못했습니다.
(같은 영상에서 ATSS 모델은 안전모를 쓴 사람에게 `no_helmet`도 같이 표시했습니다. [사진](images/fail_closeup_atss.jpg))

그래서 이 영상의 **앞 2/3에서 26장**을 뽑아 라벨링(`helmet`/`no_helmet` + `vest`)하고, 같은 설정(YOLOX-S, 입력 800)으로 다시 학습했습니다(V5).
**뒤 1/3(98장면)은 학습에 쓰지 않고** 확인용으로 남겼습니다.

![재학습 전후](images/retrain_holdout.jpg)
(위: V4, 아래: V5 · 학습에 안 쓴 장면)

| 학습에 안 쓴 98장면 (INT8) | V4 | V5 |
|---|---|---|
| helmet 찾음 | 0% | 100% |
| 몸에서 vest 찾음 | 1% | 100% |
| 안전모를 vest로 틀림 | 100% | 3% |

다른 영상에서의 변화 (3프레임마다 검사)

- Mixkit 1443 (뒷모습): `helmet`, `vest`를 더 꾸준히 찾음
- Mixkit 1459 (미착용): 거의 같음
- Mixkit 1436 (2명): 주황 안전모 뒷모습에 `no_helmet`도 같이 나오는 장면이 늘어남 (34회 → 82회)

Geti 테스트 라벨별 점수 (V4 → V5): vest 0.94 → 0.96, helmet 0.90 → 0.89, no_helmet 0.81 → 0.82, no_vest 0.78 → 0.73
(사진을 추가하면서 테스트 세트가 바뀌었을 수 있어 직접 비교는 조심해야 합니다.)

## 처음 보는 영상 32장으로 다시 채점

Geti 기본 테스트는 공사장 사진이라 V4와 V5의 차이를 보여 주지 못했습니다.
그래서 Mixkit 영상 4개(1436, 1440, 1443, 1459)에서 **학습에 안 쓴 장면을 8장씩** 뽑아 직접 라벨링하고,
Geti testing set으로 만들어 모든 버전을 같은 시험지로 채점했습니다. (1440은 학습에 안 쓴 뒤 1/3에서만 뽑음)

| 버전 | 바꾼 것 | Geti 기본 테스트 | 영상 32장 (INT8) | 50% 미만 사진 |
|---|---|---|---|---|
| V4 | 기준 (990장, 입력 800) | 89% | 76% | 10장 (클로즈업 8장은 0%, 뒷모습 2장은 50%) |
| V5 | + 클로즈업 26장 | 89% | 89% | 5장 (뒷모습 5장, 모두 50%) |
| V6 | V5 + Patience 20 | 88% | 74% | - |
| V7 | V5 + 입력 1024 | 89% | 76% | - |
| V8 | V5와 같은 설정으로 다시 학습 (재현성 확인) | 87% | 81% | 10장 (뒷모습+전화 5장은 50%, 사다리 장면 4장은 40%, 클로즈업 1장은 0%) |

- 같은 설정(V5, V8)으로 다시 학습해도 Geti 기본 테스트가 89% → 87%, 영상 32장이 89% → 81%로 달라졌습니다. 영상 시험은 사진이 32장뿐이라 흔들림이 더 큽니다.
- 그래서 V5의 89%에는 운이 일부 섞여 있을 수 있습니다. V5, V8 모두 V4(76%)보다는 높았습니다.
- V8은 V5에서 50% 이상이었던 사다리 장면(4장, 40%)과 클로즈업(1장, 0%)에서 점수가 낮았습니다. 뒷모습+전화 5장(50%)은 V5와 같았습니다.
- 입력을 1024로 키운 V7은 Geti 기본 테스트 89%로 V5와 같았지만, 영상 32장에서는 76%였습니다.
- V5가 오른 이유는 대부분 클로즈업 8장입니다. 같은 영상의 다른 장면을 학습했기 때문에 유리한 조건입니다.
- 뒷모습 + 전화 장면(1443)은 50%(반만 맞힘) 사진이 2장 → 5장으로 늘었습니다.
- V6는 더 오래 학습했는데 영상 점수가 떨어졌습니다. 영상이 4종류뿐이라 확실하다고 보기는 어렵습니다.

## 한계

- 클로즈업 개선은 한 사람 · 한 영상에서만 확인했습니다.
- V5는 주황 안전모 뒷모습에 `no_helmet`을 같이 표시하기도 합니다.
- 웹캠(실내, 가까이 앉은 상태)에서는 `no_helmet`은 찾지만 `no_vest`는 찾지 못했습니다.
- 예시 사진에서 YOLOX 모델은 베이지색 조끼를 `no_vest`로 판단했습니다. (ATSS는 `vest`)
- 학습 사진이 대부분 멀리서 찍은 공사장 사진이라, 가까이 찍은 장면이나 실내 환경에 약한 것으로 보입니다.

## 실행 방법

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Geti의 Model variants에서 OpenVINO 모델을 내려받아 압축을 푼 뒤:

```powershell
# 사진
.\.venv\Scripts\python.exe geti_infer.py --model <model.xml 경로> --source <사진 경로>
# 웹캠 (q 또는 ESC로 종료)
.\.venv\Scripts\python.exe geti_infer.py --model <model.xml 경로>
# 영상 + 결과 저장
.\.venv\Scripts\python.exe geti_infer.py --model <model.xml 경로> --source <영상 경로> --save demo\demo.mp4
```

Geti 예제 코드(geti-sdk)는 Python 3.12까지만 지원해서, `model.xml`에 들어 있는 설정(라벨, 입력 크기, 전처리)을 읽어
OpenVINO로 직접 실행하는 코드를 작성했습니다. 모델 파일과 데모 영상은 저장소에 올리지 않았습니다.

## 출처

- **데이터셋**: Ultralytics Construction-PPE Dataset, Ultralytics team, 2026, CC BY 4.0
  - https://docs.ultralytics.com/datasets/detect/construction-ppe
  - 변경 사항: 12개 라벨 중 4개(`helmet`, `no_helmet`, `vest`, `no_vest`)만 사용
  - `images/result.jpg`는 이 데이터셋 사진에 모델 결과를 그린 것입니다.
- **테스트 영상**: Mixkit 무료 영상 (Mixkit Stock Video Free License) — https://mixkit.co/license/
  - `images/fail_closeup_*.jpg`, `images/retrain_holdout.jpg`는 Mixkit 1440 영상 장면에 모델 결과를 그린 것입니다.
  - 재학습에 추가한 26장도 Mixkit 1440 영상에서 뽑았습니다.
