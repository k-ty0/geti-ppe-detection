"""
2단계 감지: (1) 사람 감지 모델로 사람을 찾고 -> (2) 분류 모델로 그 사람이 안전모·조끼를 했는지 판단

- 두 모델 모두 Geti에서 학습하고 OpenVINO 형식으로 내려받은 것을 써요.
- 분류 라벨은 helmet_vest / helmet_no_vest / no_helmet_vest / no_helmet_no_vest 4개예요.

실행 방법 (저장소 맨 위 폴더에서):
    사진: python two_stage_infer.py --det <사람감지 model.xml> --cls <분류 model.xml> --source <사진>
    영상: python two_stage_infer.py --det ... --cls ... --source <영상> --save demo\\two_stage.mp4
    웹캠: python two_stage_infer.py --det ... --cls ...
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

from geti_infer import IMAGE_TYPES, load_model, predict  # 감지 모델 읽기·실행은 기존 코드 재사용
from make_helmet_cls import head_crop  # 안전모 모델 학습 때와 같은 방법으로 머리 부분 자르기

# 착용 상태별 박스 색 (BGR)
COLORS = {
    "helmet_vest": (0, 200, 0),  # 초록: 둘 다 착용
    "helmet_no_vest": (0, 140, 255),  # 주황: 조끼 없음
    "no_helmet_vest": (0, 140, 255),  # 주황: 안전모 없음
    "no_helmet_no_vest": (0, 0, 255),  # 빨강: 둘 다 없음
}


def load_classifier(xml_path):
    """분류 모델을 읽어요. 라벨 이름과 전처리 값은 model.xml 안의 메모(rt_info)에서 꺼내요."""
    core = ov.Core()
    model = core.read_model(xml_path)
    info = model.get_rt_info()["model_info"]

    def get(key, default=""):
        return info[key].astype(str) if key in info else default

    labels = get("labels").split()
    _, _, h, w = model.inputs[0].get_shape()
    prep = {
        "size": (w, h),
        "bgr": get("reverse_input_channels", "False") == "True",
        "mean": np.array(get("mean_values", "0 0 0").split(), np.float32),
        "scale": np.array(get("scale_values", "1 1 1").split(), np.float32),
    }
    return core.compile_model(model, "CPU"), labels, prep


def classify(compiled, crop_bgr, labels, prep):
    """잘라 낸 사람 사진 1장 -> (라벨 이름, 확률)."""
    img = crop_bgr if prep["bgr"] else cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = cv2.resize(img, prep["size"]).astype(np.float32)
    x = ((x - prep["mean"]) / prep["scale"]).transpose(2, 0, 1)[None]
    out = compiled(x)
    # 출력 중 '라벨 개수'만큼 숫자가 있는 것을 점수로 사용
    scores = next(v.reshape(-1) for v in out.values() if v.size == len(labels))
    if not np.isclose(scores.sum(), 1.0, atol=1e-3):  # 확률이 아니면 softmax로 바꾸기
        e = np.exp(scores - scores.max())
        scores = e / e.sum()
    k = int(scores.argmax())
    return labels[k], float(scores[k])


# 사람 박스의 최소 '세로/가로' 비율. 이보다 납작하면(가려진 사람) 분류용으로 자를 때만 아래로 늘림.
# 1.9 = 학습 데이터 사람 박스의 중간값 (시험지를 보고 고른 값이 아님). 0이면 끔.
MIN_HW = 1.9


def run_frame(frame, det, cls, pad=0.05, helmet=None, min_hw=None):
    """프레임 1장: 사람 찾기 -> 사람마다 착용 판단 -> 그리기. 찾은 사람 목록을 돌려줘요.

    helmet 모델을 주면: 안전모는 사람 박스 위쪽(머리 부분)만 잘라서 따로 판단하고,
    조끼는 기존 4가지 분류 결과에서 가져와요.
    """
    d_compiled, d_labels, d_thr, d_prep = det
    boxes, _, back = predict(d_compiled, frame, d_prep)
    sx, sy, dx, dy = back
    H, W = frame.shape[:2]
    people = []
    for x1, y1, x2, y2, score in boxes:
        if score < d_thr:
            continue
        # 모델 좌표 -> 원래 사진 좌표
        X1, Y1, X2, Y2 = (x1 - dx) * sx, (y1 - dy) * sy, (x2 - dx) * sx, (y2 - dy) * sy
        r = MIN_HW if min_hw is None else min_hw
        Yc = Y2  # 분류용으로 자를 때 쓸 아래쪽 끝 (화면에 그리는 박스는 그대로)
        if r and (Y2 - Y1) < r * (X2 - X1):
            # 가려져서 박스가 납작하게(짧게) 잡힌 사람: 학습 때 본 모양이 되도록 자르는 범위만 아래로 늘림
            Yc = Y1 + r * (X2 - X1)
        pw, ph = (X2 - X1) * pad, (Yc - Y1) * pad  # 학습 때처럼 주변 여백을 조금 줌
        a1, b1 = max(0, int(X1 - pw)), max(0, int(Y1 - ph))
        a2, b2 = min(W, int(X2 + pw)), min(H, int(Yc + ph))
        if a2 - a1 < 8 or b2 - b1 < 8:
            continue
        name, prob = classify(cls[0], frame[b1:b2, a1:a2], cls[1], cls[2])
        if helmet is not None:
            crop = head_crop(frame, (X1, Y1, X2 - X1, Y2 - Y1))  # 학습 때와 같은 방법으로 머리 부분 자르기
            if crop is not None:
                head, hp = classify(helmet[0], crop, helmet[1], helmet[2])
                vest = "no_vest" if name.endswith("no_vest") else "vest"
                name, prob = f"{head}_{vest}", min(prob, hp)
        people.append((name, prob, (int(X1), int(Y1), int(X2), int(Y2))))

    for name, prob, (a1, b1, a2, b2) in people:
        color = COLORS.get(name, (255, 255, 255))
        cv2.rectangle(frame, (a1, b1), (a2, b2), color, 3)
        cv2.putText(frame, f"{name} {prob:.2f}", (a1, max(b1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return people


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True, help="사람 감지 model.xml")
    ap.add_argument("--cls", required=True, help="착용 분류 model.xml")
    ap.add_argument("--helmet", default="", help="(선택) 안전모만 판단하는 분류 model.xml")
    ap.add_argument("--source", default="0", help="사진·영상 경로, 또는 웹캠 번호")
    ap.add_argument("--out", default="images/two_stage_result.jpg", help="결과 사진 저장 경로")
    ap.add_argument("--save", default="", help="영상·웹캠 결과를 mp4로 저장할 경로")
    args = ap.parse_args()

    det = load_model(args.det)
    cls = load_classifier(args.cls)
    helmet = load_classifier(args.helmet) if args.helmet else None

    if Path(args.source).suffix.lower() in IMAGE_TYPES:
        image = cv2.imread(args.source)
        start = time.perf_counter()
        people = run_frame(image, det, cls, helmet=helmet)
        ms = (time.perf_counter() - start) * 1000
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.out, image)
        for name, prob, _ in people:
            print(f"  {name} ({prob:.2f})")
        print(f"사람 {len(people)}명, {ms:.0f}ms (첫 실행이라 준비 시간 포함), 결과: {args.out}")
        return

    cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW) if args.source.isdigit() else cv2.VideoCapture(args.source)
    writer, fps = None, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        start = time.perf_counter()
        run_frame(frame, det, cls, helmet=helmet)
        ms = (time.perf_counter() - start) * 1000
        fps = 0.9 * fps + 0.1 * (1000 / ms) if fps else 1000 / ms
        cv2.putText(frame, f"CPU {fps:.1f} FPS", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
            writer.write(frame)
        cv2.imshow("2-stage (q: quit)", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
