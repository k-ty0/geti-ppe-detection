"""
'있는 것만 찾는' 감지 모델(person / helmet / vest) + 규칙으로 착용 여부 판단

규칙:
- 안전모: helmet 박스의 가운데 점이 사람 박스 안, 그리고 사람 박스 위쪽 절반에 있으면 '씀'
- 조끼:   vest 박스의 가운데 점이 사람 박스 안에 있으면 '입음'
- 한 개의 helmet/vest 박스는 한 사람에게만 줌 (가장 가까운 사람)
- 해당 박스가 없으면 '안 씀' -> no_helmet / no_vest

실행 방법:
    python presence_infer.py --model <model.xml> --source <사진 경로>
"""
import argparse
from pathlib import Path

import cv2

from geti_infer import load_model, predict

COLORS = {"ok": (0, 200, 0), "warn": (0, 140, 255), "bad": (0, 0, 255)}


def detect(model, image):
    """모델 실행 -> 라벨별 박스 목록 {'person': [(x, y, w, h, 점수)], ...}"""
    compiled, labels, thr, prep = model
    boxes, label_ids, (sx, sy, dx, dy) = predict(compiled, image, prep)
    out = {n: [] for n in labels}
    for (x1, y1, x2, y2, s), lid in zip(boxes, label_ids):
        if s < thr:
            continue
        X1, Y1, X2, Y2 = (x1 - dx) * sx, (y1 - dy) * sy, (x2 - dx) * sx, (y2 - dy) * sy
        out[labels[int(lid)]].append((X1, Y1, X2 - X1, Y2 - Y1, float(s)))
    return out


def assign(persons, items, top_only):
    """helmet/vest 박스를 사람에게 하나씩 나눠 줌. 받은 사람 번호 집합을 돌려줌."""
    got = set()
    for x, y, w, h, _ in items:
        cx, cy = x + w / 2, y + h / 2
        best, bi = None, -1
        for i, (px, py, pw, ph, _) in enumerate(persons):
            if i in got:
                continue
            inside = px <= cx <= px + pw and py <= cy <= py + (ph * 0.5 if top_only else ph)
            if not inside:
                continue
            d = abs(cx - (px + pw / 2))  # 가로 가운데에 가까울수록 그 사람 것
            if best is None or d < best:
                best, bi = d, i
        if bi >= 0:
            got.add(bi)
    return got


def judge(model, image):
    """사람마다 (안전모, 조끼, 박스) -> [('helmet'|'no_helmet', 'vest'|'no_vest', [x, y, w, h])]"""
    det = detect(model, image)
    persons = det.get("person", [])
    has_h = assign(persons, det.get("helmet", []), top_only=True)
    has_v = assign(persons, det.get("vest", []), top_only=False)
    return [("helmet" if i in has_h else "no_helmet", "vest" if i in has_v else "no_vest", list(p[:4]))
            for i, p in enumerate(persons)], det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="images/presence_result.jpg")
    args = ap.parse_args()

    model = load_model(args.model)
    image = cv2.imread(args.source)
    people, det = judge(model, image)
    for x, y, w, h, _ in det.get("helmet", []) + det.get("vest", []):
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), (200, 200, 200), 1)
    for head, body, (x, y, w, h) in people:
        n_bad = (head == "no_helmet") + (body == "no_vest")
        c = COLORS[["ok", "warn", "bad"][n_bad]]
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), c, 3)
        cv2.putText(image, f"{head} {body}", (int(x), max(int(y) - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
        print(head, body)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, image)
    print(f"사람 {len(people)}명, 결과: {args.out}")


if __name__ == "__main__":
    main()
