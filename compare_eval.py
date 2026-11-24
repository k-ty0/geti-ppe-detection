"""1단계 모델(V9)과 2단계 모델(사람 감지 + 착용 분류)을 같은 시험지·같은 기준으로 채점하는 코드.

채점 기준 (사람 단위):
- 정답: 시험지 라벨의 머리 박스 + 몸 박스를 짝지어 만든 '사람' (pair_person.py와 같은 방법)
- 예측: 1단계는 예측한 머리·몸 박스를 같은 방법으로 짝지어 사람으로 만들고,
        2단계는 사람 감지 박스 + 분류 결과를 그대로 씀
- 정답 사람과 예측 사람의 박스가 충분히 겹치면(IoU 0.5 이상) 같은 사람으로 보고
  안전모(helmet/no_helmet)와 조끼(vest/no_vest)를 맞혔는지 센다.
- 겹치는 예측이 없으면 '놓침'.

예시:
  python compare_eval.py --test <test_videos 내보낸 폴더> --v9 <V9 model.xml>
                         --det <사람감지 model.xml> --cls <분류 model.xml>
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from geti_infer import load_model, predict
from pair_person import pair_boxes
from presence_infer import judge
from two_stage_infer import load_classifier, run_frame


def iou(a, b):
    """두 박스(x, y, w, h)가 겹치는 정도 (0~1)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(1e-6, a[2] * a[3] + b[2] * b[3] - inter)


def v9_people(model, image):
    """1단계 모델: 박스 예측 -> 머리·몸 짝짓기 -> 사람 목록."""
    compiled, labels, thr, prep = model
    boxes, label_ids, (sx, sy, dx, dy) = predict(compiled, image, prep)
    anns = []
    for (x1, y1, x2, y2, s), lid in zip(boxes, label_ids):
        if s < thr:
            continue
        X1, Y1, X2, Y2 = (x1 - dx) * sx, (y1 - dy) * sy, (x2 - dx) * sx, (y2 - dy) * sy
        anns.append({"label_id": int(lid), "bbox": [X1, Y1, X2 - X1, Y2 - Y1]})
    persons, _, _ = pair_boxes(anns, labels)
    return [(p["head"], p["body"], p["bbox"]) for p in persons]


def two_stage_people(det, cls, image, helmet=None, min_hw=None):
    """2단계 모델: 사람 감지 + 분류 (+ 안전모 모델) -> 사람 목록."""
    out = []
    for name, _, (x1, y1, x2, y2) in run_frame(image.copy(), det, cls, helmet=helmet, min_hw=min_hw):
        head, body = ("helmet" if name.startswith("helmet") else "no_helmet",
                      "vest" if name.endswith("_vest") and not name.endswith("no_vest") else "no_vest")
        out.append((head, body, [x1, y1, x2 - x1, y2 - y1]))
    return out


def score(gt, pred, stats):
    """정답 사람마다 가장 많이 겹치는 예측 사람을 찾아 맞혔는지 센다."""
    used = set()
    for g in gt:
        best, bi = 0.0, -1
        for i, p in enumerate(pred):
            if i in used:
                continue
            v = iou(g["bbox"], p[2])
            if v > best:
                best, bi = v, i
        stats["people"] += 1
        if best < 0.5:
            stats["missed"] += 1
            continue
        used.add(bi)
        h_ok, v_ok = pred[bi][0] == g["head"], pred[bi][1] == g["body"]
        stats["helmet_ok"] += h_ok
        stats["vest_ok"] += v_ok
        stats["both_ok"] += h_ok and v_ok
    stats["extra"] += len(pred) - len(used)  # 정답에 없는 사람을 찾은 경우


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="test_videos를 Datumaro로 내보내 압축 푼 폴더")
    ap.add_argument("--v9", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--cls", required=True)
    ap.add_argument("--helmet", default="", help="(선택) 안전모만 판단하는 분류 model.xml")
    ap.add_argument("--presence", default="", help="(선택) person/helmet/vest 감지 model.xml (No 라벨 없는 방식)")
    ap.add_argument("--min-hw", type=float, nargs="*", default=[],
                    help="(선택) 짧은 사람 박스를 늘리는 최소 세로/가로 비율들. 예: 1.6 1.9")
    args = ap.parse_args()

    root = Path(args.test)
    data = json.load(open(root / "annotations" / "default.json", encoding="utf-8-sig"))
    names = [c["name"] for c in data["categories"]["label"]["labels"]]
    v9, det, cls = load_model(args.v9), load_model(args.det), load_classifier(args.cls)

    keys = ["people", "missed", "helmet_ok", "vest_ok", "both_ok", "extra"]
    res = {"V9 (1단계)": dict.fromkeys(keys, 0), "2단계": dict.fromkeys(keys, 0)}
    helmet = load_classifier(args.helmet) if args.helmet else None
    if helmet:
        res["2단계 + 안전모 모델"] = dict.fromkeys(keys, 0)
    for r in args.min_hw:
        res[f"2단계 + 짧은 박스 늘리기({r})"] = dict.fromkeys(keys, 0)
    presence = load_model(args.presence) if args.presence else None
    if presence:
        res["No 없는 방식 (person/helmet/vest + 규칙)"] = dict.fromkeys(keys, 0)
    unpaired = 0
    for item in data["items"]:
        anns = [a for a in item.get("annotations", []) if a.get("type") == "bbox"]
        gt, lh, lb = pair_boxes(anns, names)
        unpaired += len(lh) + len(lb)
        img_path = root / "images" / "default" / item["image"]["path"]
        image = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
        score(gt, v9_people(v9, image), res["V9 (1단계)"])
        score(gt, two_stage_people(det, cls, image, min_hw=0), res["2단계"])  # 늘리기 끈 원래 2단계
        if helmet:
            score(gt, two_stage_people(det, cls, image, helmet, min_hw=0), res["2단계 + 안전모 모델"])
        for r in args.min_hw:
            score(gt, two_stage_people(det, cls, image, min_hw=r), res[f"2단계 + 짧은 박스 늘리기({r})"])
        if presence:
            score(gt, judge(presence, image)[0], res["No 없는 방식 (person/helmet/vest + 규칙)"])

    print(f"시험지 {len(data['items'])}장 (짝이 안 맞아 채점에서 빠진 정답 박스 {unpaired}개)")
    for k, s in res.items():
        n = max(1, s["people"])
        print(f"[{k}] 정답 사람 {s['people']}명 | 놓침 {s['missed']} | "
              f"안전모 맞힘 {s['helmet_ok']}/{n} ({s['helmet_ok'] / n:.0%}) | "
              f"조끼 맞힘 {s['vest_ok']}/{n} ({s['vest_ok'] / n:.0%}) | "
              f"둘 다 맞힘 {s['both_ok']}/{n} ({s['both_ok'] / n:.0%}) | 정답에 없는 사람 {s['extra']}")


if __name__ == "__main__":
    main()
