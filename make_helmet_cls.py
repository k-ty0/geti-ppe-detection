"""안전모만 따로 판단하는 분류 모델용 데이터를 만든다.

사람 박스의 '위쪽 일부'(기본 40%)를 잘라 helmet / no_helmet 라벨을 붙인다.
(사람 전체를 줄이면 머리가 너무 작아져서 안전모가 잘 안 보이는 문제를 줄이려는 것)
실행할 때(two_stage_infer.py)도 같은 비율로 잘라야 학습과 맞는다.

예시:
  python make_helmet_cls.py --export <내보낸 폴더> --persons persons.json --out helmet_out
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

TOP = 0.40  # 사람 박스 위쪽 몇 %를 머리 부분으로 볼지 (two_stage_infer.py와 같아야 함)


def head_crop(image, box, top=TOP):
    """사람 박스(x, y, w, h)의 위쪽 top 비율만큼 잘라 낸다."""
    H, W = image.shape[:2]
    x, y, w, h = box
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(W, int(x + w)), min(H, int(y + h * top))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = image[y1:y2, x1:x2]
    s = 48 / min(crop.shape[:2])  # Geti가 너무 작은 사진(32픽셀 미만)을 안 받아서 최소 48로 키움
    if s > 1:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    s = 256 / max(crop.shape[:2])  # 너무 큰 건 줄여서 파일 크기 줄이기
    if s < 1:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--persons", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src = Path(args.export) / "images" / "default"
    out = Path(args.out)
    (out / "images" / "default").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(exist_ok=True)
    labels = ["helmet", "no_helmet"]
    items, count = [], {k: 0 for k in labels}

    for r in json.load(open(args.persons, encoding="utf-8")):
        if not r["persons"]:
            continue
        im = cv2.imdecode(np.fromfile(str(src / r["image"]["path"]), np.uint8), cv2.IMREAD_COLOR)
        for k, p in enumerate(r["persons"]):  # 짝이 맞은 사람은 모두 사용 (사진을 빼지 않아도 됨)
            crop = head_crop(im, p["bbox"])
            if crop is None:
                continue
            name = f"{Path(r['image']['path']).stem}_{k}.jpg"
            cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / "images" / "default" / name))
            items.append({"id": Path(name).stem, "image": {"path": name},
                          "annotations": [{"id": 0, "type": "label", "attributes": {}, "group": 0,
                                           "label_id": labels.index(p["head"])}]})
            count[p["head"]] += 1

    data = {"dm_format_version": "1.0", "media_type": 2,
            "infos": {"GetiProjectTask": "classification", "GetiTaskTypeLabels": [["classification", labels]]},
            "categories": {"label": {"labels": [{"name": n, "parent": "", "attributes": []} for n in labels],
                                     "attributes": []}},
            "items": items}
    json.dump(data, open(out / "annotations" / "default.json", "w", encoding="utf-8"))
    shutil.make_archive(str(out), "zip", out)
    print(f"머리 사진 {len(items)}장: {count} -> {out}.zip")


if __name__ == "__main__":
    main()
