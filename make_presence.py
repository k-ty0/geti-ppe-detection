"""'No' 라벨을 빼고, 있는 것만 찾는 감지 데이터(person / helmet / vest)를 만든다.

- helmet, vest 박스는 그대로 두고, no_helmet, no_vest 박스는 지운다.
- 대신 머리 박스 + 몸 박스를 짝지어 만든 'person' 박스를 넣는다. (pair_person.py)
- 짝이 안 맞는 박스가 있는 사진은 뺀다. (사람 박스가 빠진 사람이 생기면 안 되므로)
- 업로드를 빠르게 하려고 사진의 긴 쪽을 최대 --max 픽셀로 줄이고, 박스도 같은 비율로 줄인다.

판단 규칙(실행할 때): 사람 박스 안에 helmet/vest 박스가 없으면 '안 씀'으로 본다. -> presence_infer.py

예시:
  python make_presence.py --export <내보낸 폴더> --out <결과 폴더>
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from pair_person import pair_boxes

LABELS = ["person", "helmet", "vest"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=1280, help="사진 긴 쪽 최대 크기")
    args = ap.parse_args()

    src = Path(args.export)
    data = json.load(open(src / "annotations" / "default.json", encoding="utf-8-sig"))
    names = [c["name"] for c in data["categories"]["label"]["labels"]]
    out = Path(args.out)
    (out / "images" / "default").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(exist_ok=True)

    items, cnt, skipped = [], {k: 0 for k in LABELS}, 0
    for it in data["items"]:
        anns = [a for a in it.get("annotations", []) if a.get("type") == "bbox"]
        persons, lh, lb = pair_boxes(anns, names)
        if not persons or lh or lb:
            skipped += 1
            continue
        name = it["image"]["path"]
        im = cv2.imdecode(np.fromfile(str(src / "images" / "default" / name), np.uint8), cv2.IMREAD_COLOR)
        H, W = im.shape[:2]
        s = min(1.0, args.max / max(H, W))
        if s < 1:
            im = cv2.resize(im, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(out / "images" / "default" / name))

        new, k = [], 0
        def add(label, box):
            nonlocal k
            new.append({"id": k, "type": "bbox", "attributes": {}, "group": 0, "z_order": 0,
                        "label_id": LABELS.index(label), "bbox": [v * s for v in box]})
            cnt[label] += 1
            k += 1
        for p in persons:
            add("person", p["bbox"])
        for a in anns:
            if names[a["label_id"]] in ("helmet", "vest"):  # no_helmet, no_vest 는 버림
                add(names[a["label_id"]], a["bbox"])
        items.append({"id": it["id"], "annotations": new,
                      "image": {"path": name, "size": [im.shape[0], im.shape[1]]}})

    json.dump({"dm_format_version": "1.0", "media_type": 2,
               "infos": {"GetiProjectTask": "detection", "GetiTaskTypeLabels": [["detection", LABELS]]},
               "categories": {"label": {"labels": [{"name": n, "parent": "", "attributes": []} for n in LABELS],
                                        "attributes": []}},
               "items": items},
              open(out / "annotations" / "default.json", "w", encoding="utf-8"))
    shutil.make_archive(str(out), "zip", out)
    print(f"사진 {len(items)}장 (짝 안 맞는 사진 {skipped}장 제외), 박스 {cnt} -> {out}.zip")


if __name__ == "__main__":
    main()
