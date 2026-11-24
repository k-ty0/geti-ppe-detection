"""pair_person.py 결과로 Geti에 가져갈 데이터셋 3가지를 만든다.

1) chain : 작업 연결(Detection -> Classification)용 Datumaro
           사람 박스(person) + 같은 자리에 착용 상태 라벨(4가지 중 1개)
2) det   : 사람 감지만 하는 Datumaro (라벨: person)            <- 1)이 안 될 때 대비
3) cls   : 사람 부분만 잘라 낸 사진을 라벨별 폴더에 넣은 분류용  <- 1)이 안 될 때 대비

짝이 안 맞는 박스(머리만/몸만)가 있는 사진은 뺀다.
(사람이 있는데 박스가 없으면 모델이 '사람 아님'으로 배우기 때문)

예시:
  python make_chain.py --export ../export --persons ../persons.json --out ../chain_out
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

COMBOS = ["helmet_vest", "helmet_no_vest", "no_helmet_vest", "no_helmet_no_vest"]


def combo(p):
    return f'{p["head"]}_{p["body"]}'  # 예: helmet_no_vest


def write_datumaro(path, labels, items, task_info):
    (path / "annotations").mkdir(parents=True, exist_ok=True)
    data = {
        "dm_format_version": "1.0",
        "media_type": 2,
        "infos": task_info,
        "categories": {"label": {"labels": [{"name": n, "parent": "", "attributes": []} for n in labels],
                                 "attributes": []}},
        "items": items,
    }
    json.dump(data, open(path / "annotations" / "default.json", "w", encoding="utf-8"), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="Geti에서 내보내 압축을 푼 폴더")
    ap.add_argument("--persons", required=True, help="pair_person.py 결과 JSON")
    ap.add_argument("--out", required=True, help="결과를 만들 폴더")
    ap.add_argument("--pad", type=float, default=0.05, help="분류용으로 자를 때 사람 박스 주변 여백 비율")
    args = ap.parse_args()

    src_img = Path(args.export) / "images" / "default"
    out = Path(args.out)
    records = json.load(open(args.persons, encoding="utf-8"))
    clean = [r for r in records if r["persons"] and not r["lone_heads"] and not r["lone_bodies"]]

    chain_labels = ["person"] + COMBOS
    chain_items, det_items = [], []
    for d in ("chain", "det"):
        (out / d / "images" / "default").mkdir(parents=True, exist_ok=True)
    for c in COMBOS:
        (out / "cls" / c).mkdir(parents=True, exist_ok=True)

    crops = 0
    for r in clean:
        name = r["image"]["path"]
        for d in ("chain", "det"):
            shutil.copy(src_img / name, out / d / "images" / "default" / name)

        ch, de = [], []
        for k, p in enumerate(r["persons"]):
            box = [float(v) for v in p["bbox"]]
            # 작업 연결: 같은 group 번호로 사람 박스와 착용 라벨을 묶음
            ch.append({"id": k, "type": "bbox", "attributes": {}, "group": k + 1, "label_id": 0,
                       "z_order": 0, "bbox": box})
            ch.append({"id": k, "type": "bbox", "attributes": {}, "group": k + 1,
                       "label_id": chain_labels.index(combo(p)), "z_order": 0, "bbox": box})
            de.append({"id": k, "type": "bbox", "attributes": {}, "group": 0, "label_id": 0,
                       "z_order": 0, "bbox": box})
        chain_items.append({"id": r["id"], "annotations": ch, "image": r["image"]})
        det_items.append({"id": r["id"], "annotations": de, "image": r["image"]})

        # 분류용: 사람 부분 잘라 내기
        im = cv2.imdecode(np.fromfile(str(src_img / name), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        H, W = im.shape[:2]
        for k, p in enumerate(r["persons"]):
            x, y, w, h = p["bbox"]
            px, py = w * args.pad, h * args.pad
            x1, y1 = max(0, int(x - px)), max(0, int(y - py))
            x2, y2 = min(W, int(x + w + px)), min(H, int(y + h + py))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue  # 너무 작은 사람은 건너뜀
            cv2.imwrite(str(out / "cls" / combo(p) / f"{Path(name).stem}_{k}.jpg"), im[y1:y2, x1:x2])
            crops += 1

    write_datumaro(out / "chain", chain_labels, chain_items,
                   {"GetiProjectTask": "detection_classification",
                    "GetiTaskTypeLabels": [["detection", ["person"]], ["classification", COMBOS]]})
    write_datumaro(out / "det", ["person"], det_items,
                   {"GetiProjectTask": "detection", "GetiTaskTypeLabels": [["detection", ["person"]]]})

    print(f"사진 {len(clean)}장 (전체 {len(records)}장 중 짝 안 맞는 사진 {len(records) - len(clean)}장 제외)")
    print(f"사람 {sum(len(r['persons']) for r in clean)}명, 분류용 잘라 낸 사진 {crops}장")
    for c in COMBOS:
        print(f"  {c}: {len(list((out / 'cls' / c).glob('*.jpg')))}")


if __name__ == "__main__":
    main()
