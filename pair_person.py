"""머리 박스(helmet/no_helmet)와 몸 박스(vest/no_vest)를 짝지어 '사람 박스'로 바꾸는 코드.

Geti에서 Datumaro 형식으로 내보낸 데이터셋의 JSON을 읽어서,
사람마다 박스 1개 + 착용 상태(helmet/no_helmet, vest/no_vest)를 만든다.

짝짓는 규칙:
- 몸 박스의 위쪽 근처에 머리 박스가 있고, 가로로 겹치면 같은 사람으로 본다.
- 짝이 없는 박스(머리만, 몸만)는 따로 세어서 알려 준다.

예시:
  python pair_person.py --json <export>/annotations/default.json --out persons.json
"""
import argparse
import json
from collections import Counter

HEAD = {"helmet", "no_helmet"}
BODY = {"vest", "no_vest"}


def x_overlap(a, b):
    """두 박스가 가로로 얼마나 겹치는지 (작은 박스 너비 대비 비율)."""
    ax, _, aw, _ = a
    bx, _, bw, _ = b
    inter = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    return inter / max(1e-6, min(aw, bw))


def pair_score(head, body):
    """머리-몸 짝 점수. 클수록 같은 사람일 가능성이 큼. 짝이 아니면 None."""
    hx, hy, hw, hh = head
    bx, by, bw, bh = body
    if x_overlap(head, body) < 0.3:
        return None  # 가로로 거의 안 겹침
    head_bottom = hy + hh
    gap = by - head_bottom  # 머리 아래 끝과 몸 위 끝 사이 간격 (음수면 겹침)
    if gap > 1.5 * hh or gap < -0.8 * bh:
        return None  # 너무 멀거나, 머리가 몸 한가운데 있음
    if hy > by + 0.3 * bh:
        return None  # 머리가 몸보다 한참 아래
    return x_overlap(head, body) - abs(gap) / max(1.0, hh)


def pair_boxes(anns, names):
    heads = [a for a in anns if names[a["label_id"]] in HEAD]
    bodies = [a for a in anns if names[a["label_id"]] in BODY]
    # 점수 높은 짝부터 하나씩 확정 (한 박스는 한 사람에게만)
    cands = []
    for i, h in enumerate(heads):
        for j, b in enumerate(bodies):
            s = pair_score(h["bbox"], b["bbox"])
            if s is not None:
                cands.append((s, i, j))
    cands.sort(reverse=True)
    used_h, used_b, persons = set(), set(), []
    for _, i, j in cands:
        if i in used_h or j in used_b:
            continue
        used_h.add(i); used_b.add(j)
        h, b = heads[i]["bbox"], bodies[j]["bbox"]
        x1, y1 = min(h[0], b[0]), min(h[1], b[1])
        x2, y2 = max(h[0] + h[2], b[0] + b[2]), max(h[1] + h[3], b[1] + b[3])
        persons.append({
            "bbox": [x1, y1, x2 - x1, y2 - y1],  # 머리+몸을 감싸는 박스
            "head": names[heads[i]["label_id"]],
            "body": names[bodies[j]["label_id"]],
            "head_bbox": h,  # 머리 박스 (안전모 따로 판단할 때 사용)
        })
    lone_heads = [names[heads[i]["label_id"]] for i in range(len(heads)) if i not in used_h]
    lone_bodies = [names[bodies[j]["label_id"]] for j in range(len(bodies)) if j not in used_b]
    return persons, lone_heads, lone_bodies


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True, help="Datumaro 주석 JSON 파일")
    p.add_argument("--out", required=True, help="결과(사람 목록) JSON 저장 경로")
    args = p.parse_args()

    data = json.load(open(args.json, encoding="utf-8-sig"))  # BOM(파일 앞 표시)이 있어도 읽기
    names = [c["name"] for c in data["categories"]["label"]["labels"]]

    result, stats = [], Counter()
    for item in data["items"]:
        anns = [a for a in item.get("annotations", []) if a.get("type") == "bbox"]
        persons, lh, lb = pair_boxes(anns, names)
        stats["사진"] += 1
        stats["사람"] += len(persons)
        stats["짝 없는 머리"] += len(lh)
        stats["짝 없는 몸"] += len(lb)
        for q in persons:
            stats[f'{q["head"]}+{q["body"]}'] += 1
        result.append({"id": item["id"], "image": item.get("image", {}), "persons": persons,
                       "lone_heads": lh, "lone_bodies": lb})

    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
