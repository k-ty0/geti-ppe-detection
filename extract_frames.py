"""영상에서 학습용 사진을 일정 간격으로 뽑는 코드.

시험지(test_videos)에 쓴 장면은 학습에 넣으면 안 되므로,
--skip 으로 그 장면의 프레임 번호를 주면 앞뒤(--margin)까지 건너뛴다.

예시:
  python extract_frames.py --video 1443.mp4 --out frames_1443 --every 1.0 --skip 120 480 900
"""
import argparse
from pathlib import Path

import cv2  # 영상 읽기 · 사진 저장에 쓰는 라이브러리
import numpy as np  # 숫자 계산 (사진 비교에 사용)


def thumb(img):
    """사진을 작은 흑백 사진(64x36)으로 줄인다. 비교를 빠르게 하려고."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def load_avoid(folder):
    """시험지 사진 폴더를 읽어서 작은 사진 목록으로 만든다."""
    thumbs = []
    for f in sorted(Path(folder).iterdir()):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        # 한글 경로도 읽히도록 imdecode 사용
        img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            thumbs.append(thumb(img))
    return thumbs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="영상 파일 경로")
    p.add_argument("--out", required=True, help="사진을 저장할 폴더")
    p.add_argument("--every", type=float, default=1.0, help="몇 초마다 한 장 뽑을지")
    p.add_argument("--start", type=float, default=0.0, help="이 시간(초)부터 뽑기")
    p.add_argument("--end", type=float, default=None, help="이 시간(초)까지만 뽑기")
    p.add_argument("--skip", type=int, nargs="*", default=[], help="시험지에 쓴 프레임 번호들")
    p.add_argument("--margin", type=float, default=2.0, help="시험지 장면 앞뒤로 몇 초를 피할지")
    p.add_argument("--width", type=int, default=1280, help="저장할 사진 가로 크기 (용량 줄이기)")
    p.add_argument("--avoid-dir", default=None, help="시험지 사진 폴더: 이 사진들과 비슷한 장면은 건너뜀")
    p.add_argument("--diff", type=float, default=15.0, help="이 값보다 차이가 작으면 '비슷하다'고 봄 (0~255)")
    args = p.parse_args()

    avoid = load_avoid(args.avoid_dir) if args.avoid_dir else []
    if args.avoid_dir:
        print(f"시험지 사진 {len(avoid)}장을 읽었어요")

    cap = cv2.VideoCapture(args.video)  # 영상 열기
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없어요: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)  # 1초에 몇 장(프레임)인지
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 전체 프레임 수
    step = max(1, round(fps * args.every))  # 몇 프레임마다 뽑을지
    margin = round(fps * args.margin)  # 시험지 장면 앞뒤로 피할 프레임 수
    first = round(fps * args.start)
    last = total if args.end is None else min(total, round(fps * args.end))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.video).stem  # 파일 이름 앞부분 (예: 1443)

    saved = skipped = 0
    for idx in range(first, last, step):
        # 시험지 장면 근처면 건너뛰기
        if any(abs(idx - s) <= margin for s in args.skip):
            skipped += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)  # 해당 프레임으로 이동
        ok, frame = cap.read()
        if not ok:
            continue
        # 시험지 사진과 비슷한 장면이면 건너뛰기 (평균 밝기 차이가 작으면 비슷한 것)
        if avoid:
            t = thumb(frame)
            closest = min(float(np.mean(np.abs(t - a))) for a in avoid)
            if closest < args.diff:
                skipped += 1
                continue
        # 가로를 --width 로 줄이기 (세로는 비율 유지)
        h, w = frame.shape[:2]
        if w > args.width:
            frame = cv2.resize(frame, (args.width, round(h * args.width / w)))
        path = out / f"train_{name}_{idx:05d}.jpg"  # 시험지(geti_test_...)와 이름이 겹치지 않게
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        saved += 1

    cap.release()
    print(f"fps {fps:.2f}, 전체 {total}프레임 → 저장 {saved}장, 시험지 근처라 건너뜀 {skipped}장")


if __name__ == "__main__":
    main()
