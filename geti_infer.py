"""
Geti에서 내려받은 모델(OpenVINO)을 CPU에서 돌려 보는 코드

- Geti 예제(demo.py)는 Python 3.12 이하에서만 돌아가요.
  그래서 geti-sdk 없이, OpenVINO로 모델을 직접 돌려요.
- 모델 정보(라벨 이름, 입력 크기, 기준 점수, 전처리 방법)는 model.xml 안에 적힌 걸 읽어서 써요.
  그래서 ATSS, YOLOX 모델 모두 같은 코드로 돌아가요.

실행 방법 (저장소 맨 위 폴더에서):
    사진:   python geti_infer.py --model <model.xml 경로> --source <사진 경로>
    웹캠:   python geti_infer.py --model <model.xml 경로>
    영상:   python geti_infer.py --model <model.xml 경로> --source <영상 경로> --save demo\\demo.mp4
    (창에서 q 나 ESC 를 누르면 끝나요)
"""

import argparse  # 실행할 때 옵션(--model 같은 것)을 받는 도구
import time  # 시간을 재는 도구
from pathlib import Path

import cv2  # OpenCV: 사진 읽기, 박스 그리기
import numpy as np  # 숫자 배열 계산
import openvino as ov  # Intel이 만든 CPU용 빠른 AI 실행 도구

# 라벨별 박스 색깔 (OpenCV는 BGR 순서: 파랑, 초록, 빨강)
COLORS = {
    "helmet": (0, 200, 0),  # 초록
    "no_helmet": (0, 0, 255),  # 빨강
    "vest": (255, 160, 60),  # 하늘색
    "no_vest": (0, 140, 255),  # 주황
}


def load_model(xml_path):
    """모델을 읽고, model.xml 안에 적힌 설정값도 같이 꺼내요."""
    core = ov.Core()
    model = core.read_model(xml_path)
    info = model.get_rt_info()["model_info"]  # rt_info = 모델 안에 같이 저장된 메모

    def get(key):  # rt_info 값을 글자로 꺼내기
        return info[key].astype(str)

    labels = get("labels").split()  # "no_vest vest ..." -> 리스트
    threshold = float(get("confidence_threshold"))  # 이 점수 이상만 박스로 인정
    _, _, h, w = model.inputs[0].get_shape()  # 모델이 원하는 입력 크기 (세로, 가로)

    # 사진을 모델에 넣기 전에 어떻게 바꿀지(전처리) 정한 값들. 모델마다 달라요.
    #  - ATSS: 그냥 늘이기 + RGB + 0~1 로 나누기
    #  - YOLOX: 비율 유지(레터박스) + BGR + 0~255 그대로
    prep = {
        "size": (w, h),
        "letterbox": "letterbox" in get("resize_type"),  # 비율을 지키며 줄이고 빈 곳은 색으로 채우기
        "pad": float(get("pad_value")),  # 빈 곳을 채울 색 (114 = 회색)
        "bgr": get("reverse_input_channels") == "True",  # True 면 BGR 순서 그대로 넣기
        "mean": np.array(get("mean_values").split(), np.float32),  # 빼는 값
        "scale": np.array(get("scale_values").split(), np.float32),  # 나누는 값
    }

    compiled = core.compile_model(model, "CPU")  # CPU에서 돌릴 준비
    return compiled, labels, threshold, prep


def resize_for_model(image, prep):
    """모델 입력 크기로 바꾸고, 나중에 박스를 되돌릴 때 쓸 (비율, 여백) 을 같이 돌려줘요."""
    w, h = prep["size"]
    ih, iw = image.shape[:2]
    if not prep["letterbox"]:
        # 그냥 늘이기: 가로 세로 비율이 따로따로
        return cv2.resize(image, (w, h)), (iw / w, ih / h, 0, 0)

    # 레터박스: 가로 세로 같은 비율로 줄이고, 남는 곳은 가운데 정렬로 채우기
    s = min(w / iw, h / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    dx, dy = (w - nw) // 2, (h - nh) // 2
    canvas = np.full((h, w, 3), prep["pad"], np.uint8)
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(image, (nw, nh))
    return canvas, (1 / s, 1 / s, dx, dy)


def predict(compiled, image_bgr, prep):
    """사진 1장을 모델에 넣고 박스 목록과 되돌리기 정보를 받아요."""
    img = image_bgr if prep["bgr"] else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized, back = resize_for_model(img, prep)
    x = (resized.astype(np.float32) - prep["mean"]) / prep["scale"]  # 숫자 범위 맞추기
    x = x.transpose(2, 0, 1)[None]  # (세로, 가로, 색) -> (1, 색, 세로, 가로)

    out = compiled(x)  # 추론(inference): 모델이 답을 내는 것
    boxes = out["boxes"][0]  # 박스마다 [x1, y1, x2, y2, 점수]
    label_ids = out["labels"][0]  # 박스마다 라벨 번호
    return boxes, label_ids, back


def draw(image, boxes, label_ids, labels, threshold, back):
    """기준 점수를 넘은 박스만 원래 사진 위에 그려요."""
    sx, sy, dx, dy = back  # 모델 좌표 -> 원래 사진 좌표로 되돌리는 비율과 여백
    count = 0
    for (x1, y1, x2, y2, score), lid in zip(boxes, label_ids):
        if score < threshold:
            continue
        name = labels[int(lid)]
        color = COLORS.get(name, (255, 255, 255))
        p1 = (int((x1 - dx) * sx), int((y1 - dy) * sy))
        p2 = (int((x2 - dx) * sx), int((y2 - dy) * sy))
        cv2.rectangle(image, p1, p2, color, 3)
        cv2.putText(image, f"{name} {score:.2f}", (p1[0], max(p1[1] - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        count += 1
    return count


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}  # 사진 파일 확장자
WINDOW = "Geti helmet & vest (q: quit)"  # 창 제목


def run_stream(compiled, labels, threshold, prep, source, save_path):
    """웹캠이나 영상을 한 장면(프레임)씩 읽어서 실시간으로 감지해요."""
    if source.isdigit():  # "0" 같은 숫자면 웹캠 번호
        # CAP_DSHOW: Windows 에서 웹캠을 더 빨리 여는 방식
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
    else:  # 아니면 영상 파일 경로
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"열 수 없어요: {source}")
        return

    writer = None  # 결과 영상 저장 도구 (--save 를 줬을 때만 만들어요)
    fps = 0.0
    while True:
        ok, frame = cap.read()  # 프레임 1장 읽기
        if not ok:  # 영상이 끝났거나 카메라가 끊김
            break

        start = time.perf_counter()
        boxes, label_ids, back = predict(compiled, frame, prep)
        ms = (time.perf_counter() - start) * 1000
        # 숫자가 너무 출렁이지 않게 이전 값과 섞어서 부드럽게 보여줘요 (이동 평균)
        fps = 0.9 * fps + 0.1 * (1000 / ms) if fps else 1000 / ms

        draw(frame, boxes, label_ids, labels, threshold, back)
        cv2.putText(frame, f"CPU {fps:.1f} FPS", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)

        if save_path:
            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # mp4 로 저장하는 방식
                writer = cv2.VideoWriter(save_path, fourcc, 15, (w, h))
            writer.write(frame)

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # q 나 ESC 를 누르면 종료
            break
        # 창의 X 버튼으로 창을 닫았으면 종료
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    if writer:
        writer.release()
        print(f"결과 영상: {save_path}")
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model.xml 경로")
    parser.add_argument("--source", default="0", help="사진·영상 경로, 또는 웹캠 번호(기본 0)")
    parser.add_argument("--out", default="images/result.jpg", help="결과 사진 저장 경로")
    parser.add_argument("--save", default="", help="웹캠·영상 결과를 mp4로 저장할 경로 (예: demo/demo.mp4)")
    args = parser.parse_args()

    compiled, labels, threshold, prep = load_model(args.model)

    # 사진이 아니면 (웹캠 번호나 영상 파일이면) 실시간 모드로
    if Path(args.source).suffix.lower() not in IMAGE_TYPES:
        run_stream(compiled, labels, threshold, prep, args.source, args.save)
        return

    image = cv2.imread(args.source)

    predict(compiled, image, prep)  # 첫 실행은 준비 시간이 섞여서 속도 측정에서 빼요(워밍업)
    start = time.perf_counter()
    runs = 20
    for _ in range(runs):
        boxes, label_ids, back = predict(compiled, image, prep)
    ms = (time.perf_counter() - start) / runs * 1000  # 1장당 평균 시간(밀리초)

    count = draw(image, boxes, label_ids, labels, threshold, back)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, image)

    print(f"찾은 박스: {count}개")
    print(f"CPU 속도: 1장당 {ms:.1f}ms (약 {1000 / ms:.1f} FPS)")
    print(f"결과 사진: {args.out}")


if __name__ == "__main__":
    main()
