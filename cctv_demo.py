"""
CCTV 관제 화면 데모: 화면 4개(영상 또는 사진 묶음)를 동시에 보여 주고,
안전모·조끼를 안 한 사람이 보이면 그 화면에 빨간 테두리와 경고를 띄워요.

- 2단계 모델(사람 감지 + 착용 분류)을 씀 (two_stage_infer.py)
- 추가 설치 없음. 내 컴퓨터에서만 열림(127.0.0.1).

실행:
    python cctv_demo.py --det <사람감지 model.xml> --cls <분류 model.xml>
        --cam "CAM 1=영상.mp4" --cam "CAM 2=사진폴더" ...
그다음 브라우저에서 http://127.0.0.1:8001 (끄기: Ctrl + C)
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geti_infer import load_model
from two_stage_infer import load_classifier, run_frame

FONT = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 26)  # 한글 글자 (Windows 맑은 고딕)


class Camera(threading.Thread):
    """화면 1개: 영상(또는 사진 묶음)을 읽고 -> 감지 -> 표시한 최신 사진을 보관"""

    def __init__(self, name, source, det, cls):
        super().__init__(daemon=True)
        self.name, self.det, self.cls = name, det, cls
        p = Path(source)
        self.images = sorted(p.glob("*.jpg")) if p.is_dir() else None  # 폴더면 사진 묶음
        self.cap = None if self.images else cv2.VideoCapture(str(p))
        self.jpg, self.status = None, {"name": name, "warn": False, "people": 0, "no_helmet": 0, "no_vest": 0}
        self.k, self.t0 = 0, None  # k: 지금까지 읽은 장면 수, t0: 재생 시작 시각
        if self.cap is not None:
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
            self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**9

    def next_frame(self):
        if self.images:  # 사진 묶음: 1.5초마다 다음 사진
            f = self.images[int(time.time() / 1.5) % len(self.images)]
            return cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        # 실제 시간에 맞춰 '지금 보여야 할 장면'까지 건너뛰기 (처리가 느려도 영상이 느려지지 않게)
        if self.t0 is None:
            self.t0 = time.time()
        target = int((time.time() - self.t0) * self.fps)
        if target >= self.total:  # 영상이 끝나면 처음부터
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.t0, self.k, target = time.time(), 0, 0
        while self.k < target:  # 지나간 장면은 그림을 풀지 않고 넘기기만 (빠름)
            self.cap.grab()
            self.k += 1
        ok, frame = self.cap.read()
        self.k += 1
        return frame if ok else None

    def run(self):
        while True:
            frame = self.next_frame()
            if frame is None:
                time.sleep(0.5)
                continue
            s = 800 / frame.shape[1]
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            people = run_frame(frame, self.det, self.cls)  # 화면마다 모델을 따로 가지므로 4개가 동시에 돌아요
            nh = sum(n.startswith("no_helmet") for n, *_ in people)
            nv = sum(n.endswith("no_vest") for n, *_ in people)
            warn = nh + nv > 0
            self.status = {"name": self.name, "warn": warn, "people": len(people), "no_helmet": nh, "no_vest": nv}
            self.jpg = self.overlay(frame, warn, len(people), nh, nv)

    def overlay(self, frame, warn, n, nh, nv):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        W, H = img.size
        d.rectangle([0, 0, W, 40], fill=(0, 0, 0))
        d.text((10, 4), f"{self.name}   {time.strftime('%H:%M:%S')}", font=FONT, fill=(255, 255, 255))
        if warn:
            parts = ([f"안전모 미착용 {nh}명"] if nh else []) + ([f"조끼 미착용 {nv}명"] if nv else [])
            d.rectangle([0, H - 44, W, H], fill=(200, 30, 30))
            d.text((10, H - 41), "[경고] " + " · ".join(parts), font=FONT, fill=(255, 255, 255))
            d.rectangle([0, 0, W - 1, H - 1], outline=(230, 30, 30), width=8)
        else:
            d.rectangle([0, H - 44, W, H], fill=(30, 110, 50))
            d.text((10, H - 41), f"정상 · 사람 {n}명", font=FONT, fill=(255, 255, 255))
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpg.tobytes()


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>안전장비 관제 화면</title>
<style>
 body{margin:0;background:#111;color:#eee;font-family:'Malgun Gothic',sans-serif}
 header{display:flex;justify-content:space-between;align-items:center;padding:10px 16px;background:#000}
 header h1{font-size:18px;margin:0} #clock{font-family:monospace;font-size:16px}
 #alert{padding:8px 16px;font-weight:bold} .ok{background:#1e5e32} .bad{background:#b3261e}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:6px}
 .grid img{width:100%;display:block;background:#222;aspect-ratio:16/9;object-fit:contain}
 p.note{color:#888;font-size:12px;padding:0 16px 12px}
 @media(max-width:700px){.grid{grid-template-columns:1fr}}
</style></head><body>
<header><h1>공사장 안전장비 관제 (데모)</h1><span id="clock"></span></header>
<div id="alert" class="ok">확인 중...</div>
<div class="grid" id="grid"></div>
<p class="note">사람 감지(YOLOX-S) → 사람마다 안전모·조끼 분류(EfficientNet-B0), Intel Geti 학습, CPU(OpenVINO INT8).
영상 시험지 기준 둘 다 맞힘 90% · 가려진 사람, 어두운 곳, 아주 작은 사람은 틀릴 수 있음 · 영상: Pexels·Mixkit 무료 영상</p>
<script>
const N=__N__, grid=document.getElementById('grid'), alertBox=document.getElementById('alert');
for(let i=0;i<N;i++){const im=document.createElement('img'); im.alt='카메라 '+(i+1); grid.appendChild(im);}
function refresh(){ document.querySelectorAll('#grid img').forEach((im,i)=>{
  const n=new Image(); n.onload=()=>{im.src=n.src}; n.src='/frame/'+i+'?t='+Date.now();}); }
async function status(){ try{ const s=await (await fetch('/status')).json();
  const bad=s.filter(c=>c.warn);
  alertBox.className=bad.length?'bad':'ok';
  alertBox.textContent=bad.length? '⚠ 경고 '+bad.length+'곳: '+bad.map(c=>c.name+' (안전모 X '+c.no_helmet+'명, 조끼 X '+c.no_vest+'명)').join(' / ')
                                 : '모든 화면 정상';
 }catch(e){} }
setInterval(refresh,150); setInterval(status,1000);
setInterval(()=>document.getElementById('clock').textContent=new Date().toLocaleTimeString('ko-KR'),1000);
</script></body></html>"""


def make_handler(cams):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self._send(200, PAGE.replace("__N__", str(len(cams))).encode("utf-8"), "text/html; charset=utf-8")
            if path == "/status":
                return self._send(200, json.dumps([c.status for c in cams], ensure_ascii=False).encode("utf-8"),
                                  "application/json; charset=utf-8")
            if path.startswith("/frame/"):
                try:
                    cam = cams[int(path.rsplit("/", 1)[1])]
                except (ValueError, IndexError):
                    return self._send(404, b"not found", "text/plain")
                if cam.jpg:
                    return self._send(200, cam.jpg, "image/jpeg")
                return self._send(503, b"loading", "text/plain")
            self._send(404, b"not found", "text/plain")

        def log_message(self, *args):
            pass

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--cls", required=True)
    ap.add_argument("--cam", action="append", required=True, help='"이름=영상 경로 또는 사진 폴더" (최대 4개)')
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()
    cams = []
    for spec in args.cam[:4]:
        name, src = spec.split("=", 1)
        # 화면마다 모델을 따로 읽어서, 서로 기다리지 않고 동시에 처리 (버벅임 줄이기)
        cams.append(Camera(name, src, load_model(args.det), load_classifier(args.cls)))
    for c in cams:
        c.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(cams))
    print(f"브라우저에서 http://127.0.0.1:{args.port} 를 여세요. (끄기: Ctrl + C)")
    server.serve_forever()


if __name__ == "__main__":
    main()
