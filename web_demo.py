"""
웹 데모: 사진을 올리거나 웹캠을 켜면, 사람마다 박스를 그리고 안전모·조끼 착용 여부를 표시해요.

- 모델 2개(사람 감지 + 착용 분류)를 Geti에서 따로 학습했고, 이 코드가 둘을 이어서 돌려요. (two_stage_infer.py)
- 추가 설치 없이 파이썬 기본 기능(http.server)만 써요.
- 내 컴퓨터 안에서만 열려요(127.0.0.1). 다른 컴퓨터에서는 접속할 수 없어요.

실행:
    python web_demo.py --det <사람감지 model.xml> --cls <분류 model.xml>
그다음 브라우저에서 http://127.0.0.1:8000 열기 (끄려면 터미널에서 Ctrl + C)
"""
import argparse
import base64
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from geti_infer import load_model
from two_stage_infer import load_classifier, run_frame

MAX_UPLOAD = 15 * 1024 * 1024  # 너무 큰 파일은 거절 (15MB)
KOREAN = {"helmet": "안전모 O", "no_helmet": "안전모 X", "vest": "조끼 O", "no_vest": "조끼 X"}

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>안전장비 착용 감지 데모</title>
<style>
 body{font-family:'Malgun Gothic',sans-serif;margin:0;background:#f4f4f2;color:#222}
 header{background:#2b2b2b;color:#fff;padding:14px 20px} header h1{margin:0;font-size:20px}
 header p{margin:4px 0 0;font-size:13px;color:#ccc}
 main{max-width:1100px;margin:0 auto;padding:16px;display:grid;grid-template-columns:1fr 300px;gap:16px}
 .panel{background:#fff;border-radius:8px;padding:14px;box-shadow:0 1px 3px #0002}
 img{max-width:100%;display:block;border-radius:4px}
 button,label.btn{display:inline-block;background:#1e6fd9;color:#fff;border:0;border-radius:6px;padding:9px 14px;
   font-size:14px;cursor:pointer;margin:0 6px 8px 0} button.stop{background:#888}
 table{width:100%;border-collapse:collapse;font-size:14px} td,th{padding:6px;border-bottom:1px solid #eee;text-align:left}
 .ok{color:#2e7d32;font-weight:bold} .bad{color:#d32f2f;font-weight:bold} .muted{color:#777;font-size:12px}
 @media(max-width:800px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>공사장 안전장비 착용 감지</h1>
<p>사람 감지(YOLOX-S) → 사람마다 안전모·조끼 착용 분류(EfficientNet-B0) · Intel Geti로 학습 · CPU(OpenVINO INT8)</p></header>
<main>
 <div class="panel">
  <label class="btn">사진 올리기<input id="file" type="file" accept="image/*" hidden></label>
  <button id="cam">웹캠 켜기</button><button id="stop" class="stop" hidden>웹캠 끄기</button>
  <div id="view"><p class="muted">사진을 올리거나 웹캠을 켜세요.</p></div>
  <video id="video" autoplay playsinline hidden></video><canvas id="canvas" hidden></canvas>
 </div>
 <div class="panel">
  <h3 style="margin-top:0">결과</h3>
  <div id="summary" class="muted">-</div>
  <table><thead><tr><th>#</th><th>안전모</th><th>조끼</th></tr></thead><tbody id="rows"></tbody></table>
  <p class="muted">초록 박스: 둘 다 착용 · 주황: 하나 없음 · 빨강: 둘 다 없음<br>
  영상 시험지(32장, 사람 42명) 기준 둘 다 맞힘 90%. 가려진 사람, 어두운 실내, 아주 작은 사람에서는 틀릴 수 있어요.</p>
 </div>
</main>
<script>
const view=document.getElementById('view'), rows=document.getElementById('rows'), sum=document.getElementById('summary');
const video=document.getElementById('video'), canvas=document.getElementById('canvas');
let stream=null, busy=false, timer=null;
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
async function send(blob){
  const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:blob});
  const d=await r.json();
  if(d.error){sum.textContent=d.error;return;}
  view.innerHTML='<img src="data:image/jpeg;base64,'+d.image+'" alt="감지 결과">';
  const bad=d.people.filter(p=>p.helmet!=='helmet'||p.vest!=='vest').length;
  sum.innerHTML='사람 '+d.people.length+'명 · 미착용 '+bad+'명 · '+d.ms+'ms';
  rows.innerHTML=d.people.map((p,i)=>'<tr><td>'+(i+1)+'</td><td class="'+(p.helmet==='helmet'?'ok':'bad')+'">'+esc(p.helmet_ko)+
    '</td><td class="'+(p.vest==='vest'?'ok':'bad')+'">'+esc(p.vest_ko)+'</td></tr>').join('');
}
document.getElementById('file').onchange=e=>{const f=e.target.files[0]; if(f){stopCam(); send(f);}};
document.getElementById('cam').onclick=async()=>{
  try{stream=await navigator.mediaDevices.getUserMedia({video:{width:1280,height:720}});}catch(e){sum.textContent='웹캠을 열 수 없어요: '+e.message;return;}
  video.srcObject=stream; document.getElementById('stop').hidden=false;
  timer=setInterval(()=>{ if(busy||!video.videoWidth) return; busy=true;
    canvas.width=video.videoWidth; canvas.height=video.videoHeight; canvas.getContext('2d').drawImage(video,0,0);
    canvas.toBlob(b=>send(b).finally(()=>busy=false),'image/jpeg',0.85);},300);
};
function stopCam(){ if(timer) clearInterval(timer); timer=null; if(stream) stream.getTracks().forEach(t=>t.stop()); stream=null; document.getElementById('stop').hidden=true;}
document.getElementById('stop').onclick=stopCam;
</script></body></html>"""


def make_handler(det, cls):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/predict":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_UPLOAD:
                return self._send(400, json.dumps({"error": "사진이 없거나 너무 커요 (15MB 이하)"}).encode(), "application/json")
            data = np.frombuffer(self.rfile.read(n), np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)  # 사진이 아니면 None
            if image is None:
                return self._send(400, json.dumps({"error": "사진 파일만 올릴 수 있어요"}).encode(), "application/json")
            s = min(1.0, 1600 / max(image.shape[:2]))  # 너무 큰 사진은 줄여서 처리
            if s < 1:
                image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            start = time.perf_counter()
            people = run_frame(image, det, cls)  # 박스와 글자가 image 위에 그려짐
            ms = (time.perf_counter() - start) * 1000
            ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            out = []
            for name, prob, box in people:
                head = "no_helmet" if name.startswith("no_helmet") else "helmet"
                vest = "no_vest" if name.endswith("no_vest") else "vest"
                out.append({"helmet": head, "vest": vest, "helmet_ko": KOREAN[head], "vest_ko": KOREAN[vest],
                            "prob": round(prob, 2), "box": box})
            body = json.dumps({"image": base64.b64encode(jpg).decode(), "people": out, "ms": round(ms)}).encode()
            self._send(200, body, "application/json")

        def log_message(self, *args):  # 요청마다 찍히는 기록은 끔
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True, help="사람 감지 model.xml")
    ap.add_argument("--cls", required=True, help="착용 분류 model.xml")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    det, cls = load_model(args.det), load_classifier(args.cls)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(det, cls))  # 내 컴퓨터에서만 접속 가능
    print(f"브라우저에서 http://127.0.0.1:{args.port} 를 여세요. (끄기: Ctrl + C)")
    server.serve_forever()


if __name__ == "__main__":
    main()
