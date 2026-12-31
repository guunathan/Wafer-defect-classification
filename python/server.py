"""เว็บ local: สุ่มรูปจาก validate set ให้โมเดลที่ดีที่สุดทำนาย และแสดงผลการเทรนแบบเรียลไทม์

รันจากโฟลเดอร์ random-image-web:
    .venv\\Scripts\\python python\\server.py
ถ้ารูปอยู่ที่อื่น ใส่ path ต่อท้าย:
    .venv\\Scripts\\python python\\server.py "D:/my-data/images"

การสุ่มรูปและตารางผลใช้แค่ของที่มากับ Python ส่วนการทำนายต้องใช้ไลบรารีใน .venv
"""
import argparse
import csv
import importlib
import json
import random
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent

# ถ้าเปิดด้วย python ตัวอื่น ให้เปิดใหม่ด้วยตัวใน .venv เพราะไลบรารีของโมเดล (เช่น timm) อยู่ที่นั่น
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if __name__ == "__main__" and VENV_PYTHON.exists() and Path(sys.prefix).resolve() != ROOT / ".venv":
    try:
        sys.exit(subprocess.run([str(VENV_PYTHON), *sys.argv]).returncode)
    except KeyboardInterrupt:
        sys.exit()

sys.path.insert(0, str(ROOT))
from model import CLASS_NAMES, MODELS, RUNS, SPLITS  # noqa: E402

STALE_SECONDS = 300  # ไม่มีความคืบหน้านานกว่านี้ ถือว่าการเทรนหยุดไปแล้ว

parser = argparse.ArgumentParser()
parser.add_argument("images", nargs="?", default="data/images")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()

# 1) เก็บรายชื่อไฟล์ .jpg ทั้งหมดไว้ครั้งเดียวตอนเริ่มโปรแกรม
images = {p.name: p for p in Path(args.images).glob("*") if p.suffix == ".jpg"}

# 2) อ่าน label และเลือกเฉพาะรูปใน validate set (ถ้ายังไม่แบ่งข้อมูล ใช้ทุกรูป)
labels, val_images = {}, []
if SPLITS.exists():
    with open(SPLITS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[row["file_name"]] = int(row["label"])
            if row["split"] == "val" and row["file_name"] in images:
                val_images.append(row["file_name"])
val_images = val_images or list(images)


# ---------- ผลการเทรน ----------

def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_epochs(path):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass  # บรรทัดสุดท้ายอาจกำลังถูกเขียนอยู่
    return rows


def model_info(key):
    status = read_json(RUNS / key / "status.json") or {"state": "waiting"}
    if status["state"] == "training" and time.time() - status["updated"] > STALE_SECONDS:
        status["state"] = "stopped"
    return {"key": key, "name": MODELS[key], "status": status,
            "epochs": read_epochs(RUNS / key / "metrics.jsonl"),
            "result": read_json(RUNS / key / "result.json")}


def best_model(infos):
    """โมเดลที่เทรนเสร็จแล้วและ macro-F1 บน validate สูงสุด (เท่ากันดู accuracy)"""
    done = [m for m in infos if m["result"] and "macro_f1" in m["result"]]
    return max(done, key=lambda m: (m["result"]["macro_f1"], m["result"]["accuracy"]), default=None)


def get_status():
    infos = [model_info(key) for key in MODELS]
    best = best_model(infos)
    return {"models": infos, "active": best and best["key"], "classes": CLASS_NAMES,
            "test": read_json(RUNS / "test_result.json")}


# ---------- ทำนาย ----------

predict_lock = threading.Lock()
loaded = {"id": None, "predict": None}


def predict(file_name):
    from PIL import Image

    best = best_model([model_info(key) for key in MODELS])
    if best is None:
        return {"error": "no_model"}
    run_dir = RUNS / best["key"]
    with predict_lock:
        model_id = (best["key"], (run_dir / "result.json").stat().st_mtime)
        if loaded["id"] != model_id:  # โหลดใหม่เฉพาะเมื่อโมเดลที่ดีที่สุดเปลี่ยน
            fn = importlib.import_module(f"model.{best['key']}").load(run_dir)
            loaded.update(id=model_id, predict=fn)
        with Image.open(images[file_name]) as img:
            gray = img.convert("L")
        start = time.perf_counter()
        probs = loaded["predict"](gray)
        ms = (time.perf_counter() - start) * 1000
    top = int(probs.argmax())
    return {"model": best["name"], "label": top + 1, "confidence": float(probs[top]), "ms": ms,
            "true_label": labels.get(file_name)}


# ---------- web server ----------

class Handler(BaseHTTPRequestHandler):
    # 3) ทำงานทุกครั้งที่ browser ขออะไรมา
    def do_GET(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path == "/":
            self.send_file(ROOT / "index.html", "text/html; charset=utf-8")
        elif path == "/random":
            self.send_file(images[random.choice(val_images)], "image/jpeg")
        elif path.startswith("/image/") and path[7:] in images:  # ส่งเฉพาะไฟล์ที่อยู่ในรายชื่อ
            self.send_file(images[path[7:]], "image/jpeg")
        elif path == "/api/random":
            self.send_json({"file": random.choice(val_images)})
        elif path == "/api/status":
            self.send_json(get_status())
        elif path == "/api/predict":
            name = parse_qs(url.query).get("file", [""])[0]
            if name not in images:
                self.send_error(404)
                return
            try:
                self.send_json(predict(name))
            except Exception as e:  # แจ้งหน้าเว็บแทนที่จะค้าง และแสดงสาเหตุใน terminal
                print(f"Prediction failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                self.send_json({"error": "predict_failed"}, 500)
        else:
            self.send_error(404)

    def send_json(self, data, code=200):
        self.send_body(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", code)

    def send_file(self, file, content_type):
        try:
            body = file.read_bytes()
        except OSError:
            self.send_error(500)
            return
        self.send_body(body, content_type)

    def send_body(self, body, content_type, code=200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass  # หน้าเว็บถามผลทุก 2 วินาที ถ้าพิมพ์ทุกครั้ง terminal จะรก


if __name__ == "__main__":
    if not images:
        sys.exit("No .jpg files found. Put the data folder here, or pass the images folder path.")
    # 4) เปิด server ที่ 127.0.0.1 คือเข้าได้จากเครื่องนี้เท่านั้น
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit(f"Cannot use port {args.port}. Is another copy already running?")
    print(f"Found {len(images)} images, {len(val_images)} in the validation set")
    print(f"Open http://127.0.0.1:{args.port}  (press Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
