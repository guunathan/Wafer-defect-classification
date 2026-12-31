"""เว็บ local: FastAPI ส่งข้อมูลโมเดลให้หน้าเว็บ React (frontend/dist)

รันจากโฟลเดอร์ random-image-web:
    .venv\\Scripts\\python python\\server.py
ถ้ารูปอยู่ที่อื่น ใส่ path ต่อท้าย:
    .venv\\Scripts\\python python\\server.py "D:/my-data/images"

ดูรายการ API ทั้งหมดและลองเรียกได้ที่ http://127.0.0.1:8000/docs
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ถ้าเปิดด้วย python ตัวอื่น ให้เปิดใหม่ด้วยตัวใน .venv เพราะไลบรารีของโมเดล (เช่น timm) อยู่ที่นั่น
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if __name__ == "__main__" and VENV_PYTHON.exists() and Path(sys.prefix).resolve() != ROOT / ".venv":
    try:
        sys.exit(subprocess.run([str(VENV_PYTHON), *sys.argv]).returncode)
    except KeyboardInterrupt:
        sys.exit()

import csv  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Response  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

sys.path.insert(0, str(ROOT))
from model import CLASS_NAMES, IMAGES, MODELS, RUNS, SPLITS  # noqa: E402

STALE_SECONDS = 300  # ไม่มีความคืบหน้านานกว่านี้ ถือว่าการเทรนหยุดไปแล้ว
DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="SEM defect API")
images, labels, val_images = {}, {}, []


def load_images(folder):
    """เก็บรายชื่อรูปครั้งเดียวตอนเริ่ม และเลือกเฉพาะ validate set ไว้สุ่ม (ถ้ายังไม่แบ่งข้อมูล ใช้ทุกรูป)"""
    images.update({p.name: p for p in Path(folder).glob("*.jpg")})
    if SPLITS.exists():
        with open(SPLITS, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                labels[row["file_name"]] = int(row["label"])
                if row["split"] == "val" and row["file_name"] in images:
                    val_images.append(row["file_name"])
    if not val_images:
        val_images.extend(images)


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


# ---------- โมเดล ----------

model_lock = threading.Lock()  # ใช้โมเดลทีละงาน เพราะ Score-CAM ดักค่าภายในโมเดลระหว่างคำนวณ
loaded = {"id": None, "predict": None}


def active_model():
    """คืน (ชื่อโมเดล, ฟังก์ชัน predict) โหลดใหม่เฉพาะเมื่อโมเดลที่ดีที่สุดเปลี่ยน ต้องถือ model_lock ก่อนเรียก"""
    best = best_model([model_info(key) for key in MODELS])
    if best is None:
        raise HTTPException(409, "no_model")
    run_dir = RUNS / best["key"]
    model_id = (best["key"], (run_dir / "result.json").stat().st_mtime)
    if loaded["id"] != model_id:
        loaded.update(id=model_id, predict=importlib.import_module(f"model.{best['key']}").load(run_dir))
    return best["name"], loaded["predict"]


def image_path(name):
    if name not in images:  # ส่งเฉพาะไฟล์ที่อยู่ในรายชื่อ
        raise HTTPException(404, "image_not_found")
    return images[name]


def open_gray(name):
    from PIL import Image

    with Image.open(image_path(name)) as img:
        return img.convert("L")


# ---------- API ----------

@app.get("/api/status")
def get_status():
    """ผลการเทรนของทุกโมเดล และชื่อโมเดลที่ใช้อยู่"""
    infos = [model_info(key) for key in MODELS]
    best = best_model(infos)
    return {"models": infos, "active": best and best["key"], "classes": CLASS_NAMES,
            "test": read_json(RUNS / "test_result.json")}


@app.get("/api/random")
def get_random():
    """สุ่มชื่อรูปจาก validate set"""
    return {"file": random.choice(val_images)}


@app.get("/api/predict")
def get_predict(file: str):
    """ทำนาย label ของรูปด้วยโมเดลที่ดีที่สุด"""
    img = open_gray(file)
    with model_lock:
        name, predict = active_model()
        start = time.perf_counter()
        probs = predict(img)
        ms = (time.perf_counter() - start) * 1000
    top = int(probs.argmax())
    cam = getattr(predict, "cam", None)
    return {"model": name, "label": top + 1, "confidence": float(probs[top]), "ms": ms,
            "true_label": labels.get(file),
            "cam": cam and {"layers": list(cam["layers"]), "default": cam["default"]}}


@app.get("/api/score-cam", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def get_score_cam(file: str, label: int, layer: str):
    """รูป PNG ที่วาง heat-map ของ label นั้นทับรูปเดิม"""
    from model import score_cam

    img = open_gray(file)
    with model_lock:
        _, predict = active_model()
        cam = getattr(predict, "cam", None)
        if cam is None or layer not in cam["layers"] or label not in CLASS_NAMES:
            raise HTTPException(422, "score_cam_not_available")
        heat = score_cam.compute(cam, img, label, layer)
    return Response(score_cam.to_png(score_cam.overlay(img, heat)), media_type="image/png")


@app.get("/image/{name}")
def get_image(name: str):
    return FileResponse(image_path(name), media_type="image/jpeg")


if DIST.exists():  # ต้องอยู่ท้ายสุด เพราะรับทุก path ที่เหลือ
    app.mount("/", StaticFiles(directory=DIST, html=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="?", default=IMAGES)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    load_images(args.images)
    if not images:
        sys.exit("No .jpg files found. Put the data folder here, or pass the images folder path.")
    if not DIST.exists():
        print("Web page is not built yet. Run: cd frontend && npm install && npm run build")
    print(f"Found {len(images)} images, {len(val_images)} in the validation set")
    print(f"Open http://127.0.0.1:{args.port}  (press Ctrl+C to stop)", flush=True)
    # 127.0.0.1 คือเข้าได้จากเครื่องนี้เท่านั้น
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
