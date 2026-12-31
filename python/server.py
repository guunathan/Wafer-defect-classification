# เว็บ server: FastAPI + หน้าเว็บ React
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# สลับไปใช้ python ใน .venv เอง
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if __name__ == "__main__" and VENV_PYTHON.exists() and Path(sys.prefix).resolve() != ROOT / ".venv":
    try:
        sys.exit(subprocess.run([str(VENV_PYTHON), *sys.argv]).returncode)
    except KeyboardInterrupt:
        sys.exit()

import csv
import importlib
import json
import random
import threading
import time

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(ROOT))
from model import CLASS_NAMES, IMAGES, MODELS, RUNS, SPLITS

# เงียบเกินนี้ถือว่าหยุดเทรน
STALE_SECONDS = 300
DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="SEM defect API")
images, labels, val_images = {}, {}, []


# เก็บรายชื่อรูปและ label
def load_images(folder):
    images.update({p.name: p for p in Path(folder).glob("*.jpg")})
    if SPLITS.exists():
        with open(SPLITS, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                labels[row["file_name"]] = int(row["label"])
                if row["split"] == "val" and row["file_name"] in images:
                    val_images.append(row["file_name"])
    if not val_images:
        val_images.extend(images)


# อ่าน JSON ถ้าอ่านไม่ได้คืน None
def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# อ่านผลแต่ละ epoch
def read_epochs(path):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        # ข้ามบรรทัดที่ยังเขียนไม่เสร็จ
        except ValueError:
            pass
    return rows


# รวมข้อมูลของโมเดล
def model_info(key):
    status = read_json(RUNS / key / "status.json") or {"state": "waiting"}
    if status["state"] == "training" and time.time() - status["updated"] > STALE_SECONDS:
        status["state"] = "stopped"
    return {"key": key, "name": MODELS[key], "status": status,
            "epochs": read_epochs(RUNS / key / "metrics.jsonl"),
            "result": read_json(RUNS / key / "result.json")}


# เลือกโมเดลที่ macro-F1 สูงสุด
def best_model(infos):
    done = [m for m in infos if m["result"] and "macro_f1" in m["result"]]
    return max(done, key=lambda m: (m["result"]["macro_f1"], m["result"]["accuracy"]), default=None)


# ใช้โมเดลทีละงาน
model_lock = threading.Lock()
loaded = {"id": None, "predict": None}


# โหลดโมเดลที่ดีที่สุด (โหลดครั้งเดียว)
def active_model():
    best = best_model([model_info(key) for key in MODELS])
    if best is None:
        raise HTTPException(409, "no_model")
    run_dir = RUNS / best["key"]
    model_id = (best["key"], (run_dir / "result.json").stat().st_mtime)
    if loaded["id"] != model_id:
        loaded.update(id=model_id, predict=importlib.import_module(f"model.{best['key']}").load(run_dir))
    return best["name"], loaded["predict"]


# อนุญาตเฉพาะรูปในรายชื่อ
def image_path(name):
    if name not in images:
        raise HTTPException(404, "image_not_found")
    return images[name]


# เปิดรูปเป็นขาวดำ
def open_gray(name):
    from PIL import Image

    with Image.open(image_path(name)) as img:
        return img.convert("L")


@app.get("/api/status")
def get_status():
    """ผลการเทรนทุกโมเดล"""
    infos = [model_info(key) for key in MODELS]
    best = best_model(infos)
    return {"models": infos, "active": best and best["key"], "classes": CLASS_NAMES,
            "test": read_json(RUNS / "test_result.json")}


@app.get("/api/random")
def get_random():
    """สุ่มรูปจาก validate"""
    return {"file": random.choice(val_images)}


@app.get("/api/predict")
def get_predict(file: str):
    """ทำนาย label"""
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
    """สร้าง heat-map"""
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
    """ส่งไฟล์รูป"""
    return FileResponse(image_path(name), media_type="image/jpeg")


# ส่งหน้าเว็บ (ต้องอยู่หลัง API ทั้งหมด)
if DIST.exists():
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
    # เข้าได้จากเครื่องนี้เท่านั้น
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
