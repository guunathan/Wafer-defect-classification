"""รายชื่อโมเดลทั้งหมด (ไฟล์นี้ไม่ import torch เพื่อให้หน้าเว็บเปิดได้เร็ว)

ชื่อซ้าย = ชื่อไฟล์ในโฟลเดอร์นี้ และชื่อโฟลเดอร์ผลลัพธ์ใน runs/
"""
import os
from pathlib import Path

# ตัวโหลดแบบ Xet ของ Hugging Face ค้างบนเน็ตช้า จึงใช้การโหลดแบบปกติ
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("RUNS_DIR", ROOT / "runs"))
IMAGES = ROOT / "data" / "images"
MASKS = ROOT / "data" / "masks"
SPLITS = ROOT / "data" / "splits.csv"

MODELS = {
    "resnet50": "ResNet-50 (baseline)",
    "vit": "ViT-S/16",
    "dinov3": "DINOv3 ViT-S/16",
    "yolo26": "YOLO26n-cls",
    "unet": "U-Net",
    "rf_detr": "RF-DETR Nano",
    "sam_3": "SAM 3",
}

# ชื่อ label ตั้งจากการดูรูปตัวอย่าง ไม่ใช่ชื่อทางการของชุดข้อมูล
CLASS_NAMES = {
    1: "รอยขูด/คราบ",
    2: "เส้นบาง",
    3: "ก้อนอนุภาค",
    4: "หลุม",
    5: "จุดคราบ",
    6: "ไม่เห็นตำหนิ",
}

# label 2 และ 5 มีใน validate แค่ชุดละ 1 รูป จึงไม่นำมาคิด macro-F1 ที่ใช้เลือกโมเดล
SCORED_LABELS = [1, 3, 4, 6]
