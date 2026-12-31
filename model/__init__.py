# รายชื่อโมเดลและ path ที่ใช้ร่วมกัน
import os
from pathlib import Path

# ปิด Xet เพราะค้างบนเน็ตช้า
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# ที่อยู่ข้อมูลและผลการเทรน
ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("RUNS_DIR", ROOT / "runs"))
IMAGES = ROOT / "data" / "images"
MASKS = ROOT / "data" / "masks"
SPLITS = ROOT / "data" / "splits.csv"

# ชื่อไฟล์โมเดล: ชื่อที่แสดง
MODELS = {
    "resnet50": "ResNet-50 (baseline)",
    "vit": "ViT-S/16",
    "dinov3": "DINOv3 ViT-S/16",
    "yolo26": "YOLO26n-cls",
    "unet": "U-Net",
    "rf_detr": "RF-DETR Nano",
}

# ชื่อ label (ตั้งเอง ไม่ใช่ชื่อทางการ)
CLASS_NAMES = {
    1: "รอยขูด/คราบ",
    2: "เส้นบาง",
    3: "ก้อนอนุภาค",
    4: "หลุม",
    5: "จุดคราบ",
    6: "ไม่เห็นตำหนิ",
}

# label ที่ใช้คิด macro-F1 (2 กับ 5 มีรูปน้อยเกินไป)
SCORED_LABELS = [1, 3, 4, 6]
