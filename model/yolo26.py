"""YOLO26n-cls: รุ่น classification ของ YOLO26 เล็กและเร็วที่สุดในกลุ่ม

    python -m model.yolo26

ใช้น้ำหนักและโครงสร้างจาก Ultralytics แต่เทรนด้วยลูปเดียวกับ ResNet และ ViT
เพื่อให้ข้อมูล การสุ่ม และการวัดผลเหมือนกันทุกโมเดล
"""
import os

import torch
from torch import nn

from model import ROOT
from model.common import fit_classifier, make_predictor, parse_args

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs"))

NAME = "yolo26"
WEIGHTS = ROOT / "runs" / "weights" / "yolo26n-cls.pt"
NORM = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))  # YOLO รับค่าพิกเซล 0-1 โดยไม่ normalize


def build():
    from ultralytics import YOLO

    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS)).model.float()
    head = model.model[-1]
    head.linear = nn.Linear(head.linear.in_features, 6)
    return model, head.linear


def train(args):
    model, head = build()
    head_ids = {id(p) for p in head.parameters()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": 5e-4},
        {"params": list(head.parameters()), "lr": 2e-3},
    ]
    fit_classifier(NAME, model, head, groups, args, NORM)


def load(run_dir):
    saved = torch.load(run_dir / "best.pt", map_location="cpu")
    model, _ = build()
    model.load_state_dict(saved["state"])
    return make_predictor(model, saved["size"], NORM)


if __name__ == "__main__":
    train(parse_args())
