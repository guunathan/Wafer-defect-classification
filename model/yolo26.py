# YOLO26n-cls: โมเดลที่เล็กและเร็วที่สุด
import os

import torch
from torch import nn

from model import ROOT
from model.common import fit_classifier, make_predictor, parse_args

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs"))

NAME = "yolo26"
WEIGHTS = ROOT / "runs" / "weights" / "yolo26n-cls.pt"
# YOLO ไม่ต้อง normalize
NORM = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))


# สร้างโมเดลและเปลี่ยน head เป็น 6 label
def build():
    from ultralytics import YOLO

    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS)).model.float()
    head = model.model[-1]
    head.linear = nn.Linear(head.linear.in_features, 6)
    return model, head.linear


# เทรน โดย head เรียนเร็วกว่าตัวหลัก
def train(args):
    model, head = build()
    head_ids = {id(p) for p in head.parameters()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": 5e-4},
        {"params": list(head.parameters()), "lr": 2e-3},
    ]
    fit_classifier(NAME, model, head, groups, args, NORM)


# โหลดโมเดลที่เทรนแล้ว
def load(run_dir):
    saved = torch.load(run_dir / "best.pt", map_location="cpu")
    model, _ = build()
    model.load_state_dict(saved["state"])
    return make_predictor(model, saved["size"], NORM)


if __name__ == "__main__":
    train(parse_args())
