"""ViT-S/16: fine-tune ทั้งตัว โดย layer ต้นๆ ใช้ learning rate ต่ำกว่า layer ท้าย

    python -m model.vit
"""
import timm
import torch
from timm.optim import param_groups_layer_decay

from model.common import fit_classifier, make_predictor, parse_args

NAME = "vit"
ARCH = "vit_small_patch16_224.augreg_in21k_ft_in1k"
NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
LR = 2e-4


def build(pretrained, size):
    return timm.create_model(ARCH, pretrained=pretrained, num_classes=6, img_size=size, drop_path_rate=0.1)


def train(args):
    model = build(True, args.size)
    groups = [
        {"params": g["params"], "lr": LR * g["lr_scale"], "weight_decay": g["weight_decay"]}
        for g in param_groups_layer_decay(model, weight_decay=0.05, layer_decay=0.75)
    ]
    fit_classifier(NAME, model, model.head, groups, args, NORM)


def load(run_dir):
    saved = torch.load(run_dir / "best.pt", map_location="cpu")
    model = build(False, saved["size"])
    model.load_state_dict(saved["state"])
    predict = make_predictor(model, saved["size"], NORM)
    predict.cam = {"model": model, "size": saved["size"], "norm": NORM, "prefix": model.num_prefix_tokens,
                   "layers": {str(n): model.blocks[n - 1].norm1 for n in (4, 8, 12)}, "default": "8"}
    return predict


if __name__ == "__main__":
    train(parse_args())
