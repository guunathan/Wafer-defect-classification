# ResNet-50: โมเดล baseline
import timm
import torch

from model.common import IMAGENET, fit_classifier, make_predictor, parse_args

NAME = "resnet50"
ARCH = "resnet50.a1_in1k"


# สร้างโมเดล
def build(pretrained):
    return timm.create_model(ARCH, pretrained=pretrained, num_classes=6)


# เทรน โดย head เรียนเร็วกว่าตัวหลัก
def train(args):
    model = build(pretrained=True)
    head = model.fc
    head_ids = {id(p) for p in head.parameters()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": 1e-4},
        {"params": list(head.parameters()), "lr": 1e-3},
    ]
    fit_classifier(NAME, model, head, groups, args)


# โหลดโมเดลที่เทรนแล้ว
def load(run_dir):
    saved = torch.load(run_dir / "best.pt", map_location="cpu")
    model = build(pretrained=False)
    model.load_state_dict(saved["state"])
    predict = make_predictor(model, saved["size"])
    # layer ที่ดู Score-CAM ได้
    predict.cam = {"model": model, "size": saved["size"], "norm": IMAGENET,
                   "layers": {str(n): getattr(model, f"layer{n}") for n in (2, 3, 4)}, "default": "4"}
    return predict


if __name__ == "__main__":
    train(parse_args())
