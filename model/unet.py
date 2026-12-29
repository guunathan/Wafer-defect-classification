"""U-Net: ระบายว่าพิกเซลไหนเป็นตำหนิชนิดใด แล้วสรุปเป็น label ของทั้งรูป

    python -m model.unet

ใช้ mask จาก Carinthia-S (data/masks) รูปที่ไม่พบตำหนิเลยถือเป็น label 6
"""
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset

from model import MASKS
from model.common import (DEVICE, GPU, Run, augment, balanced_sampler, compute_metrics, count_params, crop_border,
                          load_split, make_loader, open_image, parse_args, seed_all, to_tensor)

NAME = "unet"
MIN_PIXELS = 10  # พบตำหนิน้อยกว่านี้ถือว่าไม่มีตำหนิ


def build(pretrained):
    # 6 ช่อง = พื้นหลัง + label 1-5 (label 6 คือไม่มีตำหนิ จึงไม่มีช่องของตัวเอง)
    return smp.Unet("resnet18", encoder_weights="imagenet" if pretrained else None, classes=6)


class MaskDataset(Dataset):
    def __init__(self, df, size, train=False):
        self.df, self.size, self.train = df, size, train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        name, label = self.df.file_name[i], int(self.df.label[i])
        img = open_image(name)
        with Image.open(MASKS / f"{name[:-4]}.png") as m:
            mask = m.convert("L").point(lambda v: 255 if v > 127 else 0)
        if self.train:
            img, mask = augment(img, mask)
        mask = np.array(crop_border(mask).resize((self.size, self.size), Image.NEAREST)) > 0
        target = torch.from_numpy(mask).long() * (label if label < 6 else 0)
        return to_tensor(img, self.size), target, label - 1


def image_probs(pixel_probs):
    """ความน่าจะเป็นรายพิกเซล [6, H, W] (0 = พื้นหลัง) -> ความน่าจะเป็นของ label 1-6 ทั้งรูป"""
    flat = pixel_probs.flatten(1)
    found = flat.argmax(0) > 0
    if found.sum() < MIN_PIXELS:  # ไม่พบตำหนิ: ดูจุดที่น่าสงสัยที่สุดเพื่อบอกความมั่นใจ
        found = torch.zeros_like(found)
        found[(1 - flat[0]).topk(MIN_PIXELS).indices] = True
    mean = flat[:, found].mean(1)
    return torch.cat([mean[1:], mean[:1]])


@torch.inference_mode()
def evaluate(model, loader):
    """คืนผลระดับรูป และ IoU เฉลี่ยของพื้นที่ตำหนิ (เฉพาะรูปที่มีตำหนิ)"""
    model.eval()
    y, pred, ious = [], [], []
    for x, target, label in loader:
        probs = model(x.to(DEVICE)).float().softmax(1).cpu()
        for p, t, l in zip(probs, target, label):
            pred.append(int(image_probs(p).argmax()))
            y.append(int(l))
            if (t > 0).any():
                a, b = p.argmax(0) > 0, t > 0
                ious.append(float((a & b).sum() / (a | b).sum()))
    return compute_metrics(np.array(y), np.array(pred)), float(np.mean(ious))


def train(args):
    seed_all()
    run = Run(NAME, args.epochs)
    try:
        train_df = load_split("train")
        loader = make_loader(MaskDataset(train_df, args.size, train=True), args.batch,
                             balanced_sampler(train_df, args.samples))
        val_loader = make_loader(MaskDataset(load_split("val", args.limit), args.size), args.batch)
        model = build(pretrained=True).to(DEVICE)
        groups = [
            {"params": model.encoder.parameters(), "lr": 2e-4},
            {"params": [*model.decoder.parameters(), *model.segmentation_head.parameters()], "lr": 1e-3},
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, [2e-4, 1e-3], total_steps=len(loader) * args.epochs, pct_start=0.15)
        ce, dice = nn.CrossEntropyLoss(), smp.losses.DiceLoss("multiclass")

        best_iou = 0.0
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for step, (x, target, _) in enumerate(loader, 1):
                target = target.to(DEVICE)
                with torch.autocast(DEVICE, enabled=GPU, dtype=torch.bfloat16):
                    out = model(x.to(DEVICE)).float()
                loss = ce(out, target) + dice(out, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += loss.item()
                run.step(epoch, step, len(loader), total / step)
            metrics, iou = evaluate(model, val_loader)
            if run.log_epoch(epoch, total / len(loader), metrics):
                best_iou = iou
                torch.save({"state": model.state_dict(), "size": args.size}, run.dir / "best.pt")

        run.finish(load(run.dir), count_params(model), args.limit, iou=best_iou)
    except BaseException as e:
        run.status("error", message=f"{type(e).__name__}: {e}"[:300])
        raise


def load(run_dir):
    saved = torch.load(run_dir / "best.pt", map_location="cpu")
    model = build(pretrained=False)
    model.load_state_dict(saved["state"])
    model.to(DEVICE).eval()

    @torch.inference_mode()
    def predict(img):
        x = to_tensor(img, saved["size"])[None].to(DEVICE)
        return image_probs(model(x).float().softmax(1)[0].cpu()).numpy()

    return predict


if __name__ == "__main__":
    train(parse_args())
