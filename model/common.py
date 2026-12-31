# ส่วนที่ทุกโมเดลใช้ร่วมกัน: ข้อมูล การวัดผล และการเทรน
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model import IMAGES, RUNS, SCORED_LABELS, SPLITS

# ใช้ GPU ถ้ามี
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU = DEVICE == "cuda"
NUM_CLASSES = 6
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SCORED = [label - 1 for label in SCORED_LABELS]


# อ่านรายชื่อรูปของชุดที่เลือก
def load_split(split, limit=None):
    if not SPLITS.exists():
        raise SystemExit("data/splits.csv not found. Run: python python/split_data.py")
    df = pd.read_csv(SPLITS)
    df = df[df.split == split].reset_index(drop=True)
    if limit and limit < len(df):
        df = df.sample(limit, random_state=0).reset_index(drop=True)
    return df


# เปิดรูปเป็นขาวดำ
def open_image(name):
    return Image.open(IMAGES / name).convert("L")


# ตัดขอบดำออก
def crop_border(img):
    return img.crop((0, 0, 474, 474))


# แปลงรูปเป็น tensor
def to_tensor(img, size, norm=IMAGENET):
    x = torch.from_numpy(np.array(crop_border(img).resize((size, size), Image.BILINEAR), np.float32) / 255)
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in norm)
    return (x.expand(3, -1, -1) - mean) / std


# สุ่มหมุน เลื่อน ปรับแสง (ไม่พลิก เพราะทิศเงามีความหมาย)
def augment(img, mask=None):
    w, h = img.size
    angle = random.uniform(-10, 10)
    shift = (random.uniform(-0.06, 0.06) * w, random.uniform(-0.06, 0.06) * h)
    fill = int(np.asarray(img).mean())
    img = img.rotate(angle, Image.BILINEAR, translate=shift, fillcolor=fill)
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
    if mask is None:
        return img
    return img, mask.rotate(angle, Image.NEAREST, translate=shift, fillcolor=0)


# ชุดข้อมูลรูปกับ label
class SemDataset(Dataset):
    def __init__(self, df, size, norm=IMAGENET, train=False):
        self.df, self.size, self.norm, self.train = df, size, norm, train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = open_image(self.df.file_name[i])
        if self.train:
            img = augment(img)
        return to_tensor(img, self.size, self.norm), int(self.df.label[i]) - 1


# หยิบ label ที่มีน้อยให้บ่อยขึ้น
def balanced_sampler(df, samples):
    counts = df.label.map(df.label.value_counts())
    return WeightedRandomSampler(np.array(1 / np.sqrt(counts)), samples)


# ป้อนรูปทีละ batch
def make_loader(dataset, batch, sampler=None):
    return DataLoader(dataset, batch, sampler=sampler, num_workers=2 if GPU else 0, pin_memory=GPU)


# คำนวณคะแนน
def compute_metrics(y, pred):
    scored = dict(labels=SCORED, average="macro", zero_division=0)
    every = list(range(NUM_CLASSES))
    recall = recall_score(y, pred, labels=every, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, **scored)),
        "precision": float(precision_score(y, pred, **scored)),
        "recall": float(recall_score(y, pred, **scored)),
        "recall_per_label": {str(i + 1): float(r) for i, r in enumerate(recall)},
        "confusion": confusion_matrix(y, pred, labels=every).tolist(),
    }


# วัดผลและจับเวลาทีละรูป
def evaluate_predictor(predict, split, limit=None, on_step=None):
    df = load_split(split, limit)
    # รอบแรกช้า จึงไม่นับเวลา
    predict(open_image(df.file_name[0]))
    pred, times = [], []
    for i, name in enumerate(df.file_name):
        img = open_image(name)
        start = time.perf_counter()
        pred.append(int(np.argmax(predict(img))))
        times.append(time.perf_counter() - start)
        if on_step and i % 20 == 0:
            on_step(i, len(df))
    metrics = compute_metrics(df.label.to_numpy() - 1, np.array(pred))
    return metrics | {"ms_per_image": float(np.median(times) * 1000), "images": len(df)}


# เขียนไฟล์แบบไม่ให้เว็บอ่านเจอครึ่งเดียว
def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for _ in range(50):
        try:
            os.replace(tmp, path)
            return
        # ไฟล์ถูกอ่านอยู่ รอแล้วลองใหม่
        except PermissionError:
            time.sleep(0.02)
    os.replace(tmp, path)


# บันทึกความคืบหน้าลง runs/
class Run:
    def __init__(self, name, epochs):
        self.name, self.epochs, self.start = name, epochs, time.time()
        self.dir = RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in ("metrics.jsonl", "result.json"):
            (self.dir / old).unlink(missing_ok=True)
        self.best = -1.0
        self.last_write = 0.0
        self.status("training", epoch=0)

    # บันทึกสถานะปัจจุบัน
    def status(self, state, **info):
        write_json(self.dir / "status.json", {
            "state": state, "epochs": self.epochs, "pid": os.getpid(), "device": DEVICE,
            "started": self.start, "updated": time.time(), **info})

    # อัปเดตทุก 1 วินาที
    def step(self, epoch, step, steps, loss=None, phase="train"):
        if time.time() - self.last_write > 1:
            self.last_write = time.time()
            self.status("training", epoch=epoch, step=step, steps=steps, loss=loss, phase=phase)

    # บันทึกผล epoch คืน True ถ้าดีที่สุด
    def log_epoch(self, epoch, loss, metrics):
        row = {"epoch": epoch, "loss": loss, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
               "seconds": time.time() - self.start}
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{self.name}] epoch {epoch}/{self.epochs} loss {loss:.4f} "
              f"accuracy {row['accuracy']:.4f} macro-F1 {row['macro_f1']:.4f}", flush=True)
        self.status("training", epoch=epoch, loss=loss)
        if metrics["macro_f1"] > self.best:
            self.best = metrics["macro_f1"]
            return True
        return False

    # วัดผลสุดท้ายแล้วบันทึก
    def finish(self, predict, params, limit=None, **extra):
        result = evaluate_predictor(
            predict, "val", limit, lambda i, n: self.step(self.epochs, i, n, phase="evaluate"))
        result |= {"params_m": params / 1e6, "train_seconds": time.time() - self.start, "device": DEVICE, **extra}
        write_json(self.dir / "result.json", result)
        self.status("done", epoch=self.epochs)
        print(f"[{self.name}] done: accuracy {result['accuracy']:.4f} macro-F1 {result['macro_f1']:.4f} "
              f"{result['ms_per_image']:.0f} ms/image", flush=True)
        return result


# นับพารามิเตอร์
def count_params(model):
    return sum(p.numel() for p in model.parameters())


# YOLO คืนค่าเป็นคู่ จึงต้องแยก
def logits_of(output):
    return output[1] if isinstance(output, (tuple, list)) else output


# สร้างฟังก์ชันทำนายจากโมเดล
def make_predictor(model, size, norm=IMAGENET):
    model.to(DEVICE).eval()

    @torch.inference_mode()
    def predict(img):
        x = to_tensor(img, size, norm)[None].to(DEVICE)
        return logits_of(model(x)).softmax(1)[0].cpu().numpy()

    return predict


# วัดผลทั้งชุดหลังจบ epoch
@torch.inference_mode()
def eval_loader(model, loader):
    model.eval()
    y, pred = [], []
    for x, target in loader:
        pred.append(logits_of(model(x.to(DEVICE))).argmax(1).cpu())
        y.append(target)
    return compute_metrics(torch.cat(y).numpy(), torch.cat(pred).numpy())


# เทรน: epoch แรกเฉพาะ head จากนั้นทั้งโมเดล
def fit_classifier(name, model, head, param_groups, args, norm=IMAGENET):
    seed_all()
    run = Run(name, args.epochs)
    try:
        train_df = load_split("train")
        train_set = SemDataset(train_df, args.size, norm, train=True)
        loader = make_loader(train_set, args.batch, balanced_sampler(train_df, args.samples))
        val_loader = make_loader(SemDataset(load_split("val", args.limit), args.size, norm), args.batch)
        model.to(DEVICE)
        loss_fn = nn.CrossEntropyLoss()

        for epoch in range(1, args.epochs + 1):
            head_only = epoch == 1 and args.epochs > 1
            if head_only:
                for p in model.parameters():
                    p.requires_grad = False
                for p in head.parameters():
                    p.requires_grad = True
                optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
                scheduler = None
            elif epoch == 2 or args.epochs == 1:
                for p in model.parameters():
                    p.requires_grad = True
                optimizer = torch.optim.AdamW(param_groups, weight_decay=0.05)
                total = len(loader) * max(1, args.epochs - 1)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer, [g["lr"] for g in param_groups], total_steps=total, pct_start=0.15)

            # คงค่า BatchNorm ไว้ตอนเทรนเฉพาะ head
            model.train(not head_only)
            head.train()
            total_loss = 0.0
            for step, (x, y) in enumerate(loader, 1):
                with torch.autocast(DEVICE, enabled=GPU, dtype=torch.bfloat16):
                    loss = loss_fn(logits_of(model(x.to(DEVICE))).float(), y.to(DEVICE))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler:
                    scheduler.step()
                total_loss += loss.item()
                run.step(epoch, step, len(loader), total_loss / step)
            if run.log_epoch(epoch, total_loss / len(loader), eval_loader(model, val_loader)):
                torch.save({"state": model.state_dict(), "size": args.size}, run.dir / "best.pt")

        # ใช้ epoch ที่ดีที่สุด
        model.load_state_dict(torch.load(run.dir / "best.pt", map_location=DEVICE)["state"])
        run.finish(make_predictor(model, args.size, norm), count_params(model), args.limit)
    except BaseException as e:
        run.status("error", message=f"{type(e).__name__}: {e}"[:300])
        raise


# ล็อกการสุ่มให้ได้ผลเดิม
def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ตัวเลือกคำสั่ง ค่าคู่คือ (CPU, GPU)
def parse_args(epochs=(8, 15), samples=(1600, 3215), batch=(16, 32), size=(224, 384)):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=epochs[GPU])
    p.add_argument("--samples", type=int, default=samples[GPU], help="images drawn per epoch")
    p.add_argument("--batch", type=int, default=batch[GPU])
    p.add_argument("--size", type=int, default=size[GPU])
    p.add_argument("--limit", type=int, help="use only N validation images (quick test)")
    return p.parse_args()
