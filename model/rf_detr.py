"""RF-DETR Nano: หากรอบของตำหนิพร้อมชนิด แล้วใช้กรอบที่มั่นใจที่สุดเป็น label ของรูป

    python -m model.rf_detr        (ควรมี GPU)

กรอบสร้างจาก mask ของ Carinthia-S รูปละ 1 กรอบ รูปที่ไม่มีกรอบเลยถือเป็น label 6
"""
import json
import os
import shutil

import numpy as np
import torch
from PIL import Image

from model import IMAGES, MASKS, ROOT
from model.common import DEVICE, GPU, Run, compute_metrics, count_params, load_split, parse_args, seed_all

NAME = "rf_detr"


def write_coco(df, folder):
    """สร้างชุดข้อมูลแบบ COCO: รูป + _annotations.coco.json"""
    folder.mkdir(parents=True)
    images, boxes = [], []
    for i, (name, label) in enumerate(zip(df.file_name, df.label)):
        try:
            os.link(IMAGES / name, folder / name)  # ใช้ไฟล์เดิมร่วมกัน ไม่เปลืองพื้นที่
        except OSError:
            shutil.copy(IMAGES / name, folder / name)
        images.append({"id": i, "file_name": name, "width": 480, "height": 480})
        if label == 6:
            continue
        with Image.open(MASKS / f"{name[:-4]}.png") as m:
            left, top, right, bottom = m.convert("L").point(lambda v: 255 if v > 127 else 0).getbbox()
        box = [left, top, right - left, bottom - top]
        boxes.append({"id": len(boxes), "image_id": i, "category_id": int(label) - 1, "bbox": box,
                      "area": box[2] * box[3], "iscrowd": 0})
    categories = [{"id": c, "name": f"label_{c + 1}", "supercategory": "none"} for c in range(5)]
    (folder / "_annotations.coco.json").write_text(
        json.dumps({"images": images, "annotations": boxes, "categories": categories}), encoding="utf-8")


def image_probs(classes, scores):
    """คะแนนของกรอบทั้งหมด -> ความน่าจะเป็นของ label 1-6 (label 6 = ไม่มีกรอบไหนน่าเชื่อเกินครึ่ง)"""
    probs = np.zeros(6)
    for c, s in zip(classes, scores):
        if c < 5:
            probs[int(c)] = max(probs[int(c)], float(s))
    probs[5] = 1 - probs[:5].max()
    return probs / probs.sum()


def progress_callback(run, labels, epochs):
    from pytorch_lightning import Callback

    class Progress(Callback):
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            loss = trainer.callback_metrics.get("train/loss")
            run.step(trainer.current_epoch + 1, batch_idx + 1, trainer.num_training_batches,
                     None if loss is None else float(loss))

        def on_validation_epoch_start(self, trainer, module):
            self.pred = {}

        def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            for result, target in zip(outputs["results"], outputs["targets"]):
                probs = image_probs(result["labels"].tolist(), result["scores"].tolist())
                self.pred[int(target["image_id"])] = int(probs.argmax())

        def on_train_epoch_end(self, trainer, module):
            ids = sorted(self.pred)
            metrics = compute_metrics(labels[ids] - 1, np.array([self.pred[i] for i in ids]))
            loss = trainer.callback_metrics.get("train/loss", torch.tensor(0.0))
            run.map50 = float(trainer.callback_metrics.get("val/mAP_50", torch.tensor(0.0)))
            run.best_map50 = max(getattr(run, "best_map50", 0.0), run.map50)
            run.log_epoch(trainer.current_epoch + 1, float(loss), metrics)

    return Progress()


def train(args):
    import rfdetr.training as rf_training
    from rfdetr import RFDETRNano

    seed_all()
    run = Run(NAME, args.epochs)
    build_trainer = rf_training.build_trainer
    try:
        train_df, val_df = load_split("train"), load_split("val", args.limit)
        if args.samples < len(train_df):
            train_df = train_df.groupby("label", group_keys=False).sample(
                frac=args.samples / len(train_df), random_state=0).reset_index(drop=True)
        # หยิบรูปของ label ที่มีน้อยซ้ำไม่ได้ในรูปแบบนี้ จึงใช้ข้อมูลตามสัดส่วนจริง
        data = ROOT / "data" / "rf_detr_coco"
        shutil.rmtree(data, ignore_errors=True)
        write_coco(train_df, data / "train")
        write_coco(val_df, data / "valid")

        callback = progress_callback(run, val_df.label.to_numpy(), args.epochs)
        rf_training.build_trainer = lambda *a, **k: build_trainer(
            *a, **{**k, "extra_callbacks": [*k.get("extra_callbacks", ()), callback]})
        output = run.dir / "output"
        shutil.rmtree(output, ignore_errors=True)
        model = RFDETRNano()
        model.train(
            dataset_dir=str(data), output_dir=str(output), epochs=args.epochs, batch_size=args.batch,
            grad_accum_steps=max(1, 16 // args.batch), num_workers=2 if GPU else 0, tensorboard=False,
            aug_config={"Rotate": {"limit": 10, "p": 0.5}, "RandomBrightnessContrast": {"p": 0.5}})
        shutil.copy(output / "checkpoint_best_total.pth", run.dir / "best.pt")
        run.finish(load(run.dir), count_params(model.model.model), args.limit, map50=run.best_map50)
    except BaseException as e:
        run.status("error", message=f"{type(e).__name__}: {e}"[:300])
        raise
    finally:
        rf_training.build_trainer = build_trainer


def load(run_dir):
    from rfdetr import RFDETRNano

    model = RFDETRNano(pretrain_weights=str(run_dir / "best.pt"), num_classes=5, device=DEVICE)

    def predict(img):
        found = model.predict(img.convert("RGB"), threshold=0.01, include_source_image=False)
        return image_probs(found.class_id, found.confidence)

    return predict


if __name__ == "__main__":
    train(parse_args(epochs=(5, 20), samples=(400, 3215), batch=(4, 8)))
