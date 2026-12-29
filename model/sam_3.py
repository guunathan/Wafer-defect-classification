"""SAM 3: ไม่ได้เทรน ใช้คำสั่งข้อความให้หาตำหนิ แล้ววัดว่าพื้นที่ตรงกับ mask จริงแค่ไหน (IoU)

    python -m model.sam_3

SAM 3 ไม่ได้ทำนาย label 1-6 จึงมีแต่ค่า IoU ในตาราง และไม่ถูกเลือกเป็นโมเดลหลัก
ก่อนใช้ต้องขอสิทธิ์ที่ https://huggingface.co/facebook/sam3 แล้วรัน: hf auth login
"""
import time

import numpy as np
import torch
from PIL import Image

from model import MASKS
from model.common import DEVICE, GPU, Run, count_params, load_split, open_image, parse_args, write_json

NAME = "sam_3"
REPO = "facebook/sam3"
PROMPT = "defect"


def true_mask(name):
    with Image.open(MASKS / f"{name[:-4]}.png") as m:
        return np.asarray(m.convert("L")) > 127


def train(args):
    from transformers import Sam3Model, Sam3Processor

    run = Run(NAME, 1)
    try:
        processor = Sam3Processor.from_pretrained(REPO)
        model = Sam3Model.from_pretrained(REPO, dtype=torch.bfloat16 if GPU else torch.float32).to(DEVICE).eval()
        df = load_split("val")
        df = df[df.label != 6].reset_index(drop=True)
        limit = args.limit or (None if GPU else 40)  # ไม่มี GPU ใช้เวลานานต่อรูป จึงวัดแค่บางส่วน
        if limit and limit < len(df):
            df = df.sample(limit, random_state=0).reset_index(drop=True)

        ious, times = [], []
        for i, name in enumerate(df.file_name, 1):
            img = open_image(name).convert("RGB")
            start = time.perf_counter()
            inputs = processor(images=img, text=PROMPT, return_tensors="pt").to(DEVICE)
            inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
            with torch.inference_mode():
                out = model(**inputs)
            found = processor.post_process_instance_segmentation(out, target_sizes=[img.size[::-1]])[0]["masks"]
            times.append(time.perf_counter() - start)
            truth = true_mask(name)
            guess = found.bool().any(0).cpu().numpy() if len(found) else np.zeros_like(truth)
            ious.append((guess & truth).sum() / (guess | truth).sum())
            run.step(1, i, len(df), phase="evaluate")
        write_json(run.dir / "result.json", {
            "iou": float(np.mean(ious)), "ms_per_image": float(np.median(times) * 1000), "images": len(df),
            "params_m": count_params(model) / 1e6, "device": DEVICE})
        run.status("done", epoch=1)
        print(f"[{NAME}] IoU {np.mean(ious):.4f} on {len(df)} images")
    except BaseException as e:
        gated = "gated" in str(e).lower() or "403" in str(e) or "401" in str(e)
        run.status("error", message="ต้องขอสิทธิ์ใช้ SAM 3 ที่ huggingface.co/facebook/sam3 แล้วรัน hf auth login"
                   if gated else f"{type(e).__name__}: {e}"[:300])
        raise


if __name__ == "__main__":
    train(parse_args())
