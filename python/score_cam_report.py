"""ตรวจว่าโมเดลมองที่ตำหนิจริง หรือมองมั่วแล้วจำเอา

    .venv\\Scripts\\python python\\score_cam_report.py          โมเดลที่ดีที่สุด
    .venv\\Scripts\\python python\\score_cam_report.py resnet50  ระบุโมเดลเอง

ใช้รูป validate ที่มีตำหนิ เทียบกับ mask ตำหนิจริงจาก Carinthia-S (โมเดล classification ไม่เคยเห็น mask ตอนเทรน)
1) จุดที่ heat-map ร้อนที่สุดอยู่บนตำหนิไหม เทียบกับการเดากลางรูป และการใช้ heat-map ของรูปอื่น
2) ลบตำหนิออกจากรูปแล้วคำตอบเปลี่ยนไหม เทียบกับการลบพื้นหลังที่ขนาดและรูปร่างเท่ากัน
3) โมเดลที่สุ่มน้ำหนักใหม่ (ไม่ได้เรียนอะไรเลย) ให้ heat-map ที่ชี้ตำหนิด้วยไหม ถ้าใช่ แปลว่า heat-map เชื่อไม่ได้

บันทึกตัวเลขที่ runs/score_cam.json และรูปตัวอย่างที่ docs/score_cam.png
"""
import copy
import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import MASKS, MODELS, RUNS  # noqa: E402
from model import score_cam  # noqa: E402
from model.common import crop_border, load_split, open_image, seed_all, write_json  # noqa: E402

PER_LABEL = 50      # label 3 มี 601 รูป จึงสุ่มมาเท่านี้ ส่วน label อื่นใช้ทุกรูป
RANDOM_MODEL = 25   # จำนวนรูปที่ใช้กับโมเดลสุ่มน้ำหนัก
SIDE = 474          # ขนาดรูปหลังตัดขอบดำ
MARGIN = 34         # ยอมให้คลาดได้ 1 patch ของ ViT (16 จาก 224 พิกเซล)
SHADOW = 70         # ระยะรอบตำหนิที่ต้องลบด้วย เพื่อไม่ให้เหลือเงา ซึ่งโมเดลใช้เป็นเบาะแสได้
BLOCK = 40          # ขนาดชิ้นพื้นหลังที่ใช้ปิดทับ


def load_mask(name):
    with Image.open(MASKS / f"{name[:-4]}.png") as m:
        return np.array(crop_border(m.convert("L"))) > 127


def grow(mask, margin=MARGIN):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    return cv2.dilate(np.uint8(mask), kernel) > 0


def heat_of(cam, img, label):
    return cv2.resize(score_cam.compute(cam, img, label), (SIDE, SIDE))


def pointing(heat, near):
    """(จุดร้อนสุดอยู่บนตำหนิไหม, สัดส่วนความร้อนที่อยู่บนตำหนิ)"""
    peak = np.unravel_index(heat.argmax(), heat.shape)
    return bool(near[peak]), float(heat[near].sum() / max(heat.sum(), 1e-9))


def move_away(mask, rng):
    """เลื่อนรูปร่างเดิมไปไว้บนพื้นหลังโดยไม่ทับตำหนิ คืน None ถ้าไม่มีที่ว่างพอ"""
    ys, xs = np.nonzero(mask)
    for _ in range(300):
        dy = rng.integers(-ys.min(), SIDE - ys.max())
        dx = rng.integers(-xs.min(), SIDE - xs.max())
        moved = np.zeros_like(mask)
        moved[ys + dy, xs + dx] = True
        if not (moved & mask).any():
            return moved
    return None


def erase(img, area, keep_out, rng):
    """ปิดบริเวณนั้นด้วยชิ้นพื้นหลังจริงจากรูปเดียวกัน คืน None ถ้าเหลือพื้นหลังไม่พอ

    แยกแสงที่ค่อยๆ เปลี่ยนทั้งรูปออกก่อน แล้วย้ายมาเฉพาะลาย รอยต่อจึงแทบมองไม่เห็น
    """
    source = np.array(img)[:SIDE, :SIDE].astype(np.float32)
    blocked = np.uint8(area | keep_out)
    # มุมซ้ายบนของทุกชิ้นที่ไม่แตะบริเวณต้องห้าม
    total = cv2.integral(blocked)
    free = np.argwhere(total[BLOCK:, BLOCK:] - total[:-BLOCK, BLOCK:] - total[BLOCK:, :-BLOCK] + total[:-BLOCK, :-BLOCK] == 0)
    if len(free) < 500:
        return None
    y, x = np.mgrid[:SIDE, :SIDE].astype(np.float32) / SIDE
    terms = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)
    light = terms @ np.linalg.lstsq(terms[blocked == 0], source[blocked == 0], rcond=None)[0]
    texture = np.zeros_like(source)
    for top in range(0, SIDE, BLOCK):
        for left in range(0, SIDE, BLOCK):
            h, w = min(BLOCK, SIDE - top), min(BLOCK, SIDE - left)
            sy, sx = free[rng.integers(len(free))]
            texture[top:top + h, left:left + w] = (source - light)[sy:sy + h, sx:sx + w]
    inside = np.clip(cv2.distanceTransform(np.uint8(area), cv2.DIST_L2, 5) / 15, 0, 1)  # ค่อยๆ กลืนที่ขอบ
    out = np.array(img)
    out[:SIDE, :SIDE] = np.clip(inside * (light + texture) + (1 - inside) * source, 0, 255)
    return Image.fromarray(out)


def randomized(cam):
    """โมเดลโครงสร้างเดิมแต่สุ่มน้ำหนักใหม่ทั้งหมด"""
    model = copy.deepcopy(cam["model"])
    names = {id(m): n for n, m in cam["model"].named_modules()}
    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    return cam | {"model": model, "layers": {k: model.get_submodule(names[id(m)]) for k, m in cam["layers"].items()}}


def draw_examples(rows, file):
    """แถวบนรูปเดิม แถวล่าง heat-map เส้นเขียวคือขอบตำหนิจริง"""
    columns = []
    for row in rows:
        lines, _ = cv2.findContours(np.uint8(row["mask"]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        plain = np.array(crop_border(row["img"]).convert("RGB"))
        heat = np.array(score_cam.overlay(row["img"], row["heat"]))[:SIDE, :SIDE].copy()
        for picture in (plain, heat):
            cv2.drawContours(picture, lines, -1, (0, 255, 0), 2)
        cv2.putText(plain, f"label {row['label']}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        columns.append(np.vstack([plain, np.full((8, SIDE, 3), 255, np.uint8), heat]))
        columns.append(np.full((columns[0].shape[0], 8, 3), 255, np.uint8))
    sheet = Image.fromarray(np.hstack(columns[:-1]))
    sheet.thumbnail((1500, 1500))
    file.parent.mkdir(exist_ok=True)
    sheet.save(file)


def best_key():
    results = {k: json.loads((RUNS / k / "result.json").read_text(encoding="utf-8"))
               for k in MODELS if (RUNS / k / "result.json").exists()}
    if not results:
        sys.exit("No trained model yet.")
    return max(results, key=lambda k: (results[k]["macro_f1"], results[k]["accuracy"]))


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else best_key()
    predict = importlib.import_module(f"model.{key}").load(RUNS / key)
    if not hasattr(predict, "cam"):
        sys.exit(f"{MODELS[key]} does not support Score-CAM.")
    seed_all()
    rng = np.random.default_rng(42)
    df = load_split("val")
    df = pd.concat([g.sample(min(len(g), PER_LABEL), random_state=42) for label, g in df.groupby("label") if label != 6])
    print(f"{MODELS[key]}: {len(df)} images", flush=True)

    rows, start = [], time.time()
    for i, (name, label) in enumerate(zip(df.file_name, df.label), 1):
        img, mask = open_image(name), load_mask(name)
        near = grow(mask)
        probs = predict(img)
        answer = int(probs.argmax()) + 1
        heat = heat_of(predict.cam, img, answer)
        hit, energy = pointing(heat, near)
        row = {"file": name, "label": int(label), "answer": answer, "img": img, "mask": mask, "near": near, "heat": heat,
               "area": float(near.mean()), "hit": hit, "energy": energy,
               "center": bool(near[SIDE // 2, SIDE // 2]), "prob": float(probs[answer - 1])}
        wide = grow(mask, SHADOW)
        other = move_away(wide, rng)
        for what, area in (("defect", wide), ("background", other)):
            erased = None if area is None else erase(img, area, wide, rng)
            if erased is not None:
                after = predict(erased)
                row[f"{what}_prob"] = float(after[answer - 1])
                row[f"{what}_answer"] = int(after.argmax()) + 1
        rows.append(row)
        if i % 10 == 0:
            print(f"{i}/{len(df)}  {time.time() - start:.0f}s", flush=True)

    # ใช้ heat-map ของรูปถัดไปกับ mask ของรูปนี้: วัดว่าแค่ "ชี้แถวกลางรูป" ได้คะแนนเท่าไร
    order = rng.permutation(len(rows))
    for a, b in zip(order, np.roll(order, 1)):
        rows[a]["swap_hit"], rows[a]["swap_energy"] = pointing(rows[b]["heat"], rows[a]["near"])

    noise = randomized(predict.cam)
    sample = [rows[i] for i in rng.choice(len(rows), min(RANDOM_MODEL, len(rows)), replace=False)]
    for row in sample:
        row["random_hit"], row["random_energy"] = pointing(heat_of(noise, row["img"], row["answer"]), row["near"])

    def mean(field, group=rows):
        values = [r[field] for r in group if field in r]
        return float(np.mean(values)) if values else None

    def erasing(what, group):
        group = [r for r in group if f"{what}_answer" in r]
        answers = [r[f"{what}_answer"] for r in group]
        return {"images": len(group), "changed": sum(a != r["answer"] for a, r in zip(answers, group)),
                "answers": {str(a): answers.count(a) for a in sorted(set(answers))}, "prob": mean(f"{what}_prob", group)}

    def summary(group):
        fields = ("area", "hit", "center", "swap_hit", "energy", "swap_energy", "prob")
        return {"images": len(group), **{f: mean(f, group) for f in fields},
                "erase_defect": erasing("defect", group), "erase_background": erasing("background", group)}

    report = {"key": key, "name": MODELS[key], "layer": predict.cam["default"], "all": summary(rows),
              "per_label": {str(l): summary([r for r in rows if r["label"] == l]) for l in sorted(set(df.label))},
              "random_model": {"images": len(sample), "hit": mean("random_hit", sample), "energy": mean("random_energy", sample),
                               "trained_hit": mean("hit", sample), "trained_energy": mean("energy", sample)},
              "rows": [{k: v for k, v in r.items() if k not in ("img", "mask", "near", "heat")} for r in rows]}
    write_json(RUNS / "score_cam.json", report)
    draw_examples([next(r for r in rows if r["label"] == l) for l in sorted(set(df.label))], ROOT / "docs" / "score_cam.png")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
