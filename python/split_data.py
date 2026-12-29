"""แบ่งข้อมูล train/val/test 70/15/15 แยกทีละ label แล้วบันทึกเป็น data/splits.csv

    python python/split_data.py

- seed คงที่ รันกี่ครั้งก็ได้ผลเดิม และทุกโมเดลใช้ไฟล์นี้ไฟล์เดียวกัน
- รูปที่แทบเหมือนกันถูกจับเป็นกลุ่ม และทั้งกลุ่มอยู่ชุดเดียวกันเสมอ
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
TWIN = 0.98  # ความคล้าย (correlation) ที่ถือว่าเป็นรูปเกือบซ้ำ


def twin_groups(files):
    """คืนเลขกลุ่มของแต่ละรูป รูปที่คล้ายกันมากได้เลขเดียวกัน"""
    vectors = []
    for name in files:
        img = Image.open(ROOT / "data/images" / name).crop((4, 4, 470, 470)).resize((48, 48))
        g = np.asarray(img, np.float32)
        g = g - (g.mean(0) + g.mean(1)[:, None] - g.mean())  # ตัดแสงไล่ระดับของพื้นหลังออก
        vectors.append((g / (np.linalg.norm(g) + 1e-6)).ravel())
    v = np.array(vectors)
    return connected_components(csr_matrix(v @ v.T > TWIN), directed=False)[1]


def split_label(groups, rng):
    """แบ่งรูปของ label เดียว: เติม val และ test ให้ครบ 15% ก่อน ที่เหลือเป็น train"""
    n = len(groups)
    target = max(1, round(0.15 * n))
    result = np.full(n, "train", dtype=object)
    room = {"val": target, "test": target}
    for g in rng.permutation(np.unique(groups)):
        members = np.flatnonzero(groups == g)
        for split in room:
            if len(members) <= room[split]:
                result[members] = split
                room[split] -= len(members)
                break
    return result


def main():
    df = pd.read_csv(ROOT / "data/carinthia.csv", sep=";")[["file_name", "label"]]
    groups = twin_groups(df.file_name)
    rng = np.random.default_rng(SEED)
    df["split"] = ""
    for label in sorted(df.label.unique()):
        idx = np.flatnonzero(df.label == label)
        df.loc[idx, "split"] = split_label(groups[idx], rng)

    leaked = df.groupby(groups).split.nunique().max() > 1
    assert not leaked, "near-duplicate images ended up in different splits"
    df.to_csv(ROOT / "data/splits.csv", index=False)
    table = pd.crosstab(df.label, df.split, margins=True)[["train", "val", "test", "All"]]
    print(table)


if __name__ == "__main__":
    main()
