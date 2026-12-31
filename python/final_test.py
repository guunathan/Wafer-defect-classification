# วัดโมเดลที่ดีที่สุดบน test set ครั้งเดียว
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import MODELS, RUNS
from model.common import evaluate_predictor, write_json

out = RUNS / "test_result.json"
# กันการวัดซ้ำ
if out.exists():
    sys.exit(f"Test set was already used: {out}\nDelete that file only if you really want to measure again.")

# รวมผลของทุกโมเดล
results = {}
for key in MODELS:
    file = RUNS / key / "result.json"
    if file.exists():
        r = json.loads(file.read_text(encoding="utf-8"))
        if "macro_f1" in r:
            results[key] = r
if not results:
    sys.exit("No trained model yet.")
# เลือกตัวที่ดีที่สุดแล้ววัดผล
best = max(results, key=lambda k: (results[k]["macro_f1"], results[k]["accuracy"]))
print("Best on validation:", MODELS[best])
r = evaluate_predictor(importlib.import_module(f"model.{best}").load(RUNS / best), "test")
write_json(out, {"key": best, "name": MODELS[best], **r})
print(f"Test accuracy {r['accuracy']:.4f}, macro-F1 {r['macro_f1']:.4f}")
print("Recall per label:", {k: round(v, 3) for k, v in r["recall_per_label"].items()})
