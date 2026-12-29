"""เทรนหลายโมเดลต่อกันทีละตัว ตัวไหนพังก็ข้ามไปตัวถัดไป

    python python/train_all.py                 ทุกตัว
    python python/train_all.py dinov3 yolo26   เฉพาะที่ระบุ
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import MODELS  # noqa: E402

names = sys.argv[1:] or list(MODELS)
unknown = [n for n in names if n not in MODELS]
if unknown:
    sys.exit(f"Unknown model: {', '.join(unknown)}. Choose from: {', '.join(MODELS)}")
failed = []
for name in names:
    print(f"=== {MODELS[name]} ===", flush=True)
    if subprocess.run([sys.executable, "-m", f"model.{name}"], cwd=ROOT).returncode:
        failed.append(name)
print("Failed: " + ", ".join(failed) if failed else "All done")
sys.exit(bool(failed))
