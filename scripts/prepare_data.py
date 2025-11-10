from pathlib import Path
from src.data_utils import read_jsonl, write_jsonl, train_val_test_split

ROOT = Path(".")
RAW = ROOT / "manim-dataset.jsonl"
OUT_DIR = ROOT / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

items = read_jsonl(RAW)
train, val, test = train_val_test_split(items, train_frac=0.9, val_frac=0.05, seed=42)
write_jsonl(train, OUT_DIR / "train.jsonl")
write_jsonl(val, OUT_DIR / "val.jsonl")
write_jsonl(test, OUT_DIR / "test.jsonl")
print(f"Wrote train {len(train)}, val {len(val)}, test {len(test)} to {OUT_DIR.resolve()}")
