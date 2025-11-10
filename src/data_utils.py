import json
import random
from pathlib import Path

def read_jsonl(path):
    path = Path(path)
    items = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def write_jsonl(items, path):
    path = Path(path)
    with path.open("w", encoding="utf-8") as fh:
        for obj in items:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

def train_val_test_split(items, train_frac=0.9, val_frac=0.05, seed=42):
    rnd = random.Random(seed)
    items_copy = items[:]
    rnd.shuffle(items_copy)
    n = len(items_copy)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = items_copy[:n_train]
    val = items_copy[n_train:n_train + n_val]
    test = items_copy[n_train + n_val:]
    return train, val, test
    
