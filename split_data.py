import shutil, random
from pathlib import Path

random.seed(42)
RAW = Path("raw_data")
OUT = Path("dataset")
SPLITS = {"train": 0.7, "val": 0.15, "test": 0.15}

for cls_dir in RAW.iterdir():
    if not cls_dir.is_dir():
        continue
    imgs = [p for p in cls_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    random.shuffle(imgs)
    n = len(imgs)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])
    parts = {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train + n_val],
        "test": imgs[n_train + n_val:],
    }
    for split, files in parts.items():
        dest = OUT / split / cls_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy(f, dest / f.name)
    print(cls_dir.name, {k: len(v) for k, v in parts.items()})