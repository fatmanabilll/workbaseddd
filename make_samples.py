import random, shutil
from pathlib import Path

random.seed(1)
SRC = Path("dataset/test")
OUT = Path("test_samples")
N = 10
OUT.mkdir(exist_ok=True)

for cls in sorted(SRC.iterdir()):
    if not cls.is_dir():
        continue
    imgs = [p for p in cls.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    for p in random.sample(imgs, min(N, len(imgs))):
        shutil.copy(p, OUT / f"{cls.name}__{p.name}")

print("Done:", len(list(OUT.iterdir())), "images in test_samples")