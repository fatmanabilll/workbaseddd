import hashlib
from pathlib import Path
from PIL import Image

seen = {}
for f in Path("raw_data").rglob("*"):
    if not f.is_file() or f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    try:
        with Image.open(f) as im:
            im.verify()
    except Exception:
        print("Corrupted:", f)
        f.unlink()
        continue
    h = hashlib.md5(f.read_bytes()).hexdigest()
    if h in seen:
        print("Duplicate:", f)
        f.unlink()
    else:
        seen[h] = f

print("Done")