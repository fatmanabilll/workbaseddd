from pathlib import Path

for cls in sorted(Path("raw_data").iterdir()):
    if cls.is_dir():
        print(cls.name, len(list(cls.glob("*"))))