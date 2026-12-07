import csv, sys
import torch, torch.nn as nn
from pathlib import Path
from PIL import Image
from torchvision import transforms, models

ckpt = torch.load("best_model.pth", map_location="cpu")
classes = ckpt["classes"]

model = models.efficientnet_b0()
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
model.load_state_dict(ckpt["model"])
model.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

folder = Path(sys.argv[1])
rows = []
ok_count, total = 0, 0

with torch.no_grad():
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        x = tf(Image.open(f).convert("RGB")).unsqueeze(0)
        probs = torch.softmax(model(x), 1)[0]
        i = probs.argmax().item()

        # لو اسم الصورة بيبدأ باسم الكلاس الحقيقي (زي test_samples) نقارن
        known = any(f.name.startswith(c + "__") for c in classes)
        correct = f.name.startswith(classes[i] + "__") if known else ""
        if known:
            total += 1
            ok_count += int(correct)

        status = "" if not known else ("OK" if correct else "WRONG")
        rows.append([f.name, classes[i], f"{probs[i]:.2f}", correct])
        print(f.name, "->", classes[i], f"{probs[i]:.2%}", status)

with open("predictions.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["image", "prediction", "confidence", "correct"])
    w.writerows(rows)

if total:
    print(f"\nCorrect: {ok_count}/{total} ({ok_count/total:.1%})")
print("Saved predictions.csv")