import shutil
import torch, torch.nn as nn
from pathlib import Path
from torchvision import datasets, transforms, models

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
ds = datasets.ImageFolder("dataset/test", tf)
out = Path("errors")

with torch.no_grad():
    for i, (path, label) in enumerate(ds.samples):
        x, _ = ds[i]
        probs = torch.softmax(model(x.unsqueeze(0)), 1)[0]
        pred = probs.argmax().item()
        if pred != label:
            dest = out / f"{classes[label]}__as__{classes[pred]}"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, dest / f"{probs[pred]:.2f}_{Path(path).name}")

print("Done. Check the 'errors' folder")