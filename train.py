import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

IMG_SIZE = 224
BATCH = 16
EPOCHS_HEAD = 5
EPOCHS_FINE = 100
PATIENCE = 7

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_ds = datasets.ImageFolder("dataset/train", train_tf)
val_ds = datasets.ImageFolder("dataset/val", eval_tf)
classes = train_ds.classes
print("Classes:", classes)

train_dl = DataLoader(train_ds, BATCH, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, BATCH, shuffle=False, num_workers=0)

weights = compute_class_weight("balanced",
                               classes=np.arange(len(classes)),
                               y=train_ds.targets)
weights = torch.tensor(weights, dtype=torch.float).to(device)

model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss(weight=weights)

def run_epoch(dl, train=True, optimizer=None):
    model.train() if train else model.eval()
    total, correct, loss_sum = 0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in tqdm(dl, leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_sum / total, correct / total

def save_model():
    torch.save({"model": model.state_dict(), "classes": classes},
               "best_model.pth")

best_acc = 0

# ---------- مرحلة 1: تدريب الطبقة الأخيرة بس ----------
for p in model.features.parameters():
    p.requires_grad = False
opt = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
for ep in range(EPOCHS_HEAD):
    tl, ta = run_epoch(train_dl, True, opt)
    vl, va = run_epoch(val_dl, False)
    print(f"[Head {ep+1}/{EPOCHS_HEAD}] train {ta:.3f} | val {va:.3f}")
    if va > best_acc:
        best_acc = va
        save_model()

# ---------- مرحلة 2: تدريب آخر طبقات (fine-tuning) ----------
for p in model.features[-3:].parameters():
    p.requires_grad = True
opt = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)

bad = 0
for ep in range(EPOCHS_FINE):
    tl, ta = run_epoch(train_dl, True, opt)
    vl, va = run_epoch(val_dl, False)
    sched.step(vl)
    print(f"[Fine {ep+1}/{EPOCHS_FINE}] train {ta:.3f} | val {va:.3f} "
          f"| val_loss {vl:.3f} | no-improve {bad}/{PATIENCE}")
    if va > best_acc:
        best_acc, bad = va, 0
        save_model()
        print("  -> saved new best model")
    else:
        bad += 1
        if bad >= PATIENCE:
            print("Early stopping")
            break

print("Best val acc:", best_acc)