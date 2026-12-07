import torch, torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns, matplotlib.pyplot as plt

device = "cpu"
ckpt = torch.load("best_model.pth", map_location=device)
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
dl = DataLoader(ds, 16, num_workers=0)

preds, labels = [], []
with torch.no_grad():
    for x, y in dl:
        preds += model(x).argmax(1).tolist()
        labels += y.tolist()

print(classification_report(labels, preds, target_names=classes, digits=3))

sns.heatmap(confusion_matrix(labels, preds), annot=True, fmt="d",
            xticklabels=classes, yticklabels=classes)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()