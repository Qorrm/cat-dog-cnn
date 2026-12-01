import os
import cv2
import torch
import matplotlib.pyplot as plt
from dataset import test_data, test_loader
from model import SimpleCNN
from resnet_model import build_resnet18

MODEL_NAME = "Resnet18"
CLASSES = ["Cat", "Dog"]
device = "cuda" if torch.cuda.is_available() else "cpu"

if MODEL_NAME == "C":
    model = SimpleCNN(use_bn=True)
else:
    model = build_resnet18()
model = model.to(device)
model.load_state_dict(torch.load(f"checkpoints/best_{MODEL_NAME}.pt", map_location=device))
model.eval()

all_probs = []
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        probs = torch.softmax(outputs, dim=1)
        all_probs.extend(probs.cpu().tolist())

wrong = []
for i in range(len(test_data)):
    path, label = test_data[i]
    p = all_probs[i]
    pred = p.index(max(p))
    if pred != label:
        wrong.append((p[pred], path, label, pred))

wrong.sort(reverse=True)
print(MODEL_NAME, "misclassified images:", len(wrong))

fig, axes = plt.subplots(3, 4, figsize=(14, 10))
for ax, item in zip(axes.flat, wrong[:12]):
    conf, path, label, pred = item
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    ax.imshow(img)
    ax.set_title(
        f"true {CLASSES[label]} | pred {CLASSES[pred]} {conf:.2f}\n{os.path.basename(path)}",
        fontsize=9,
    )
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"errors_{MODEL_NAME}.png", dpi=110)
