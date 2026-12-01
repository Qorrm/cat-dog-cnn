import torch
from dataset import val_loader, test_loader
from model import SimpleCNN
from resnet_model import build_resnet18

MODEL_NAME = "Resnet18"
SPLIT = "test"

device = "cuda" if torch.cuda.is_available() else "cpu"

if MODEL_NAME == "C":
    model = SimpleCNN(use_bn=True)
else:
    model = build_resnet18()

model = model.to(device)
model.load_state_dict(torch.load(f"checkpoints/best_{MODEL_NAME}.pt", map_location=device))
model.eval()

loader = val_loader if SPLIT == "val" else test_loader

cat_as_cat = 0
cat_as_dog = 0
dog_as_dog = 0
dog_as_cat = 0

with torch.no_grad():
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(1)

        cat_as_cat += ((labels == 0) & (preds == 0)).sum().item()
        cat_as_dog += ((labels == 0) & (preds == 1)).sum().item()
        dog_as_dog += ((labels == 1) & (preds == 1)).sum().item()
        dog_as_cat += ((labels == 1) & (preds == 0)).sum().item()

total = cat_as_cat + cat_as_dog + dog_as_dog + dog_as_cat
accuracy = (cat_as_cat + dog_as_dog) / total

precision_cat = cat_as_cat / (cat_as_cat + dog_as_cat)
recall_cat = cat_as_cat / (cat_as_cat + cat_as_dog)
f1_cat = (2 * precision_cat * recall_cat) / (precision_cat + recall_cat)

precision_dog = dog_as_dog / (dog_as_dog + cat_as_dog)
recall_dog = dog_as_dog / (dog_as_dog + dog_as_cat)
f1_dog = 2 * precision_dog * recall_dog / (precision_dog + recall_dog)

print(f"model: {MODEL_NAME} | set: {SPLIT}")

print("             pred Cat   pred Dog")
print(f"actual Cat     {cat_as_cat:8d}   {cat_as_dog:8d}")
print(f"actual Dog     {dog_as_cat:8d}   {dog_as_dog:8d}")

print(f"total: {total}, accuracy: {accuracy:.4f}")
print(f"Cat: precision {precision_cat:.4f}, recall {recall_cat:.4f}, f1 {f1_cat:.4f}")
print(f"Dog: precision {precision_dog:.4f}, recall {recall_dog:.4f}, f1 {f1_dog:.4f}")
