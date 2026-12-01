import os
import torch
from torch import nn
from dataset import train_loader, val_loader
from resnet_model import build_resnet18
import random

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

RUN_NAME = "Resnet18"
torch.manual_seed(99)
random.seed(99)

model = build_resnet18().to(device)
criterion = nn.CrossEntropyLoss()
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.Adam(trainable_params, lr=1e-4)


def train_one_epoch(model, loader):
    model.train()
    net = model[1]
    net.bn1.eval()
    net.layer1.eval()
    net.layer2.eval()
    net.layer3.eval()

    total_loss, correct, n = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        n += images.size(0)

    return total_loss / n, correct / n


def evaluate(model, loader):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            n += images.size(0)

    return total_loss / n, correct / n


CHECKPOINT_DIR = "checkpoints"
HISTORY_DIR = "histories"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)

best_acc = 0
history_path = os.path.join(HISTORY_DIR, f"history_{RUN_NAME}.csv")
model_path = os.path.join(CHECKPOINT_DIR, f"best_{RUN_NAME}.pt")

with open(history_path, "w") as f:
    f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")

for epoch in range(10):

    train_loss, train_acc = train_one_epoch(model, train_loader)
    val_loss, val_acc = evaluate(model, val_loader)
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), model_path)

    print(f"epoch {epoch+1}: loss {train_loss:.4f}, acc {train_acc:.4f}")
    print(f"epoch {epoch+1}: loss_val {val_loss:.4f}, acc_val {val_acc:.4f}")

    with open(history_path, "a") as f:
        f.write(f"{epoch+1},{train_loss},{train_acc},{val_loss},{val_acc}\n")
