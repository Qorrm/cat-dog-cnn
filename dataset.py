import os
import cv2
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import random
import numpy as np

DATA_DIR = "data/PetImages"
CLASSES = ["Cat", "Dog"]


def list_images(cls):
    folder = os.path.join(DATA_DIR, cls)
    return [
        os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(".jpg")
    ]


class CatDogDataset(Dataset):
    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (128, 128))

        if self.augment:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)

            if random.random() < 0.5:
                angle = random.uniform(-15, 15)
                M = cv2.getRotationMatrix2D((64, 64), angle, 1.0)
                img = cv2.warpAffine(img, M, (128, 128), borderMode=cv2.BORDER_REFLECT)

            if random.random() < 0.5:
                alpha = random.uniform(0.8, 1.2)
                beta = random.uniform(-25, 25)
                img = img.astype(np.float32) * alpha + beta
                img = np.clip(img, 0, 255).astype(np.uint8)

            img = cv2.copyMakeBorder(img, 8, 8, 8, 8, cv2.BORDER_REFLECT)
            x = random.randint(0, 16)
            y = random.randint(0, 16)
            img = img[x : 128 + x, y : 128 + y]

        img = torch.from_numpy(img)
        img = img.permute(2, 0, 1)
        img = img.float() / 255.0

        return img, label


data = []
label = 0
for cls in CLASSES:
    for path in list_images(cls):
        img = cv2.imread(path)
        if img is not None:
            data.append((path, label))
    label = 1


paths = [item[0] for item in data]
labels = [item[1] for item in data]

X_train, X_temp, y_train, y_temp = train_test_split(
    paths,
    labels,
    test_size=0.2,
    random_state=99,
    stratify=labels,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=99,
    stratify=y_temp,
)

train_data = list(zip(X_train, y_train))
val_data = list(zip(X_val, y_val))
test_data = list(zip(X_test, y_test))

train_loader = DataLoader(CatDogDataset(train_data, augment=True), batch_size=64, shuffle=True)
val_loader = DataLoader(CatDogDataset(val_data), batch_size=64, shuffle=False)
test_loader = DataLoader(CatDogDataset(test_data), batch_size=64, shuffle=False)
