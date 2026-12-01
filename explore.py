import os
import random
import cv2
import matplotlib.pyplot as plt

DATA_DIR = "data/PetImages"
CLASSES = ["Cat", "Dog"]


def list_images(cls):
    folder = os.path.join(DATA_DIR, cls)
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".jpg")]


for cls in CLASSES:
    print(f"{cls}: {len(list_images(cls))}")


random.seed(0)
samples = []
for cls in CLASSES:
    samples += [(p, cls) for p in random.sample(list_images(cls), 8)]
random.shuffle(samples)

fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for ax, (path, label) in zip(axes.flat, samples):
    img = cv2.imread(path)
    if img is not None:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(label)
    ax.axis("off")
plt.tight_layout()
plt.savefig("grid.png")
plt.show()

bad = []
for cls in CLASSES:
    for path in list_images(cls):
        if cv2.imread(path) is None:
            bad.append(path)

print(f"Unreadable images: {len(bad)}")

for p in bad:
    print(p)
