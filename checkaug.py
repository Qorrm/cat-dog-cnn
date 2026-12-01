import matplotlib.pyplot as plt
from dataset import CatDogDataset, train_data

ds = CatDogDataset(train_data[:1], augment=True)

fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for ax in axes.flat:
    img, label = ds[0]
    ax.imshow(img.permute(1, 2, 0))
    ax.axis("off")
plt.tight_layout()
plt.show()
