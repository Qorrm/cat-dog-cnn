# Cat vs Dog Classification with PyTorch

Image classification of **cats and dogs**: a small CNN **designed and trained from scratch**, improved one change at a time, then compared with a **fine-tuned ResNet18**. Includes a small Gradio demo.

| Model | Val accuracy | Test accuracy |
|-------|--------------|---------------|
| Custom CNN (run C) | 0.9540 | **0.9444** |
| ResNet18, fine-tuned | 0.9728 | **0.9768** |

Models were selected on the validation set and fixed before the test set was evaluated. Each configuration was trained once. The full log is in [experiments.md](experiments.md).

## Dataset
- Microsoft Cats and Dogs (`PetImages`), downloaded from a copy on Kaggle. Original source: [Kaggle Cats and Dogs Dataset, Microsoft Download Center](https://www.microsoft.com/en-us/download/details.aspx?id=54765).
- 25,000 images in two balanced classes (`Cat`, `Dog`). 3 files cannot be read by OpenCV and are skipped.
- Stratified split with `random_state=99`: 19,997 train / 2,500 validation / 2,500 test.
- The data is not included in this repository. Extract it so that the folders are `data/PetImages/Cat` and `data/PetImages/Dog`.

## Project structure
| File | Purpose |
|------|---------|
| `explore.py` | Look at the data, find unreadable images |
| `dataset.py` | Data split, `Dataset`, augmentation, `DataLoader`s |
| `checkaug.py` | Preview augmented versions of one image |
| `model.py` | Custom CNN |
| `resnet_model.py` | ResNet18 setup for fine-tuning |
| `train.py` | Train the custom CNN |
| `train_resnet.py` | Fine-tune ResNet18 |
| `evaluate.py` | Confusion matrix, accuracy, precision, recall, F1 |
| `analyze_errors.py` | Plot the most confident mistakes on the test set |
| `app.py` | Gradio demo |
| `histories/` | Per-epoch loss and accuracy of every run |
| `images/` | Training curves |

## Models

### Custom CNN (run C)
Four blocks of `Conv 3x3 → BatchNorm → LeakyReLU(0.1) → MaxPool 2` with 32, 64, 128 and 256 filters, followed by `Flatten → Linear 128 → BatchNorm → ReLU → Linear 2`.

Shapes are written as channels × height × width. Activation layers have no parameters and do not change the shape, so they are not listed.

| Layer | Output | Parameter calculation | Parameters |
|-------|--------|-----------------------|------------|
| Input | 3 × 128 × 128 | | 0 |
| Conv1 (3→32, k=3, p=1) | 32 × 128 × 128 | (3×3×3 + 1) × 32 | 896 |
| BatchNorm2d | 32 × 128 × 128 | 2 × 32 | 64 |
| MaxPool 2 | 32 × 64 × 64 | | 0 |
| Conv2 (32→64, k=3, p=1) | 64 × 64 × 64 | (3×3×32 + 1) × 64 | 18,496 |
| BatchNorm2d | 64 × 64 × 64 | 2 × 64 | 128 |
| MaxPool 2 | 64 × 32 × 32 | | 0 |
| Conv3 (64→128, k=3, p=1) | 128 × 32 × 32 | (3×3×64 + 1) × 128 | 73,856 |
| BatchNorm2d | 128 × 32 × 32 | 2 × 128 | 256 |
| MaxPool 2 | 128 × 16 × 16 | | 0 |
| Conv4 (128→256, k=3, p=1) | 256 × 16 × 16 | (3×3×128 + 1) × 256 | 295,168 |
| BatchNorm2d | 256 × 16 × 16 | 2 × 256 | 512 |
| MaxPool 2 | 256 × 8 × 8 | | 0 |
| Flatten | 16,384 | 256 × 8 × 8 = 16,384 values | 0 |
| Linear1 (→128) | 128 | (16,384 + 1) × 128 | 2,097,280 |
| BatchNorm1d | 128 | 2 × 128 | 256 |
| Linear2 (128→2) | 2 | (128 + 1) × 2 | 258 |
| **Total** | | | **2,487,170** |

For BatchNorm, only the learnable scale and shift are counted; the running mean and variance are not parameters.

### ResNet18
ImageNet weights from torchvision. `bn1` and `layer1`–`layer3` are frozen (no gradients, BatchNorm kept in eval mode). `layer4` and a new 2-class `fc` layer are trained: 8,394,754 of 11,177,538 parameters. ImageNet mean/std normalization is built into the model.

### Training settings
| | Custom CNN | ResNet18 |
|---|---|---|
| Input | 128 × 128 | 128 × 128 |
| Loss / optimizer | CrossEntropyLoss / Adam | CrossEntropyLoss / Adam |
| Learning rate | 1e-3 | 1e-4 |
| Epochs | 25 | 10 |
| Batch size | 64 | 64 |
| Seed | 99 | 99 |

The checkpoint with the best validation accuracy is saved.

**Augmentation** (training set only): horizontal flip (p=0.5), rotation ±15° (p=0.5), brightness/contrast jitter (p=0.5), random shift of up to 8 px (always).

## Results

### One change at a time (validation set)
| Run | Change | Best val acc | Lowest val loss |
|-----|--------|--------------|-----------------|
| A | Baseline, no augmentation | 0.8940 | 0.2705 |
| B | A + augmentation | 0.9392 | 0.1552 |
| C | B + BatchNorm | 0.9540 | 0.1256 |
| D | C + Dropout 0.5 in the FC layer | 0.9524 | 0.1332 |

![Training curves of runs A to D](images/curves_A-D.png)

- **Augmentation had the clearest effect:** the baseline overfits strongly, and augmentation raises the best validation accuracy by about 4.5 points.
- The differences between B, C and D (about 1.5 points or less) are within the 1–2 point variation observed between runs, so they are not conclusive.
- **Dead ReLU:** with BatchNorm only in the convolution layers, training stayed at 50% accuracy (loss = ln 2) because every neuron after the fully connected ReLU output zero. Adding BatchNorm before that ReLU fixed it.

### Custom CNN vs ResNet18
![Training curves of run C and ResNet18](images/curves_C_vs_resnet18.png)

ResNet18 differs from the custom CNN in several ways at once (architecture, pretrained weights, normalization, learning rate, number of epochs), so the gain cannot be attributed to pretraining alone.

### Test set (2,500 images)
| Model | Accuracy | Class | Precision | Recall | F1 |
|-------|----------|-------|-----------|--------|----|
| Custom CNN | 0.9444 | Cat | 0.9572 | 0.9304 | 0.9436 |
| | | Dog | 0.9323 | 0.9584 | 0.9452 |
| ResNet18 | 0.9768 | Cat | 0.9853 | 0.9680 | 0.9766 |
| | | Dog | 0.9686 | 0.9856 | 0.9770 |

Confusion matrices (rows = true label, columns = prediction):

| Custom CNN | pred Cat | pred Dog |
|---|---|---|
| true Cat | 1163 | 87 |
| true Dog | 52 | 1198 |

| ResNet18 | pred Cat | pred Dog |
|---|---|---|
| true Cat | 1210 | 40 |
| true Dog | 18 | 1232 |

Both models mistake cats for dogs more often than the reverse, on both validation and test sets.

## Error analysis
From the 12 most confident ResNet18 mistakes on the test set (not a random sample):
- 11 of the 12 are cats predicted as dogs.
- Many are hard images: several animals in one photo, a small or distant animal, people in the photo, blur, or an unclear viewing angle.
- At least one image contains both a dog and a cat but has a single label.
- Some are clear photos of a single cat that the model still gets wrong with very high confidence.

Some of these images are named in [experiments.md](experiments.md). Run `analyze_errors.py` to reproduce the image grid.

## Limitations
- The model labels the **whole image**. It cannot locate animals, and it cannot answer "both".
- It only knows two classes: any other image is still labeled Cat or Dog.
- Images are resized directly to 128 × 128, which distorts non-square photos.
- One training run per configuration.

## Possible improvements
- Multi-label output (one sigmoid per class) or object detection for photos with several animals. Both need matching labels.
- Keep the aspect ratio (resize and crop) and try a 224 × 224 input.
- Repeat each experiment with several seeds.
- Train ResNet18 from random weights to measure the effect of pretraining.
- Faster data loading (`num_workers`).

## How to run
Developed with Python 3.13 on Windows with an NVIDIA RTX 3060.

```bash
pip install -r requirements.txt
```
For GPU support, install PyTorch from the CUDA index first:
```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```
The first use of ResNet18 downloads the ImageNet weights, so it needs an internet connection. Scripts that import `dataset.py` first scan all images, which takes about a minute.

```bash
python explore.py          # look at the data
python train.py            # train the custom CNN
python train_resnet.py     # fine-tune ResNet18
python evaluate.py         # set MODEL_NAME and SPLIT at the top of the file
python analyze_errors.py   # set MODEL_NAME at the top of the file
python app.py              # web demo
```

Trained checkpoints are **not included** in the repository. Training creates them in `checkpoints/`. `app.py` needs `checkpoints/best_Resnet18.pt`.

`train.py` overwrites the history and checkpoint of the run named in `RUN_NAME`. To reproduce a specific run, set:

| Run | `RUN_NAME` | Model in `train.py` | `augment` for `train_loader` in `dataset.py` |
|-----|-----------|---------------------|-----------------------------------------------|
| A | `"A"` | `SimpleCNN()` | `False` |
| B | `"B"` | `SimpleCNN()` | `True` |
| C | `"C"` | `SimpleCNN(use_bn=True)` | `True` |
| D | `"D"` | `SimpleCNN(use_bn=True, use_drop=True)` | `True` |

Results can differ slightly between runs, even with the same seed.
