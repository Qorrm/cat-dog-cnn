# Experiment log

Rules:
- One row per run. Each row changes **only one thing** compared with the previous row, so its effect can be seen.
- Models are chosen **by validation accuracy and curves only**. The test set was not used until the final evaluation.
- Numbers are copied from the actual runs. Bad runs are kept, not deleted.
- Remarks record what was observed in each run and a possible explanation.

## Fixed settings
- Data: Microsoft Cats and Dogs (PetImages), 25,000 images; 3 unreadable images skipped, leaving 24,997. Train/val/test split = 19,997 / 2,500 / 2,500 (random_state = 99, stratified).
- Input size: 128x128 (direct resize, aspect ratio not preserved).
- GPU (RTX 3060), Adam optimizer, CrossEntropyLoss.

## Custom CNN experiments

| # | Date | Change from previous row | lr | Epochs | Batch | Train acc | Val acc | Remarks |
|---|------|--------------------------|----|--------|-------|-----------|---------|---------|
| A | 26/11 | Baseline: 4 conv blocks (3→32→64→128→256) + FC 16384→128→2, LeakyReLU, no augmentation (seed 99) | 1e-3 | 25 (epoch 16 chosen, best val acc) | 64 | 0.9915 | 0.8940 | Overfitting: very high train accuracy, train–val gap of about 10 points. Lowest val loss at epoch 5 (0.2705), then it rises to 0.7895 at epoch 25 while train loss keeps falling. Val accuracy stays around 0.87–0.89 from epoch 5. Likely cause: not much data for a fairly complex network (4 conv blocks up to 256 filters; the 16384×128 FC layer alone has over 2 million parameters), so it memorizes easily. |
| B | 26/11 | A + augmentation, training set only: horizontal flip (50%), rotation ±15° (50%), brightness/contrast jitter (50%), shift up to 8 px (always) | 1e-3 | 25 (epoch 20 chosen) | 64 | 0.9611 (on augmented images) | 0.9392 | The model learns; final train accuracy of 0.967 is fairly high. Lowest val loss 0.1552 (epoch 14), then flat and noisy, ending at 0.1756, with no sharp rise as in A. Val follows train fairly closely (epoch 25: 0.967 vs 0.939) and is fairly stable with small fluctuations. Augmentation clearly helps: best val accuracy goes from 0.8940 to 0.9392. Only one run, and this measures the whole augmentation set, not each transform. |
| C | 28/11 | B + BatchNorm (BatchNorm2d in the 4 conv blocks, BatchNorm1d in the FC 128 layer) | 1e-3 | 25 (epoch 23 chosen) | 64 | 0.9623 (on augmented images) | 0.9540 | Learns well and faster than B early on (val accuracy at epoch 1: 0.7956 vs 0.6700). Val loss rises at times but not persistently; lowest 0.1256 (epoch 23), final 0.1264 (B's lowest: 0.1552). Val follows train more closely than B (epoch 25: 0.9687 vs 0.9532). Still some noise, most visibly at epoch 20, where val accuracy drops to 0.8968 and recovers the next epoch. 1.5 points above B, which is within the 1–2 point run-to-run variation, with one run each, so it is not conclusive that BatchNorm raises accuracy. The first attempt (BatchNorm in conv layers only) suffered dead ReLUs; see the note below. |
| D | 29/11 | C + Dropout (p = 0.5) in the FC layer, after ReLU | 1e-3 | 25 (epoch 17 chosen) | 64 | 0.9459 (on augmented images, Dropout active) | 0.9524 | Learns, and 25 epochs are enough. Val loss fluctuates more than B and C but is lower than B: lowest 0.1332 (epoch 17), final 0.1384. The train–val gap is small, similar to C (epoch 25: 0.9599 vs 0.9504), but C is more stable. After epoch 10, D's val accuracy drops below 0.91 three times (epochs 13, 20, 24). No accuracy gain from Dropout observed: best val 0.9524 vs 0.9540 for C (a difference of 4 images out of 2,500). One run only. |

**Failed first attempt at C (`histories/dying_relu.csv`):** with BatchNorm only in the 4 conv blocks, train and val accuracy stayed around 0.50 for 10 epochs and the loss was stuck at 0.6931 (= ln 2), so the run was stopped. Inspecting the checkpoint saved after epoch 1 on 64 images showed that all 128 neurons after the FC ReLU output 0 (dead ReLU), and the printed outputs were identical. After adding BatchNorm1d before that ReLU, the model trained normally. The reason the ReLUs died is still a hypothesis and has not been tested.

**Run-to-run variation (setup A):** two earlier 15-epoch runs reached a best val accuracy of 0.8996 (no fixed seed) and 0.8888 (seed 99). Two runs with the same seed 99 also differed by almost 2 points of val accuracy at epoch 5 (0.8696 and 0.8872). Differences of about 1–2 points between experiments are therefore not conclusive.

## Comparison with a pretrained ResNet18
Several things change at once, so this is not part of the one-change-at-a-time series.

| Date | Setup | lr | Epochs | Batch | Train acc | Val acc | Lowest val loss |
|------|-------|----|--------|-------|-----------|---------|-----------------|
| 30/11 | ResNet18 (ImageNet weights); `bn1` and `layer1`–`layer3` frozen (no gradients, BatchNorm in eval mode); `layer4` and a new 2-class `fc` trained | 1e-4 | 10 (epoch 7 chosen) | 64 | 0.9910 (on augmented images) | 0.9728 | 0.0703 (epoch 7) |

- **Different from C:** architecture, initial weights, ImageNet mean/std normalization, lower `lr` (to adjust the pretrained weights gently instead of overwriting them), fewer epochs.
- **Same as C:** data split, 128×128 input, augmentation, batch size 64, Adam, CrossEntropyLoss, seed 99.
- **Remarks:** Good from the start (val accuracy at epoch 1: 0.9644, C: 0.7956). Val accuracy levels off higher than C (0.969–0.973 from epoch 2) but does not reach 98–99%. At epoch 1 train accuracy (0.9462) is below val, then rises to 0.9924 by epoch 10. Late in training, train loss keeps falling while val loss stops improving (0.0703 at epoch 7, 0.0933 at epoch 10), a sign of mild overfitting.
- **How far this goes:** the fine-tuned ResNet18 setup scores 1.9 points higher than C on val (0.9728 vs 0.9540), and all 10 of its epochs are above C's best epoch. Because several things changed together, the contribution of the pretrained weights alone cannot be isolated. ImageNet already contains many dog classes and a few cat classes, which makes this task favorable for pretrained weights. One run per setup.
- Pretrained ResNet18 is usually fed 224×224 images; 128×128 is kept here to use the same input as C.

## Model selection
Fixed before running the test set: **C** (custom model) and **ResNet18** (`checkpoints/best_Resnet18.pt`, epoch 7, for comparison). No model changes after seeing the test results.

- Chosen custom model: **C** (`checkpoints/best_C.pt`, epoch 23).
- Reason: C has the highest val accuracy (0.9540). C and D are too close to separate by accuracy, so the decision rests on the shape of the curves: C is more stable, follows train more closely and is less noisy than D. From epoch 10 to 25, val accuracy changes by 1.40 points per epoch on average for C and 1.73 for D.
- Limit of this choice: B is actually the least noisy run (0.58 points per epoch). C is preferred over B for its higher best val accuracy (0.9540 vs 0.9392) and lower minimum val loss (0.1256 vs 0.1552). The 1.5 point accuracy gap is still within the 1–2 point variation, with one run each.

## Final test results
Run on 01/12/2026 with `evaluate.py`, after the models were fixed. The test set has 2,500 images (1,250 Cat, 1,250 Dog).

| Model | Accuracy | Class | Precision | Recall | F1 |
|-------|----------|-------|-----------|--------|----|
| C (custom) | **0.9444** | Cat | 0.9572 | 0.9304 | 0.9436 |
| | | Dog | 0.9323 | 0.9584 | 0.9452 |
| ResNet18 fine-tuned | **0.9768** | Cat | 0.9853 | 0.9680 | 0.9766 |
| | | Dog | 0.9686 | 0.9856 | 0.9770 |

Confusion matrices (rows = true label, columns = prediction):

| C | pred Cat | pred Dog |
|---|---|---|
| true Cat | 1163 | 87 |
| true Dog | 52 | 1198 |

| ResNet18 | pred Cat | pred Dog |
|---|---|---|
| true Cat | 1210 | 40 |
| true Dog | 18 | 1232 |

- **Cats are mistaken for dogs more often than the reverse:** true in all 4 measurements (C: val 65 vs 50, test 87 vs 52; ResNet18: val 38 vs 30, test 40 vs 18). As a result, Cat precision is always higher than Dog precision and Cat recall is always lower. The guess is that this comes from the dataset, but it is only a hypothesis and has not been tested.
- **Val vs test:** C drops from 0.9540 to 0.9444; ResNet18 rises from 0.9728 to 0.9768. Val was used to pick the epoch and the model, so it can be slightly optimistic; a gap under 1 point on 2,500 images can also be chance. Each setup was trained once.

## Error analysis (ResNet18, test set)
Based on the 12 most confident mistakes (`analyze_errors.py`). This is not a random sample, so it does not show how common each type of error is among all mistakes. Counts were made by eye, and one image can fall into several groups.

1. 11 of the 12 are cats predicted as dogs.
2. Many are hard images: several animals in one photo (5/12, e.g. a group of cats), a small or distant animal, people in the photo, blur, or an angle where the head is not clearly visible (cats and dogs then look quite alike).
3. One image contains both a dog and a cat (`Cat/7920.jpg`): either answer is reasonable, but the label only says Cat. A softmax classifier cannot answer "both"; that needs multi-label classification (one sigmoid per class) or object detection.
4. Not every mistake comes from a hard image: some show a single cat that a person can recognize (6304, 8600, 7057, 6734), yet the model is wrong with about 0.99–1.00 confidence.
5. Test with 2 cat photos from outside the dataset: the one without a visible face was predicted Dog at 93%; the one with a visible face was predicted Cat at 100%. With only 2 photos, this merely suggests that the face matters.

**Hypothesis:** some data has problems, but the model's weakness is mainly due to too little data for hard cases. Not yet tested.
