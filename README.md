# Skin Disease Image Classifier

Fine-tuning an ImageNet-pretrained **EfficientNet-B0** to tell apart photos of
**chickenpox, measles, monkeypox and normal skin**, using `Dataset_1` of the
[Infectious Skin Disease Dataset](https://www.kaggle.com/datasets/gupiii/infectious-skin-disease-dataset) on Kaggle.

> **Not medical advice.** This is a portfolio project trained on a few hundred
> public images. It must not be used to diagnose anyone.

## Results

Evaluated on a held-out test set of 98 images that the model never saw during
training or model selection.

| Metric | Score |
|---|---|
| Accuracy | **92.9%** |
| Balanced accuracy | 94.2% |
| Macro F1 | 0.924 |

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Chickenpox | 0.778 | 0.933 | 0.848 | 15 |
| Measles | 0.923 | 1.000 | 0.960 | 12 |
| Monkeypox | 0.946 | 0.897 | 0.921 | 39 |
| Normal | 1.000 | 0.938 | 0.968 | 32 |

![Confusion matrix](results/confusion_matrix.png)

**What gets mixed up.** The main error is monkeypox predicted as chickenpox
(4 of 39 monkeypox images). That is the pairing you would expect: both show
raised vesicular or pustular lesions, and they are hard to separate clinically
from a single photo too. Measles, which looks like a flat red rash, was never
confused with the pox diseases. Every misclassified test image is listed with
its probabilities in [`results/test_predictions.csv`](results/test_predictions.csv).

![Training curves](results/training_curves.png)

Validation F1 levels off around 0.90 to 0.92 after roughly eight epochs while
training F1 keeps rising toward 1.0, so the model is starting to overfit. The
checkpoint with the best validation macro-F1 (epoch 7 overall) is the one kept.

## Approach

1. **Leak-free split** ([`src/prepare_split.py`](src/prepare_split.py)).
   The raw dataset contains exact and near-duplicate photos (resized or mirrored
   copies). A perceptual hash (dHash of each image and its mirror image) groups
   them, finding 24 duplicate groups covering 51 of the 659 images. Each group is
   kept inside a single split, so no copy of a test photo appears in training.
   The split is stratified 70 / 15 / 15 by class and saved to
   [`splits/dataset1_split.csv`](splits/dataset1_split.csv).
2. **Transfer learning** ([`src/train.py`](src/train.py)).
   EfficientNet-B0 with ImageNet weights. Three epochs training only the new
   classification head, then 20 epochs fine-tuning the whole network with AdamW
   and a cosine learning-rate schedule.
3. **Small, imbalanced data.** Monkeypox has 264 images and measles only 80, so
   the loss is weighted by inverse class frequency, with label smoothing of 0.1.
   Augmentation uses random crops, horizontal and vertical flips, rotation and
   colour jitter.
4. **Evaluation** ([`src/evaluate.py`](src/evaluate.py)).
   Test-time augmentation averages predictions for each image and its mirror.
   Outputs the classification report, confusion matrix, training curves and
   per-image predictions to [`results/`](results).

| Split | Chickenpox | Measles | Monkeypox | Normal | Total |
|---|---|---|---|---|---|
| Train | 70 | 56 | 185 | 151 | 462 |
| Validation | 15 | 12 | 40 | 32 | 99 |
| Test | 15 | 12 | 39 | 32 | 98 |

## Limitations

- **Small test set.** With 98 test images, one extra mistake moves accuracy by
  about one point, and the 95% confidence interval on accuracy is roughly ±5
  points. Cross-validation or the larger combined dataset would give a tighter
  estimate.
- **Single source.** All images come from one Kaggle collection, resized to
  256×256. Accuracy on phone photos taken in different lighting, at different
  distances, or on a wider range of skin tones is unknown and likely lower.
- **No explainability yet.** The model could be partly relying on background or
  cropping cues. Grad-CAM heatmaps would show where it looks and are a natural
  next step.

## Run it yourself

Requires Python 3.10+. Runs on a CPU; training takes about 10 minutes.

```bash
git clone https://github.com/HAnnabathula23/disease_classification.git
cd disease_classification
pip install -r requirements.txt
```

Download the dataset from Kaggle and place the `Dataset_1` folder at
`data/Dataset_1/` (with subfolders `Chickenpox`, `Measles`, `Monkeypox`, `Normal`).
The image files are only read, never modified.

```bash
python src/prepare_split.py      # optional: regenerates splits/dataset1_split.csv
python src/train.py              # writes models/efficientnet_b0_dataset1.pt
python src/evaluate.py           # writes metrics and plots to results/
```

The trained model is included in `models/`, so you can predict without training:

```bash
python src/predict.py path/to/photo.jpg
```

## Project structure

```
src/
  common.py          dataset, transforms, model builder
  prepare_split.py   duplicate-aware stratified split
  train.py           two-stage fine-tuning
  evaluate.py        test metrics, confusion matrix, curves
  predict.py         top-3 predictions for new images
splits/              the exact train/val/test split used
models/              trained EfficientNet-B0 weights (16 MB)
results/             metrics.json, report, plots, per-image predictions, training log
```

## Data

Infectious Skin Disease Dataset by gupiii on Kaggle. The images are not
redistributed in this repository; please download them from Kaggle and follow
its licence.
