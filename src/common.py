"""Shared pieces: dataset, transforms, model construction."""
import csv
from pathlib import Path

import timm
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["Chickenpox", "Measles", "Monkeypox", "Normal"]
IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# ImageNet weights for EfficientNet-B0 from the timm GitHub release
# (used directly so no Hugging Face account or download is needed).
PRETRAINED_URL = ("https://github.com/huggingface/pytorch-image-models/releases/"
                  "download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth")

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.2, 0.2, 0.15, 0.03),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def read_split(csv_path, split):
    with open(csv_path) as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


class SkinDataset(Dataset):
    """Loads images from the split CSV. Images are cached in memory (the set is small)."""

    def __init__(self, rows, data_root, transform):
        self.transform = transform
        self.paths = [str(Path(data_root) / r["path"]) for r in rows]
        self.labels = [CLASSES.index(r["label"]) for r in rows]
        self.images = [Image.open(p).convert("RGB") for p in self.paths]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def build_model(pretrained=True, drop_rate=0.3):
    model = timm.create_model("efficientnet_b0", pretrained=False, drop_rate=drop_rate)
    if pretrained:
        state = torch.hub.load_state_dict_from_url(PRETRAINED_URL, map_location="cpu", progress=False)
        model.load_state_dict(state)
    model.reset_classifier(len(CLASSES))
    return model
