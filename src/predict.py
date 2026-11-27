"""Predict the condition shown in one or more images.

Usage:
    python src/predict.py path/to/photo.jpg [more.jpg ...]

Not medical advice: this is a portfolio project trained on a small public dataset.
"""
import argparse

import torch
from PIL import Image

from common import CLASSES, build_model, eval_tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="models/efficientnet_b0_dataset1.pt")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location="cpu")["model"])
    model.eval()

    for path in args.images:
        x = eval_tf(Image.open(path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            p = ((model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)) / 2)[0]
        top = p.topk(min(args.top, len(CLASSES)))
        print(path)
        for score, idx in zip(top.values, top.indices):
            print(f"  {CLASSES[idx]:<11} {score:.1%}")
    print("\nNot medical advice. See a clinician for any skin concern.")


if __name__ == "__main__":
    main()
