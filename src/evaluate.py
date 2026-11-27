"""Evaluate the trained model on the held-out test split.

Writes to results/:
  metrics.json               overall and per-class metrics
  classification_report.txt  sklearn report
  confusion_matrix.png       counts and row-normalised percentages
  training_curves.png        loss / macro-F1 per epoch (from history.json)
  test_predictions.csv       every test image with its prediction and confidence
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader

from common import CLASSES, SkinDataset, build_model, eval_tf, read_split


def plot_confusion(cm, path):
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0%}", ha="center", va="center",
                    color="white" if pct[i, j] > 0.55 else "black", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history_path, path):
    if not Path(history_path).exists():
        return
    h = json.load(open(history_path))
    x = range(1, len(h) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(x, [r["train_loss"] for r in h], label="train")
    a1.plot(x, [r["val_loss"] for r in h], label="validation")
    a1.set_title("Loss")
    a2.plot(x, [r["train_f1"] for r in h], label="train")
    a2.plot(x, [r["val_f1"] for r in h], label="validation")
    a2.set_title("Macro F1")
    head = sum(1 for r in h if r["stage"] == "head")
    for a in (a1, a2):
        a.axvline(head + 0.5, color="grey", ls="--", lw=1)
        a.set_xlabel("Epoch (dashed line: backbone unfrozen)")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Dataset_1")
    ap.add_argument("--split", default="splits/dataset1_split.csv")
    ap.add_argument("--model", default="models/efficientnet_b0_dataset1.pt")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    rows = read_split(args.split, "test")
    ds = SkinDataset(rows, args.data, eval_tf)
    dl = DataLoader(ds, batch_size=64)

    model = build_model(pretrained=False)
    ckpt = torch.load(args.model, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()

    probs = []
    with torch.no_grad():
        for x, _ in dl:
            # light test-time augmentation: average the image and its mirror
            p = model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)
            probs.append(p / 2)
    probs = torch.cat(probs).numpy()
    y_true = np.array(ds.labels)
    y_pred = probs.argmax(1)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
    rep_dict = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
    metrics = {
        "test_images": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "per_class": {c: {k: rep_dict[c][k] for k in ("precision", "recall", "f1-score", "support")}
                      for c in CLASSES},
        "confusion_matrix": cm.tolist(),
        "best_epoch": ckpt.get("epoch"),
    }
    print(report)
    print(cm)

    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
    (out / "classification_report.txt").write_text(report)
    plot_confusion(cm, out / "confusion_matrix.png")
    plot_history(out / "history.json", out / "training_curves.png")
    with open(out / "test_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "true", "pred", "confidence"] + [f"p_{c}" for c in CLASSES])
        for r, t, p, pr in zip(rows, y_true, y_pred, probs):
            w.writerow([r["path"], CLASSES[t], CLASSES[p], f"{pr[p]:.3f}"] + [f"{v:.3f}" for v in pr])


if __name__ == "__main__":
    main()
