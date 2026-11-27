"""Fine-tune an ImageNet-pretrained EfficientNet-B0 on Dataset_1.

Two stages:
  1. Freeze the backbone and train only the new classifier head (warm-up).
  2. Unfreeze everything and fine-tune with a lower learning rate.
The checkpoint with the best validation macro-F1 is saved.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from common import CLASSES, SkinDataset, build_model, eval_tf, read_split, train_tf


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds += logits.argmax(1).tolist()
            targets += y.tolist()
    n = len(targets)
    acc = float(np.mean(np.array(preds) == np.array(targets)))
    f1 = f1_score(targets, preds, average="macro")
    return total_loss / n, acc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Dataset_1")
    ap.add_argument("--split", default="splits/dataset1_split.csv")
    ap.add_argument("--out", default="models/efficientnet_b0_dataset1.pt")
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    train_ds = SkinDataset(read_split(args.split, "train"), args.data, train_tf)
    val_ds = SkinDataset(read_split(args.split, "val"), args.data, eval_tf)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=64)
    print(f"train={len(train_ds)} val={len(val_ds)}")

    # Class-balanced loss: weight each class by inverse frequency
    counts = np.bincount(train_ds.labels, minlength=len(CLASSES))
    weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    print("class weights:", dict(zip(CLASSES, weights.round(decimals=2).tolist())))

    model = build_model(pretrained=True)
    history, best_f1 = [], -1.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def log(stage, epoch, tr, va, t0):
        nonlocal best_f1
        rec = dict(stage=stage, epoch=epoch, train_loss=tr[0], train_acc=tr[1], train_f1=tr[2],
                   val_loss=va[0], val_acc=va[1], val_f1=va[2])
        history.append(rec)
        flag = ""
        if va[2] > best_f1:
            best_f1 = va[2]
            torch.save({"model": model.state_dict(), "classes": CLASSES, "epoch": len(history)}, args.out)
            flag = "  *saved*"
        print(f"[{stage} {epoch:2d}] train loss {tr[0]:.3f} acc {tr[1]:.3f} | "
              f"val loss {va[0]:.3f} acc {va[1]:.3f} f1 {va[2]:.3f} ({time.time() - t0:.0f}s){flag}", flush=True)

    # Stage 1: head only
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.get_classifier().parameters(), lr=1e-3)
    for ep in range(1, args.head_epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_dl, criterion, opt)
        va = run_epoch(model, val_dl, criterion)
        log("head", ep, tr, va, t0)

    # Stage 2: full fine-tune
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_dl, criterion, opt)
        va = run_epoch(model, val_dl, criterion)
        sched.step()
        log("finetune", ep, tr, va, t0)

    Path("results").mkdir(exist_ok=True)
    with open("results/history.json", "w") as fh:
        json.dump(history, fh, indent=1)
    print(f"best val macro-F1: {best_f1:.3f}")


if __name__ == "__main__":
    main()
