"""Create a leak-free train/val/test split for Dataset_1.

The Kaggle dataset contains exact duplicates and near-duplicates (resized or
flipped copies of the same photo). If one copy lands in train and another in
test, test accuracy is inflated. We group images by a perceptual hash
(dHash of the image and its mirror) and keep every group inside one split.

The original image files are never modified; we only write a CSV of paths.
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

CLASSES = ["Chickenpox", "Measles", "Monkeypox", "Normal"]


def dhash(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.tobytes())
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Dataset_1")
    ap.add_argument("--out", default="splits/dataset1_split.csv")
    ap.add_argument("--threshold", type=int, default=6, help="max dHash Hamming distance for near-duplicates")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.data)
    items = []  # (relative path, label)
    for label in CLASSES:
        for f in sorted((root / label).iterdir()):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                items.append((f, label))

    hashes = []
    for f, _ in items:
        img = Image.open(f)
        hashes.append((dhash(img), dhash(ImageOps.mirror(img))))

    uf = UnionFind(len(items))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][1] != items[j][1]:
                continue
            hi, hj = hashes[i], hashes[j]
            if min(hamming(hi[0], hj[0]), hamming(hi[0], hj[1])) <= args.threshold:
                uf.union(i, j)

    groups = defaultdict(list)
    for i in range(len(items)):
        groups[uf.find(i)].append(i)
    n_dup_groups = sum(1 for g in groups.values() if len(g) > 1)
    n_dup_imgs = sum(len(g) for g in groups.values() if len(g) > 1)
    print(f"{len(items)} images, {len(groups)} unique groups, "
          f"{n_dup_groups} near-duplicate groups covering {n_dup_imgs} images")

    # Stratified group split: 70 / 15 / 15 per class
    rng = random.Random(args.seed)
    split_of = {}
    for label in CLASSES:
        gs = [g for g in groups.values() if items[g[0]][1] == label]
        rng.shuffle(gs)
        total = sum(len(g) for g in gs)
        count = 0
        for g in gs:
            frac = count / total
            s = "train" if frac < 0.70 else ("val" if frac < 0.85 else "test")
            for i in g:
                split_of[i] = s
            count += len(g)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "split", "group"])
        for i, (f, label) in enumerate(items):
            w.writerow([f.relative_to(root).as_posix(), label, split_of[i], uf.find(i)])

    for s in ["train", "val", "test"]:
        counts = {c: sum(1 for i, (_, l) in enumerate(items) if l == c and split_of[i] == s) for c in CLASSES}
        print(s, counts)


if __name__ == "__main__":
    main()
