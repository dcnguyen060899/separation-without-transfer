#!/usr/bin/env python3
"""Write the study-level 80:20 train/test split used throughout the paper.

Input : the folder of per-study composite images written by the preprocessing step
        (one image per study, named <study_id>.png).
Output: vindr_train_ids_seed42.txt and vindr_test_ids_seed42.txt, one study id per line.

The studies are listed in sorted order, shuffled with a fixed seed, and the first 80%
become the training set. With the 4,999 VinDr-Mammo studies this gives 3,999 / 1,000.
The split is by study and is not stratified. VinDr-Mammo does not release patient
identifiers, so a patient-level split is not possible.

    python preprocessing/make_split.py --images-dir data/processed/vindr_merged_images --out-dir data/processed
"""
import argparse
import random
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def make_split(images_dir: Path, train_ratio: float = 0.8, seed: int = 42):
    images = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    random.Random(seed).shuffle(images)
    n_train = int(len(images) * train_ratio)
    return [p.stem for p in images[:n_train]], [p.stem for p in images[n_train:]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    train, test = make_split(a.images_dir, a.train_ratio, a.seed)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"vindr_train_ids_seed{a.seed}.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (a.out_dir / f"vindr_test_ids_seed{a.seed}.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
    print(f"{len(train):,} train / {len(test):,} test  ->  {a.out_dir}")
