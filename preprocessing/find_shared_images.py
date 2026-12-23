#!/usr/bin/env python3
"""Find studies that share image files, and say which pairs straddle the train/test split.

Input : the single-view PNG folder, <images-dir>/<study_id>/<image_id>.png, and the two
        split files written by make_split.py.
Output: one line per pair of studies that share at least one byte-identical image file,
        and, with --figure-dir, one picture per test/train pair.

VinDr-Mammo does not release patient identifiers, so the split is by study. A few studies
were entered twice under different study and image ids; hashing the files finds them.
With the 5,000 studies of the release this prints 12 test/train pairs (11 share all four
views, 1 shares three), 1 test/test pair and 33 train/train pairs (31 share all four views,
2 share two). The paper's Limitations section reports the 12 test studies and the 31 exact
train/train pairs; paper_numbers/reproduce_paper_numbers.ipynb re-scores the paper without
the 12 and reports what the 31 change (train-P@1, and how many were seen twice during
fine-tuning). It finds both sets from the released embeddings, so it does not need the images.

How it decides. A hash is a fingerprint of a file's bytes: identical bytes give an identical
hash, and one changed pixel gives a different one. Every PNG is hashed, and any hash that
appears under two study ids is an image the two studies share. A study has four views, so a
pair can share one to four of them.

How to read a picture (--figure-dir). Top row: the four views of the test study. Middle row:
the training study's views, each placed under the test view it matches. Bottom row: the
absolute pixel difference of the two images above it, black where the pixels are equal.
  - Exact copy (11 pairs): all four bottom panels are black and say "max difference 0". The
    same four images sit under two study ids and eight different image ids, which is why a
    split by study id put one copy in training and the other in test.
  - Shares three views (1 pair): three bottom panels are black. The fourth shows a faint
    outline, because those two files are different images (89% of their pixels differ,
    correlation 0.98), so the pair is not an exact copy and its embedding cosine is below 1.

The pictures contain VinDr-Mammo images. Keep them on your machine: the data licence does not
allow sharing them, and this repository's .gitignore refuses every *.png for that reason.

Hashing finds identical files only. The same patient at another visit has different
pixels and cannot be found this way.

    python preprocessing/find_shared_images.py --images-dir data/images_png --splits-dir data/processed
    python preprocessing/find_shared_images.py --images-dir data/images_png --splits-dir data/processed --figure-dir shared_image_figures
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def shared_pairs(images_dir: Path, workers: int = 8):
    """{(study_a, study_b): number of byte-identical image files the two studies share}"""
    files = sorted(p for p in images_dir.glob("*/*.png") if p.is_file())
    with ThreadPoolExecutor(workers) as ex:
        hashes = list(ex.map(file_hash, files))
    studies_by_hash = defaultdict(set)
    for p, h in zip(files, hashes):
        studies_by_hash[h].add(p.parent.name)
    pairs = Counter()
    for studies in studies_by_hash.values():
        for a, b in combinations(sorted(studies), 2):
            pairs[(a, b)] += 1
    return pairs, len(files)


def read_ids(path: Path):
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def draw_pair(images_dir: Path, test_id: str, train_id: str, out_path: Path):
    """Test views, the matching training views, and their pixel difference. Returns a line per view that differs."""
    import numpy as np
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def views(study):
        out = []
        for p in sorted((images_dir / study).glob("*.png")):
            a = np.asarray(Image.open(p))
            out.append((p.stem, hashlib.sha256(a.tobytes()).hexdigest(), a))
        return out

    te, tr = views(test_id), views(train_id)
    by_hash = {h: (name, a) for name, h, a in tr}
    test_hashes = {h for _, h, _ in te}
    unmatched = [(name, a) for name, h, a in tr if h not in test_hashes]   # training views no test view equals

    fig, ax = plt.subplots(3, len(te), figsize=(2.8 * len(te), 13.5), squeeze=False)
    notes = []
    for k, (name, h, a) in enumerate(te):
        other_name, b = by_hash[h] if h in by_hash else unmatched.pop(0)
        same_shape = a.shape == b.shape
        d = np.abs(a.astype(np.int64) - b.astype(np.int64)) if same_shape else np.full(a.shape, 255)
        ax[0, k].imshow(a, cmap="gray"); ax[0, k].set_title(f"test image {name[:8]}", fontsize=9)
        ax[1, k].imshow(b, cmap="gray"); ax[1, k].set_title(f"training image {other_name[:8]}", fontsize=9)
        ax[2, k].imshow(d, cmap="magma", vmin=0, vmax=max(1, int(d.max())))
        ax[2, k].set_title(f"max difference {int(d.max())}\n{'identical pixels' if d.max() == 0 else 'different image'}", fontsize=9)
        if d.max() > 0 and same_shape:
            r = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            notes.append(f"view {k + 1}: {100 * (d > 0).mean():.1f}% of pixels differ, mean difference {d.mean():.2f}, "
                         f"max {int(d.max())}, correlation {r:.2f}")
    for x in ax.ravel():
        x.axis("off")
    fig.suptitle(f"test study {test_id[:8]} (top), training study {train_id[:8]} (middle), pixel difference (bottom)", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=80)
    plt.close(fig)
    return notes


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None, help="optional TSV of every pair")
    ap.add_argument("--figure-dir", type=Path, default=None,
                    help="optional folder for one picture per test/train pair (contains VinDr-Mammo images: do not share)")
    a = ap.parse_args()

    train = read_ids(a.splits_dir / f"vindr_train_ids_seed{a.seed}.txt")
    test = read_ids(a.splits_dir / f"vindr_test_ids_seed{a.seed}.txt")
    side = lambda s: "test" if s in test else ("train" if s in train else "unused")

    pairs, n_files = shared_pairs(a.images_dir)
    if n_files == 0:
        raise SystemExit(f"no PNG files found under {a.images_dir}/<study_id>/ -- check --images-dir")
    rows = []
    for (s1, s2), n in pairs.items():
        (k1, s1), (k2, s2) = sorted([(side(s1), s1), (side(s2), s2)])   # test before train
        rows.append((f"{k1}/{k2}", n, s1, s2))
    rows.sort(key=lambda r: (r[0] != "test/train", r[0], -r[1], r[2]))

    print(f"{n_files:,} image files hashed; {len(rows)} pairs of studies share at least one file\n")
    print(f"{'split':<12}{'shared views':<14}{'study':<34}study")
    for kind, n, s1, s2 in rows:
        print(f"{kind:<12}{n:<14}{s1:<34}{s2}")
    print()
    for (kind, n), count in sorted(Counter((r[0], r[1]) for r in rows).items()):
        print(f"{kind:<12}{n} shared views: {count} pairs")
    leaked = sorted({r[2] for r in rows if r[0] == "test/train"})
    print(f"\ntest studies that share image files with a training study: {len(leaked)}")

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("split\tshared_views\tstudy_a\tstudy_b\n" + "".join(f"{k}\t{n}\t{s1}\t{s2}\n" for k, n, s1, s2 in rows),
                         encoding="utf-8")

    if a.figure_dir:
        print(f"\npictures of the test/train pairs -> {a.figure_dir}  (VinDr-Mammo images: do not share)")
        for kind, n, s1, s2 in rows:
            if kind != "test/train":
                continue
            name = f"{'exact_copy' if n == 4 else f'shares_{n}_views'}_{s1[:8]}.png"
            notes = draw_pair(a.images_dir, s1, s2, a.figure_dir / name)
            print(f"  {name}" + ("".join(f"\n      {t}" for t in notes) if notes else "      all views identical, max difference 0"))
