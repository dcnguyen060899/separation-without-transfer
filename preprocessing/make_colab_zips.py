#!/usr/bin/env python3
"""Pack the preprocessed data into the zip files the Colab notebooks unpack from Google Drive.

Run after data_preprocessing.ipynb and make_split.py. Upload the zips to the Drive folder named
by the `DRIVE` variable in each Colab notebook's configuration cell (change it to your own).

    zip                         unpacked by                                   contains
    vindr_images_colab.zip      frozen / fine-tune notebooks                  vindr_merged_images/<study_id>.png
    vindr_reports_splits.zip    frozen / fine-tune notebooks                  vindr_reports/<study_id>.json + the two split files
    vindr_singleview_png.zip    Mammo-CLIP cells only                         images_png/<study_id>/<image_id>.png  (native 912x1520)
    vindr_colab_seed42.zip      report_generation/generation_colab.ipynb      vindr_colab/{images/ (test only), reports/, test_ids.txt}
    rag_cache_vindr.zip         report_generation/generation_colab.ipynb      rag_cache/vindr/<study_id>.json  (needs precompute_rag.py first)

    python preprocessing/make_colab_zips.py --data-dir data --out-dir colab_zips
    python preprocessing/make_colab_zips.py --data-dir data --out-dir colab_zips --only reports_splits colab_seed42

These zips contain VinDr-Mammo data. Keep them in your own Drive; never publish them.
"""
import argparse, zipfile
from pathlib import Path


def pack(out: Path, entries, stored=False):
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED) as zf:
        for src, arc in entries:
            zf.write(src, arc); n += 1
    print(f"{out.name}: {n:,} files, {out.stat().st_size / 1e6:,.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, default=Path("colab_zips"))
    ap.add_argument("--only", nargs="*", choices=["images", "reports_splits", "singleview", "colab_seed42", "rag_cache"])
    a = ap.parse_args(); proc = a.data_dir / "processed"; a.out_dir.mkdir(parents=True, exist_ok=True)
    want = set(a.only or ["images", "reports_splits", "singleview", "colab_seed42", "rag_cache"])
    merged, reports = sorted((proc / "vindr_merged_images").glob("*.png")), sorted((proc / "vindr_reports").glob("*.json"))
    splits = [proc / "vindr_train_ids_seed42.txt", proc / "vindr_test_ids_seed42.txt"]

    if "images" in want:            # PNGs are already compressed: store, do not deflate
        pack(a.out_dir / "vindr_images_colab.zip", [(p, f"vindr_merged_images/{p.name}") for p in merged], stored=True)
    if "reports_splits" in want:
        pack(a.out_dir / "vindr_reports_splits.zip", [(p, f"vindr_reports/{p.name}") for p in reports] + [(s, s.name) for s in splits])
    if "singleview" in want:
        views = sorted((a.data_dir / "images_png").glob("*/*.png"))
        pack(a.out_dir / "vindr_singleview_png.zip", [(p, f"images_png/{p.parent.name}/{p.name}") for p in views], stored=True)
    if "colab_seed42" in want:
        test_ids = splits[1].read_text().split(); by_id = {p.stem: p for p in merged}
        ids_file = a.out_dir / "_test_ids.txt"; ids_file.write_text("\n".join(test_ids) + "\n")
        pack(a.out_dir / "vindr_colab_seed42.zip", [(ids_file, "vindr_colab/test_ids.txt")] + [(by_id[s], f"vindr_colab/images/{s}.png") for s in test_ids]
             + [(p, f"vindr_colab/reports/{p.name}") for p in reports])
        ids_file.unlink()
    if "rag_cache" in want:
        cache = sorted((proc / "rag_cache" / "vindr").glob("*.json"))
        if cache: pack(a.out_dir / "rag_cache_vindr.zip", [(p, f"rag_cache/vindr/{p.name}") for p in cache])
        else: print("rag_cache_vindr.zip: skipped -- run retrieval_index_and_cache/precompute_rag.py first")


if __name__ == "__main__":
    main()
