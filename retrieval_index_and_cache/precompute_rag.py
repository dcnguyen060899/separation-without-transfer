#!/usr/bin/env python3
"""
precompute_rag.py
-----------------
Pre-computes RAG retrieval results for all VinDr test images so that
Colab can use the cached JSON files without needing ChromaDB or OpenCLIP.

Embedding and retrieval logic mirrors try_build_rag_block() in MammoWise.py
exactly (no L2 normalization, cosine distance, top-5 results).

Run from any location:
    python /path/to/precompute_rag.py

Or from the script directory:
    cd retrieval_index_and_cache
    python precompute_rag.py
"""

import json
from pathlib import Path

import chromadb
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths, relative to the repository root
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1]   # the repository root; this file lives in <repo>/retrieval_index_and_cache/
CHROMA_ROOT   = BASE / "data/chroma_vindr"
IMG_DIR       = BASE / "data/processed/vindr_merged_images"
TEST_IDS_FILE = BASE / "data/processed/vindr_test_ids_seed42.txt"
OUT_DIR       = BASE / "data/processed/rag_cache/vindr"
COLLECTION    = "vindr_train_db"
K             = 5  # matches RAG_TOP_K in MammoWise/config.py line 254


# ---------------------------------------------------------------------------
# Embedding helper — mirrors try_build_rag_block() in MammoWise.py lines 206-209
# No L2 normalisation applied (matches original exactly)
# ---------------------------------------------------------------------------
@torch.no_grad()
def embed_image(model, preprocess, device: str, image_path: Path) -> list:
    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    emb = model.encode_image(x).float().cpu().numpy().flatten().tolist()
    return emb


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # 1. Device
    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Device: {device}")

    # 2. Load OpenCLIP ONCE — same model/weights as populate_db.py line 173
    print("Loading OpenCLIP ViT-B-32-quickgelu (pretrained=openai)...")
    model, preprocess, _ = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu",
        pretrained="openai",
    )
    model = model.to(device).eval()
    print("OpenCLIP loaded.")

    # 3. Open ChromaDB PersistentClient ONCE
    if not CHROMA_ROOT.exists():
        raise FileNotFoundError(
            f"ChromaDB not found at {CHROMA_ROOT}. Run populate_db.py first."
        )
    print(f"Opening ChromaDB at: {CHROMA_ROOT}")
    client = chromadb.PersistentClient(path=str(CHROMA_ROOT))
    col = client.get_collection(name=COLLECTION)
    print(f"Collection '{COLLECTION}' — {col.count()} indexed items.")

    # 4. Read test IDs
    if not TEST_IDS_FILE.exists():
        raise FileNotFoundError(f"Test IDs file not found: {TEST_IDS_FILE}")
    test_ids = set(
        line.strip()
        for line in TEST_IDS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    print(f"Test IDs loaded: {len(test_ids)}")

    # 5. Collect test image paths
    all_images = sorted(
        p for p in IMG_DIR.glob("*.png") if p.stem in test_ids
    )
    print(f"Test images found: {len(all_images)}")
    if not all_images:
        raise RuntimeError("No test images matched test_ids. Check IMG_DIR and TEST_IDS_FILE.")

    # 6. Create output directory
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Cache output: {OUT_DIR}\n")

    # 7. Main loop
    processed = skipped = 0
    for img_path in tqdm(all_images, desc="Precomputing RAG", unit="img"):
        out_path = OUT_DIR / f"{img_path.stem}.json"
        if out_path.exists():
            skipped += 1
            continue

        emb = embed_image(model, preprocess, device, img_path)

        # Query Chroma — include list matches try_build_rag_block line 214
        res = col.query(
            query_embeddings=[emb],
            n_results=min(K, col.count()),  # guard for sparse index
            include=["metadatas", "uris", "distances"],  # ids always returned by default
        )

        ids_      = (res.get("ids")       or [[]])[0]
        uris      = (res.get("uris")      or [[]])[0]
        dists     = (res.get("distances") or [[]])[0]
        metadatas = (res.get("metadatas") or [[]])[0]

        # Store raw metadata — normalization happens at Colab prompt-build time
        retrieved = [
            {
                "rank":     rank,
                "id":       rid,
                "uri":      uri,
                "distance": dist,
                "metadata": md or {},
            }
            for rank, (rid, uri, dist, md) in enumerate(
                zip(ids_, uris, dists, metadatas), start=1
            )
        ]

        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"test_id": img_path.stem, "retrieved": retrieved},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.rename(out_path)  # atomic on POSIX — prevents corrupt cache on crash
        processed += 1
        if processed % 50 == 0:
            tqdm.write(f"  {processed} processed, {skipped} skipped")

    print(f"\nDone. processed={processed} skipped={skipped}")
    print(f"Cache written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
