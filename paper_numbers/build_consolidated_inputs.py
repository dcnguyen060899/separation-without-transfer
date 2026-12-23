#!/usr/bin/env python3
"""Turn the raw inference outputs into the small input set that reproduce_paper_numbers.ipynb reads.

The report-generation notebooks write one JSON per test study per decoder per prompt (about
36,000 files). The numbers notebook needs three things from each: the model's `suspicion`
string, its `birads` string, and the ids of the five retrieved neighbours. This script keeps
exactly those and drops everything else (raw model text, timings, local file paths), so the
result carries no images, no report text and no paths.

Reads the folders the pipeline writes (paths relative to the repository root):
    --arms-dir             results/vindr/results/encoder_arms      <arm>/{*_emb.npz, rag_results/<decoder>/rag-fewshot/*.json}
    --openclip-frozen-dir  results/vindr/no_rag_frozen_rag_openCLIP  <decoder>/<prompt>/*.json  (the frozen-OpenCLIP arm and its no-retrieval baselines)
    --splits-dir           data/processed                           vindr_{train,test}_ids_seed42.txt
    --reports-dir          data/processed/vindr_reports             one ground-truth report JSON per study (labels are derived from these)
Only the eight reported encoder arms and the reported prompt conditions are read; anything else in those folders is ignored.

Writes under --out:
    predictions.csv.gz               arm, decoder, prompt, study_id, suspicion, birads, retrieved_ids
    embeddings/<name>_emb.npz        X_train, X_test, y_train, y_test (copied unchanged)
    ground_truth_labels.csv          study_id, split, suspicion, birads
    splits/vindr_{train,test}_ids_seed42.txt

    python paper_numbers/build_consolidated_inputs.py \
        --arms-dir results/vindr/results/encoder_arms --openclip-frozen-dir results/vindr/no_rag_frozen_rag_openCLIP \
        --splits-dir data/processed --reports-dir data/processed/vindr_reports --out inference_results
"""
import argparse, csv, gzip, io, json, re, shutil
from pathlib import Path

# (source folder, source file) -> unambiguous name in embeddings/
EMBEDDINGS = {
    ("openclip", "openclip_frozen_emb.npz"): "openclip_frozen_emb.npz",
    ("openclip", "openclip_ft_emb.npz"): "openclip_ft_emb.npz",
    ("biomedclip", "biomedclip_frozen_emb.npz"): "biomedclip_frozen_emb.npz",
    ("biomedclip", "biomedclip_ft_emb.npz"): "biomedclip_ft_emb.npz",
    ("bioclip", "bioclip_frozen_emb.npz"): "bioclip_frozen_emb.npz",
    ("bioclip", "bioclip_ft_emb.npz"): "bioclip_ft_emb.npz",
    # Two different frozen Mammo-CLIP embeddings exist. Table 1 uses the bfloat16 re-embed made
    # alongside the fine-tune; the frozen arm's reports were built from the earlier float16 one.
    ("mammoclip_re_ft", "mammoclip_frozen_emb.npz"): "mammoclip_frozen_emb.npz",
    ("mammoclip_frozen", "mammoclip_frozen_emb.npz"): "mammoclip_frozen_fp16_served_emb.npz",
    ("mammoclip_re_ft", "mammoclip_re_ft_emb.npz"): "mammoclip_re_ft_emb.npz",
}


ARMS = ["openclip", "biomedclip_frozen", "biomedclip", "bioclip_frozen", "bioclip", "mammoclip_frozen", "mammoclip_re_ft"]   # + "openclip_frozen"
DECODERS = ["llava_med_ollama", "medgemma", "qwen2_5_vl"]
BASELINE_PROMPTS = ["cot", "fewshot", "noprompt", "rag-fewshot", "zeroshot"]          # frozen-OpenCLIP setup only


def norm_susp(raw):
    if raw is None: return None
    s = str(raw).strip().lower()
    if s.startswith(("healthy", "normal")): return "healthy"
    if s.startswith(("probably benign", "benign")): return "benign"
    if s.startswith(("suspicious", "malignant")): return "suspicious"
    if "healthy" in s or "normal" in s: return "healthy"
    if "benign" in s: return "benign"
    if "suspicious" in s or "malignant" in s: return "suspicious"
    return None


def norm_birads(raw):
    if raw is None: return None
    m = re.search(r"(?:^|[^0-9])([0-6])(?:[^0-9]|$)", str(raw).strip())
    return m.group(1) if m and m.group(1) in "12345" else None


def build_labels(reports_dir: Path, splits_dir: Path, out_csv: Path):
    split = {}
    for name in ("train", "test"):
        for line in (splits_dir / f"vindr_{name}_ids_seed42.txt").read_text().split():
            split[line] = name
    rows = []
    for f in sorted(reports_dir.glob("*.json")):
        d = json.loads(f.read_text())
        rows.append((d["study_id"], split.get(d["study_id"], ""), norm_susp(d.get("suspicion")), norm_birads(d.get("birads"))))
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["study_id", "split", "suspicion", "birads"]); w.writerows(sorted(rows))
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms-dir", type=Path, required=True)
    ap.add_argument("--openclip-frozen-dir", type=Path, help="default: <arms-dir>/openclip_frozen/rag_results")
    ap.add_argument("--splits-dir", type=Path, required=True)
    ap.add_argument("--reports-dir", type=Path, help="build ground_truth_labels.csv from the per-study report JSONs")
    ap.add_argument("--labels-csv", type=Path, help="...or copy an existing label table")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert a.reports_dir or a.labels_csv, "give --reports-dir or --labels-csv"
    oc_frozen = a.openclip_frozen_dir or (a.arms_dir / "openclip_frozen" / "rag_results")
    (a.out / "embeddings").mkdir(parents=True, exist_ok=True); (a.out / "splits").mkdir(exist_ok=True)

    for name in ("train", "test"):
        shutil.copy2(a.splits_dir / f"vindr_{name}_ids_seed42.txt", a.out / "splits")
    if a.reports_dir:
        print(f"labels built from {build_labels(a.reports_dir, a.out / 'splits', a.out / 'ground_truth_labels.csv'):,} reports")
    else:
        shutil.copy2(a.labels_csv, a.out / "ground_truth_labels.csv")

    for (folder, fname), new in EMBEDDINGS.items():
        shutil.copy2(a.arms_dir / folder / fname, a.out / "embeddings" / new)

    cells = [("openclip_frozen", d, pr, oc_frozen / d / pr) for d in DECODERS for pr in BASELINE_PROMPTS]
    cells += [(arm, d, "rag-fewshot", a.arms_dir / arm / "rag_results" / d / "rag-fewshot") for arm in ARMS for d in DECODERS]
    clean = lambda v: "" if v is None else re.sub(r"\s+", " ", str(v)).strip()
    rows = 0; buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n")
    w.writerow(["arm", "decoder", "prompt", "study_id", "suspicion", "birads", "retrieved_ids"])
    for arm, decoder, prompt, folder in sorted(cells):
        files = sorted(folder.glob("*.json")); assert files, f"no predictions in {folder}"
        for f in files:
            rec = json.loads(f.read_text()); pr = rec.get("prediction"); pr = pr if isinstance(pr, dict) else {}
            w.writerow([arm, decoder, prompt, rec.get("study_id") or f.stem, clean(pr.get("suspicion")), clean(pr.get("birads")), "|".join(rec.get("retrieved_ids") or [])])
            rows += 1
    with open(a.out / "predictions.csv.gz", "wb") as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="wb", mtime=0) as gz:      # mtime=0 -> byte-reproducible
            gz.write(buf.getvalue().encode("utf-8"))
    print(f"predictions: {rows:,} rows in {len(cells)} cells | embeddings: {len(EMBEDDINGS)} | -> {a.out}")


if __name__ == "__main__":
    main()
