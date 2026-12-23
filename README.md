# Separation Without Transfer — code for the PSB 2027 paper

Code for: Duy Nguyen and Wenjing Yang, "Separation Without Transfer: Contrastive Fine-Tuning Transfers to Held-Out Retrieval for Domain-Native Encoder in Mammography Report Generation", *Pacific Symposium on Biocomputing* 32:65-77 (2027). [Read the paper (PDF)](https://psb.stanford.edu/psb-online/proceedings/psb27/nguyen_d.pdf)

**What the study does.** A retrieval-augmented pipeline writes a structured mammography report: an image encoder retrieves the five most similar prior studies, and a vision-language decoder reads the query mammogram plus those five reports. We freeze three decoders (MedGemma-4B, Qwen2.5-VL-7B, LLaVA-Med v1.6) and change only the retrieval encoder: four encoders (OpenCLIP, BiomedCLIP, BioCLIP, Mammo-CLIP), each used as downloaded ("frozen") and after one identical supervised-contrastive (SupCon) fine-tune. Data: VinDr-Mammo, 3,999 training and 1,000 held-out test studies. Every retrieval result is judged against the **majority-class floor**, P@1 = 0.487: the score of a retriever that ignores the image and always returns a "healthy" study.

## Three ways to use this repository

| You want to... | Do | Needs | Time |
|---|---|---|---|
| **see how each number in the paper was computed** | read [`paper_numbers/reproduce_paper_numbers.ipynb`](paper_numbers/reproduce_paper_numbers.ipynb); its outputs are stored | a browser | minutes |
| **re-run that notebook** | [Quick start](#quick-start-check-the-numbers-in-the-paper) | a laptop, plus `inference_results/`, which is [not included here](#what-is-in-inference_results-not-included) | ~10 seconds |
| **re-run the experiments** | [Steps 0-7](#re-running-the-experiments-step-by-step) | VinDr-Mammo, an A100 GPU (Colab), a machine running Ollama | days (mostly decoder inference) |

## Quick start: check the numbers in the paper

**You need `inference_results/` first, and it is not in this repository.** It holds labels, predictions and embeddings for individual VinDr-Mammo studies, and the dataset's licence restricts sharing. You can build your own copy with [Steps 0-7](#re-running-the-experiments-step-by-step). Without it you can still read the notebook with its stored outputs, and every recomputed value is listed in `paper_numbers/paper_numbers_check.csv`. With it:

```bash
pip install -r requirements.txt
```

```bash
jupyter nbconvert --to notebook --execute --inplace paper_numbers/reproduce_paper_numbers.ipynb
```

Or open `paper_numbers/reproduce_paper_numbers.ipynb` and choose *Run All*. It runs 183 checks from `inference_results/` and stops with an error if one does not match. **154 of them are numbers in the paper** (the abstract, Secs 3.1 and 3.6, Table 1, Secs 4.1-4.2, Fig. 4, Limitations), each compared with the printed value. **The other 29 are extra checks whose values are not printed in the paper:** F1 by class with a paired bootstrap, studies that share image files, and three more MedGemma values. **You should see:** `154 of 154 paper numbers reproduced` and `29 of 29 extra checks reproduced`, and a new `paper_numbers/paper_numbers_check.csv`, whose `printed_in_paper` column says which is which.

## What is exact and what is approximate

- **The numbers in the paper: exact, from the authors' saved outputs.** No training and no generation happen in the quick start; it is arithmetic on `inference_results/`.
- **Re-running the experiments: approximate.** Fine-tuning is seeded but not bit-deterministic (class-balanced random sampler, multi-worker loading, mixed precision, no cuDNN determinism). Expect held-out P@1 within about 0.01 of the values below, not equal to them.

**What was saved from the fine-tuning runs**

| | OpenCLIP, BiomedCLIP, BioCLIP (fine-tuned) | Mammo-CLIP (fine-tuned) |
|---|---|---|
| The model weights (`.pt`) | ❌ not saved (held in Colab memory only) | ✅ saved (114 MB) |
| The embeddings it produced (`*_ft_emb.npz`) | ✅ saved | ✅ saved |
| The neighbours it retrieved | ✅ saved | ✅ saved |
| The reports the decoders wrote from them | ✅ saved | ✅ saved |

Every number in the paper is computed from the embeddings onward, so none depends on the missing weights. Without them you cannot embed a *new* image with those three fine-tuned encoders; re-running their notebooks gives a statistically equivalent encoder, and each notebook keeps its per-epoch validation trace to compare against.

## Re-running the experiments, step by step

The pipeline, in the order it must run. Each step reads what the step before it wrote.

```
 data ─▶ 2 preprocess + split ─▶ 3 frozen embeddings ─┐
                              └▶ 4 SupCon fine-tuning ─┼▶ index + top-5 cache ─▶ 6 report generation ─▶ 7 numbers
                                 5 (frozen OpenCLIP only: index + cache script) ┘
```

| Step | Folder | Runs on | Observed time |
|---|---|---|---|
| 0 | — | set up three environments | — |
| 1 | — | download data; clone two repositories | — |
| 2 | `preprocessing/` | laptop, CPU | ~5 min |
| 3 | `frozen_encoder_embeddings/` | Colab A100 | minutes per encoder |
| 4 | `supcon_encoder_finetuning/` | Colab A100 (Mammo-CLIP: **80 GB**, 55.7 GB peak) | ~30-50 min per encoder |
| 5 | `retrieval_index_and_cache/` | laptop | minutes |
| 6 | `report_generation/` (+ cells inside steps 3-4 notebooks) | Colab A100; Ollama on a Mac | MedGemma ~3 h, Qwen2.5-VL ~1 h, LLaVA-Med 12-18 h (longer prompts take longer), per 1,000 reports |
| 7 | `paper_numbers/` | laptop, CPU | ~10 s |

**Every notebook opens with a "Read this first" note** saying which cells hold the run the paper reports, which stored outputs are stale, and what the notebook needs. Read it before running anything: several notebooks were reused across encoders and still display outputs from another run. **Cell numbers** in this README and in those notes count every cell from 0, text cells included; they are not the `## Cell N` headings inside the notebooks. The notebooks are records of real working sessions, so **do not use *Run All***. The note's list of cells says where the reported run's *stored outputs* are; it is not a run order, because cells that only define functions print nothing and so are left off it. To run a notebook, follow the **Running it fresh** line in its note; steps 3, 4 and 6 below give the same orders.

**Words used below.** *P@1* (precision at 1): the share of the 1,000 test studies whose nearest training study has the same class. *Floor*: 0.487, the score of always answering the most common class. *Arm*: one encoder in one state. Seven arms each have a folder `<arm>` under `results/vindr/results/encoder_arms/`: `openclip`, `biomedclip`, `bioclip`, `mammoclip_re_ft` (fine-tuned) and `biomedclip_frozen`, `bioclip_frozen`, `mammoclip_frozen`. The eighth, frozen OpenCLIP, is the original MammoWise setup and has its own path (steps 5-6). *`DRIVE`*: the Google Drive folder `MyDrive/separation_without_transfer/geometry_embedding_ft`.

### Step 0 — Three environments

*Why three:* each stage ran where it was practical: fine-tuning on a cloud GPU, LLaVA-Med on a local Ollama server, everything else on a laptop.

1. **Laptop:** `pip install -r requirements.txt` (Python 3.11 or newer). Step 5 additionally needs `pip install torch open_clip_torch chromadb`.
2. **Google Colab with an A100**, for steps 3, 4 and the MedGemma / Qwen2.5-VL half of step 6. The notebooks install their own packages (`requirements-gpu.txt` lists them; only `transformers==4.57.3` was pinned). Add a Colab secret `HF_TOKEN` with access to `google/medgemma-4b-it`. The notebooks read and write under one Google Drive folder, `MyDrive/separation_without_transfer/`; create it, or change the paths in each notebook's configuration cell. It has three subfolders:
   - `geometry_embedding_ft/` — the inputs for steps 3-4 (three zips, see step 2); those notebooks write `results/encoder_arms/<arm>/` here.
   - `generate_report_without_RAG/` — the inputs for `generation_colab` (two zips); it writes the no-retrieval reports to `vindr_results/<decoder>/<prompt>/` here. (The OpenCLIP-frozen notebook of step 3 reads from `generate_report_without_RAG/geometry_embedding/`, but it is a record, not a step you run; see step 3.)
   - `generate_report_with_RAG/` — `generation_colab` writes the retrieval-augmented reports to `vindr_results/<decoder>/` here.
3. **Ollama** on a local machine, for LLaVA-Med: install from https://ollama.com, then

```bash
ollama pull rohithbojja/llava-med-v1.6:latest
```

**Accounts and hardware you will need:** a Colab plan that offers an A100 (the Mammo-CLIP fine-tune needs the 80 GB card, which Colab does not guarantee); a Hugging Face account that has accepted the MedGemma terms *before* you create the token; a Kaggle account or PhysioNet credentialing for the data; about 20 GB of free disk locally (8 GB of PNGs, 2 GB of composites, 10 GB of zips) and about 10 GB on Drive; and any Jupyter front end (JupyterLab, VS Code) for the local notebooks, several of which are run cell by cell.

### Step 1 — Get the data and the third-party code

*Why:* VinDr-Mammo cannot be redistributed, and two upstream repositories are used but not copied here (see [Licence and third-party code](#licence-and-third-party-code)). Work from the repository root.

1. **VinDr-Mammo** as PNG single views (912 x 1520), placed at `data/images_png/<study_id>/<image_id>.png`. Official release: [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/) (credentialed access). This study used the PNG conversion distributed by the Mammo-CLIP authors on [Kaggle](https://www.kaggle.com/datasets/shantanughosh/vindr-mammogram-dataset-dicom-to-png). PhysioNet delivers DICOM; the Mammo-CLIP clone below has a converter, `src/preprocessing/preprocess_image_to_png_vindr.py`, which this study did not run.
2. **Mammo-CLIP**, which supplies the VinDr annotation tables that step 2 reads (`src/codebase/data_csv/breast-level_annotations.csv`, `finding_annotations.csv`) and the encoder code the Mammo-CLIP notebooks load (on Colab those notebooks clone it again themselves, at the same commit):

```bash
git clone https://github.com/batmanlab/Mammo-CLIP
```

```bash
git -C Mammo-CLIP checkout 0d68563352c06784400080e140ae3d447e779283
```

3. **MammoWise**, at the commit this study used, with the one change this study made to it (cosine distance for the index; ChromaDB's default is L2):

```bash
git clone https://github.com/RaiyanJahangir/MammoWise
```

```bash
git -C MammoWise checkout b12ae489d5d4e7ee9ac1d1fef1b3cb7d328b9290
```

```bash
sed -i.bak 's/get_or_create_collection(name=collection_name)/get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})/' MammoWise/populate_db.py
```

If that repository is ever unavailable, the same commit is preserved in the Software Heritage archive as `swh:1:rev:b12ae489d5d4e7ee9ac1d1fef1b3cb7d328b9290` (https://archive.softwareheritage.org/swh:1:rev:b12ae489d5d4e7ee9ac1d1fef1b3cb7d328b9290).

### Step 2 — Preprocess, then split

*Why:* every encoder needs one input per study and every score needs a label. This step merges each study's four views (L-CC, R-CC, L-MLO, R-MLO) into one 1024 x 1024 composite (each view is resized to 512 x 512, which changes its aspect ratio; this is intended) and writes a structured ground-truth report from the BI-RADS, density and finding annotations (BI-RADS 1 = healthy, 2-3 = benign, 4-5 = suspicious). Then it sets the test set aside, **before anything else touches the data**.

1. Run `preprocessing/data_preprocessing.ipynb` top to bottom. A study's BI-RADS label is the highest of its four per-view codes; its suspicion class follows from it (1 healthy, 2-3 benign, 4-5 suspicious).
2. Make the split (`make_split.py` was written for this release; during the study the split came from a one-off script, and this one reproduces its two files byte for byte):

```bash
python preprocessing/make_split.py --images-dir data/processed/vindr_merged_images --out-dir data/processed
```

3. Pack the inputs the Colab notebooks expect (`make_colab_zips.py` was also written for this release; during the study `vindr_colab_seed42.zip` came from a one-off script with the same layout, and the other zips were packed by hand). Upload `vindr_images_colab.zip`, `vindr_reports_splits.zip` and `vindr_singleview_png.zip` to `geometry_embedding_ft/`, and `vindr_colab_seed42.zip` (and, after step 5, `rag_cache_vindr.zip`) to `generate_report_without_RAG/`:

```bash
python preprocessing/make_colab_zips.py --data-dir data --out-dir colab_zips
```

**You should see:** `Merged images : 4999` and `JSON reports  : 4999` (5,000 studies minus one with incomplete views), then `3,999 train / 1,000 test`. This step is fully deterministic: `make_split.py` regenerates the split files used in the paper byte for byte. The split is by study and unstratified; VinDr-Mammo releases no patient identifiers.

### Step 3 — Frozen embeddings, one notebook per encoder

*Why:* the control condition. Does pretraining alone already retrieve above the floor, with no fine-tuning? The three `encoder_frozen_baseline_*` notebooks each embed all 4,999 studies, build a ChromaDB index over the 3,999 training studies, write each test query's five nearest neighbours to a cache, and then run MedGemma and Qwen2.5-VL on that cache.

**The OpenCLIP notebook is different: it is kept as the record of the first frozen-geometry diagnostic and is not a step you run.** It starts from `vindr_geometry_colab.zip`, the authors' cache of OpenCLIP embeddings, which this repository neither ships nor builds. You do not need it. The frozen-OpenCLIP embedding behind Table 1 (`openclip/openclip_frozen_emb.npz`) is written by cell 13 of the OpenCLIP notebook in step 4; that arm's index and cache come from step 5 and its reports from step 6.

| Encoder | Notebook in `frozen_encoder_embeddings/` | Input it embeds |
|---|---|---|
| OpenCLIP (ViT-B/32) | `embedding_geometry_cosp_vindr_may29_(openclip_frozen).ipynb` | 224 x 224 composite |
| BiomedCLIP (ViT-B/16) | `encoder_frozen_baseline_inference_colab_(biomedclip).ipynb` | 224 x 224 composite |
| BioCLIP (ViT-B/16) | `encoder_frozen_baseline_inference_colab_(bioclip).ipynb` | 224 x 224 composite |
| Mammo-CLIP (EfficientNet-B5) | `encoder_frozen_baseline_inference_colab_(mammoclip).ipynb` | four **native 1520 x 912 single views**, mean-pooled |

To add an encoder, copy `..._TEMPLATE.ipynb` and make four edits: in the configuration cell (cell 5), add an entry to `ENCODER_SPEC`, an entry to `FROZEN_EXPECT`, and set `ARM`; in cell 13, replace the three hard-coded `"biomedclip"` (the `assert`, the `np.savez` file name, the `FROZEN_EXPECT` lookup). The BioCLIP notebook shows all four; copy its cell 13. Outputs go to `DRIVE/results/encoder_arms/<arm>_frozen/`; download that folder to `results/vindr/results/encoder_arms/<arm>_frozen/`. Its cache and reports are what steps 6-7 use. The index is built on the Colab disk and is not downloaded. Table 1's frozen rows are computed from a different file: the `<arm>_frozen_emb.npz` that the same encoder's step 4 notebook writes before it fine-tunes (cell 13; cell 33 for Mammo-CLIP), so step 7 needs step 4 to have run for every encoder.

**Run order, all three notebooks:** cells 3, 5, 7, 9, 11 (setup, configuration, data, metrics, encoder helpers), then the embedding cell for your encoder: cell 13 for BiomedCLIP and BioCLIP, or cells 15, 17, 19 for Mammo-CLIP. Then 21 (index), 23 (cache), 25 and 27 (MedGemma, and its scoring), 29 (free the GPU), 31 and 33 (Qwen2.5-VL, and its scoring), 35 (summary). Skip the other encoder's cells. Cells 13 and 19 begin with an `assert` on `ARM` and stop at once; cells 15 and 17 (Mammo-CLIP setup) have no such guard and, run by mistake, install packages and download the 1.65 GB Mammo-CLIP checkpoint before failing. The BioCLIP notebook's sanity bounds were left open on its first run, so its cell 13 reports P@1 instead of asserting it: compare the printed value with 0.419 yourself.

**You should see** the frozen column of the [expected values](#expected-values). *Pitfalls:* Mammo-CLIP must be given the single views, not the composites. The OpenCLIP notebook also contains an earlier exploratory fine-tune (test P@1 0.460) that is **not** the paper's OpenCLIP +SupCon result.

### Step 4 — SupCon fine-tuning, one notebook per encoder

*Why:* the experiment itself. Apply one identical fine-tune to every encoder and ask whether the class separation it learns on the training set **transfers** to studies it has not seen.

*Why a validation set inside the training set:* training yields one model per epoch, and later is not better; in these runs validation P@1 peaks between epochs 12 and 20 of 40 and then falls while the loss keeps improving. Choosing the epoch on the test set would make the test score dishonest. So 15% of the 3,999 training studies, stratified by class, are held out to choose the checkpoint (**fit 3,401 / validation 598**), and the 1,000 test studies are scored once, afterwards. The index used for retrieval is then built from all 3,999.

Recipe, identical for all four: SupCon loss (temperature 0.07), AdamW (weight decay 1e-4), learning rate 3e-5 with cosine annealing, 40 epochs, batch 128, class-balanced sampler, seed 42, validation every 2 epochs, keep the best validation P@1. The three ViT encoders unfreeze their last 6 blocks (42,921,984 parameters). Mammo-CLIP unfreezes its last 8 (18,005,800), trains at 760 x 456 in bfloat16 to fit in memory, and embeds and selects its checkpoint at native 1520 x 912.

| Encoder | Notebook in `supcon_encoder_finetuning/` | Where the reported run is |
|---|---|---|
| OpenCLIP | `encoder_finetune_inference_colab_(openclip).ipynb` | cells 13-17 |
| BiomedCLIP | `encoder_finetune_inference_colab_TEMPLATE_(biomedclip_run).ipynb` | cells 13-17. This file is also the template: its `ARM` line was later changed, but these cells still hold the BiomedCLIP run. **Before running, set `ARM = "biomedclip"` in cell 5**: as shipped it reads `"mammoclip"` and stops at the first encoder cell |
| BioCLIP | `encoder_finetune_inference_colab_(bioclip).ipynb` | cells 13-18 |
| Mammo-CLIP | `encoder_finetune_inference_colab_(mammoclip_re_ft).ipynb` | **cells 31-35**, not 13-17, which in this file are leftover BiomedCLIP output |

**Run order.** Every notebook starts with cells 3, 5, 7, 9, 11 (setup, configuration, data, metrics and the SupCon loss, encoder helpers). They print little or nothing, which is why the table above does not mention them, but every later cell needs them. Then:

- OpenCLIP and BiomedCLIP: 13 (frozen diagnosis), 15 (fine-tune), 17 (re-diagnosis; saves the embeddings), 19 (index), 21 (cache), 23 and 25 (MedGemma, and its scoring), 37 (Qwen2.5-VL).
- BioCLIP: the same cells, one place later after an inserted check: 13, 14, 16, 18, 20, 22, 24, 26, then 37 (free the GPU), 39, 40.
- Mammo-CLIP: 31-35 in place of 13-17, then 19, 21, 23, 25, 37, 38.

Do not stop after the re-diagnosis cell. For the three ViT encoders it saves the embeddings, not the weights, and the index cell reads those embeddings from memory, so a lost Colab session there means fine-tuning again. Skip the label-permutation control (cells 27-28; 28-29 in the BioCLIP notebook), which was started and never completed, and skip the other architecture's cells.

Outputs go to `DRIVE/results/encoder_arms/<arm>/` (Mammo-CLIP: `mammoclip_re_ft/`); download to `results/vindr/results/encoder_arms/<arm>/`. **You should see** `fit 3401 | val 598` (the Mammo-CLIP fine-tune cell makes the same split but does not print that line), the best epoch, and the +SupCon column of the [expected values](#expected-values). *Pitfalls:* Mammo-CLIP was fine-tuned twice; an earlier run (12 epochs, batch 32, P@1 0.604) was replaced by the one matched to the other encoders' schedule, and several notebooks still display its outputs. The Mammo-CLIP fine-tune needs an 80 GB A100.

### Step 5 — Index and cache for the frozen-OpenCLIP arm

*Why a separate step:* the other seven arms build their index and cache inside their own notebooks. The frozen-OpenCLIP arm is the original MammoWise setup and uses MammoWise's indexing script.

1. Build the index. In `MammoWise/config.py` set `MERGED_IMAGES_DIR = Path("data/processed/vindr_merged_images")` (line 12), `MERGED_REPORTS_DIR = Path("data/processed/vindr_reports")` (line 13), and `CHROMA_ROOT = Path("data/chroma_vindr")` **in both places it is defined, lines 25 and 251: the second one wins.** The collection name `vindr_train_db` is already fixed inside `populate_db.py`. Then, from the repository root and after the cosine change of step 1:

```bash
python MammoWise/populate_db.py
```

   **You should see:** `[vindr_train_db] Done. Collection count: 3999`. A warning that no DMID images were found is expected; that is MammoWise's second dataset. On an Apple-silicon Mac this study also changed the `device = ...` line of `populate_db.py` (line 168) to try `"mps"` before `"cpu"` (the same three-way expression as lines 57-61 of `precompute_rag.py`), so that the index and the queries of `precompute_rag.py` are embedded on the same device.
2. Write the top-5 cache:

```bash
python retrieval_index_and_cache/precompute_rag.py
```

**You should see:** `Test IDs loaded: 1000`, then `Done. processed=1000 skipped=0`. *Pitfall:* embeddings in this arm are not L2-normalised, so skipping the cosine change retrieves different neighbours. *Expect differences anyway:* both scripts embed with open_clip's training-time transform, which crops at random, so this arm's embeddings change from run to run; ChromaDB also searches with an HNSW index, which is approximate. A rebuilt cache will therefore not list the same neighbours as the authors', and that is not an error. Table 1's P@1 does not depend on the index; it is an exact cosine search over the saved embeddings.
3. Pack the cache for Colab and upload `rag_cache_vindr.zip` to `generate_report_without_RAG/`:

```bash
python preprocessing/make_colab_zips.py --data-dir data --out-dir colab_zips --only rag_cache
```

### Step 6 — Generate the reports

*Why:* with the decoder held fixed, any change in report accuracy can only come from what the encoder retrieved. Decoding is greedy (no sampling), so a decoder given the same input should write the same report; like any GPU computation this is robust rather than a bit-for-bit guarantee, which is why the paper's claims rest on aggregate accuracy over 1,000 studies. The reported runs load MedGemma and Qwen2.5-VL in bfloat16 on an A100; the 4-bit block commented out in `generation_colab` cell 29 was not used, and enabling it changes the decoder.

| Decoder | Frozen-OpenCLIP arm, plus the four no-retrieval baselines | The other seven arms |
|---|---|---|
| MedGemma, Qwen2.5-VL (Colab) | `report_generation/generation_colab.ipynb` | already done: the generation cells are inside each arm's notebook from steps 3-4 |
| LLaVA-Med (local Ollama) | `report_generation/generation_llava_ollama.ipynb` | the six `report_generation/llava_encoder_*` notebooks (each one's note names its arm) |

`generation_colab` writes to two Drive trees: the four no-retrieval conditions to `generate_report_without_RAG/vindr_results/<decoder>/<prompt>/`, and the retrieval-augmented condition to `generate_report_with_RAG/vindr_results/<decoder>/`. Download both and merge them into `results/vindr/no_rag_frozen_rag_openCLIP/<decoder>/<prompt>/`, so that each decoder folder holds `noprompt`, `zeroshot`, `fewshot`, `cot` and `rag-fewshot`. Two of the LLaVA-Med notebooks (`llava_encoder_bioclip_ft_inference`, `llava_encoder_mammoclip_re_ft_inference`) were executed but kept no stored outputs; their predictions exist and are part of the authors' `inference_results/`, which is not included here. The LLaVA-Med notebooks read each arm's cache from, and write to, `results/vindr/results/encoder_arms/<arm>/`. **You should see:** `processed=1000 skipped=0 failed=0` per run (a resumed run shows `skipped` above 0 instead). *Pitfall:* Ollama's default context window (4,096 tokens) silently truncates the few-shot and chain-of-thought prompts; every LLaVA-Med notebook passes `num_ctx=8192`, and `generation_llava_ollama` also prints a `TRUNCATION AUDIT` line that must read 0 for each of the four no-retrieval conditions; for the retrieval-augmented condition the equivalent check is the smoke test in its cell 27, which asserts that generation stopped normally and that the prompt stayed under 8,000 tokens.

**`generation_colab` on a fresh run:** run every code cell in document order and skip cell 27 (an in-Colab evaluation that step 7 replaces). Cells 1-31 are the four no-retrieval conditions for MedGemma and then Qwen2.5-VL; cells 33-41 are the retrieval-augmented condition and need `rag_cache_vindr.zip` from step 5. Both decoders stay loaded together (25.2 GB on a 40 GB A100). Cell 29's "restart the session" comment does not apply, because cell 5 already installs the same `transformers` pin; if you do restart, run again from cell 1, and finished reports are skipped.

**`generation_llava_ollama` on a fresh run:** run cells 2-14 (the four no-retrieval conditions), then cells 24-30 (the retrieval-augmented condition). **Skip cells 16 and 18.** They exist only to replace the authors' first few-shot and chain-of-thought outputs, which had been truncated; they delete those two result folders and regenerate them, about 30 hours of work you would already have done correctly. Skip cells 22 and 31 too: they call an internal evaluator that is not part of this release, and scoring is step 7.

**The six `llava_encoder_*` notebooks check the cache before they generate anything** (the fingerprint gate, cell 8): the cache's P@1 must be within 0.010 of the paper's value for that arm, so that a swapped or stale cache cannot be used by accident. After your own run the value may land just outside; set `expected_p1` in cell 2 to the **cache** P@1 your own notebook printed (`cache top-1 susp P@1`: the cache cell of the step 4 notebook, or cell 23 of the step 3 notebook for a frozen arm). Five of the six notebooks carry a second guard, `frozen_p1` or `ft_p1`, which rejects a cache whose P@1 is within 0.010 of the *other* state's value. The OpenCLIP pair is only 0.027 apart, so a `FROZEN CONTAMINATION DETECTED` stop after you have re-set `expected_p1` means that second number needs updating too, not that your cache is bad. These six notebooks run top to bottom: cells 2, 4, 6, 8, 10, 12, 14, 16.

### Step 7 — Consolidate, then reproduce the numbers

*Why consolidate:* step 6 leaves about 36,000 small JSON files. (`build_consolidated_inputs.py` was written for this release; it only gathers fields, it computes nothing.) The numbers need three fields from each: the model's own `suspicion` string, its `birads` string, and the five neighbour ids. This keeps those and drops the rest (raw model text, timings, file paths).

```bash
python paper_numbers/build_consolidated_inputs.py --arms-dir results/vindr/results/encoder_arms --openclip-frozen-dir results/vindr/no_rag_frozen_rag_openCLIP --splits-dir data/processed --reports-dir data/processed/vindr_reports --out inference_results
```

Give all five arguments: the script has a default for `--openclip-frozen-dir`, but it does not match the layout of step 6, where the frozen-OpenCLIP reports live in their own tree. The command creates `inference_results/`, and **replaces** the folder if it already exists. Then run the [Quick start](#quick-start-check-the-numbers-in-the-paper). With your own re-run, the checks that compare against the paper's printed values will differ wherever fine-tuning landed differently; that is the expected size of "approximate." In that case the notebook ends with an `AssertionError` by design, and `nbconvert` does not save the executed copy. Your recomputed values are still written to `paper_numbers/paper_numbers_check.csv`, which is saved before the assert; add `--allow-errors` to the command to keep the executed notebook as well, and to get past any earlier check that your own embeddings trip (for example the duplicated-studies assert in section 7).

## Expected values

Held-out retrieval, n = 1,000, floor 0.487. "vs. floor" is the verdict of the two-sided 95% Wilson interval, not a plain comparison of two numbers.

| Encoder | Frozen P@1 | vs. floor | +SupCon P@1 | vs. floor | Best validation epoch (P@1) | Train/test margin ratio, frozen -> tuned | Effective rank, frozen -> tuned |
|---|---|---|---|---|---|---|---|
| OpenCLIP | 0.432 | below | 0.458 | tied | 16 (0.5084) | 1.14 -> 4.73 | 10.53 -> 1.10 |
| BiomedCLIP | 0.442 | below | 0.491 | tied | 16 (0.5067) | 0.94 -> 4.81 | 9.07 -> 2.37 |
| BioCLIP | 0.419 | below | 0.464 | tied | 12 (0.5167) | 1.13 -> 5.11 | 20.15 -> 2.47 |
| Mammo-CLIP | 0.513 | tied | **0.585** | **above** | 20 (0.5853) | 1.26 -> 1.15 | 7.20 -> 13.25 |

**How to read the last two columns.** The *angular class margin* is the mean cosine similarity between studies of the same class minus the mean between studies of different classes: how far apart the classes sit in the embedding space. Fine-tuning is trained to raise it on the training set. The **train/test margin ratio** asks whether that separation carries over: near 1 means the held-out studies are as well separated as the training studies; 4-5 means the separation exists mostly on the studies the encoder was fit to. **Effective rank** (the participation ratio of the held-out embedding covariance spectrum) counts how many directions the representation actually uses; near 1 means it has collapsed onto a line.

The pattern to look for is the paper's title: fine-tuning separates the training set for every encoder, but only Mammo-CLIP's separation transfers. Report-level: fine-tuned Mammo-CLIP raises suspicion accuracy from 0.517 to 0.624 on Qwen2.5-VL (+20.7%) and from 0.519 to 0.600 on LLaVA-Med (+15.6%).

## What is in `inference_results/` (not included)

The authors' copy (13 files, 179 MB) is not released, because it is derived study by study from VinDr-Mammo. Step 7 builds the same files from your own run:

| File | Contents |
|---|---|
| `predictions.csv.gz` | 36,000 rows: `arm, decoder, prompt, study_id, suspicion, birads, retrieved_ids`. The two label columns are the decoder's own strings, unedited; the notebook normalises them |
| `embeddings/*_emb.npz` (nine files) | `X_train` (3,999 x d), `X_test` (1,000 x d), `y_train`, `y_test` (0 healthy, 1 benign, 2 suspicious), in split-file order; d = 512, or 2,048 for Mammo-CLIP. Frozen arms are `<encoder>_frozen_emb.npz`; the fine-tuned ViT arms are `<encoder>_ft_emb.npz` (called `openclip`, `biomedclip`, `bioclip` in `predictions.csv.gz`), and fine-tuned Mammo-CLIP is `mammoclip_re_ft_emb.npz` |
| `ground_truth_labels.csv` | `study_id, split, suspicion, birads` for all 4,999 studies |
| `splits/` | the seed-42 train and test study ids |

It holds no images, no report text, no retrieval index and no file paths. Two frozen Mammo-CLIP embeddings are included: `mammoclip_frozen_emb.npz` backs Table 1, and `mammoclip_frozen_fp16_served_emb.npz` is the one that arm's reports were built from (see below).

## Things a replicator should know

- **Two frozen arms use one embedding for Table 1 and another for the reports.** Frozen OpenCLIP's reports were conditioned on a cache built with open_clip's random training-time crop, while its Table 1 row uses deterministic embeddings (P@1 0.432, against 0.421 for the neighbours actually served). Frozen Mammo-CLIP's Table 1 row uses a later bfloat16 re-embed (P@1 0.513, effective rank 7.20); its reports were built from a float16 embedding (0.512, 7.17). In the other six arms the nearest neighbour is the served one in at least 993 of 1,000 queries. The numbers notebook tabulates all of this in its last section.
- **One cell read an earlier cache.** BiomedCLIP +SupCon -> MedGemma ran before that arm's index was rebuilt; 156 of its 1,000 neighbour lists differ from the ones the other two decoders saw. On the 844 identical ones its gain is +15.4% (p = 0.0055) against +16.4% on all 1,000.
- **Twelve test studies share image files with a training study** (found while preparing this release; not in the paper). Eleven are exact copies (the same four files under another study id; five carry a different BI-RADS label from their twin), and one shares three of its four views: studies entered twice in the PNG release we used (we have not checked whether the PhysioNet DICOMs carry the same duplicates), which a split by study id cannot see. Excluding the twelve (n = 988) changes one verdict (OpenCLIP +SupCon, tied -> below) and leaves the report-level gains at +21.3% and +16.0%. The notebook finds all twelve from the embeddings (cosine 1 for the eleven; for the twelfth, a nearest training study at cosine >= 0.99 under every encoder) and checks this; its section 7 describes both checks, embeddings and file hashes. With the images, `python preprocessing/find_shared_images.py --images-dir data/images_png --splits-dir data/processed` lists all of them (it should report 12 test/train pairs); add `--figure-dir <folder>` to draw each pair side by side with its pixel difference (the script's docstring explains how to read the pictures, which contain VinDr-Mammo images and must stay on your machine). The same files also occur twice inside the training set: 31 exact pairs (62 studies, 49 of them suspicious), 26 of which have both copies in the SupCon fitting set, so those images were seen twice per epoch; leaving the 62 out as queries moves train-P@1 in Table 1 by at most 0.008 in any arm. The notebook finds these pairs from the embeddings (two training studies at cosine 1 under every encoder), rebuilds the 15% validation carve with the notebooks' seed, and checks all of these numbers. Hashing finds identical files only; the same patient at another visit cannot be found.
- **The paired bootstrap** that Sec. 3.6 mentions is in section 5 of the numbers notebook; the paper does not print its interval. It is applied to the macro-F1 gain of Mammo-CLIP with Qwen2.5-VL, because McNemar's test compares accuracy and cannot test macro-F1: 10,000 resamples of the 1,000 test studies, the same resampled studies scoring both encoders, seed fixed. The gain is +0.109, 95% interval [+0.07, +0.15], given to two decimals because the third moves with the seed.
- **Three printed P@1 values** (0.458, 0.419, and a train value of 0.455) are decided by float32 rounding among near-tied neighbours; float64, or another BLAS, can move each by one study.
- **Notebook labels.** After the runs, `diagnose()` in the two templates was extended to print the Wilson verdict (above / tied / below) that Table 1 uses; P@1 and the margin are computed exactly as before, and the templates' stored outputs still show the older label. The per-encoder notebooks are kept as originally run and print that older label, `CLEARS floor`, which compares two numbers without an interval.
- **Three edits for release that change what a file writes or does.** `vindr_preprocessor.py` now writes a report's `image_id` as the composite's file name; during the study it wrote the absolute local path. Nothing downstream reads that field. `llava_encoder_biomedclip_ft_inference.ipynb` lost a superseded second arm (its note explains). `diagnose()` in the two templates now also returns the Wilson interval and verdict (`P@1_ci`, `vs_floor`) as well as printing them; nothing reads those two keys. Everything else that differs from the code as run is a folder path, a pinned clone, a comment or a message string.
- **Files the notebooks mention that are not here.** `encoder_rag_comparison.ipynb`, `final_table_2.ipynb`, `generation_evaluation.ipynb` and `vindr_evaluator.py` were internal analysis files, as were the notebooks that drew the figures. All scoring in the paper is done by `paper_numbers/reproduce_paper_numbers.ipynb`, which recomputes every value those files produced.
- **Written for the release, not run during the study:** `preprocessing/make_split.py`, `preprocessing/make_colab_zips.py` and `paper_numbers/build_consolidated_inputs.py` replace steps that were done by hand or by one-off scripts. `make_split.py` regenerates the study's split files byte for byte. `preprocessing/find_shared_images.py` is a check added for the release and is not a step of the pipeline.
- **Order the experiments were run (2026):** preprocessing Apr 21; split and no-retrieval baselines May 1-3; frozen-OpenCLIP index and first retrieval-augmented reports May 11-12; BiomedCLIP and OpenCLIP fine-tunes and the frozen arms Jun 14-24; BioCLIP and the matched Mammo-CLIP fine-tune Jul 11-14; two LLaVA-Med baselines re-run with the longer context Jul 27-29; statistics Jul 29-31. Dates are from the timestamps of the output files.

## Data

VinDr-Mammo (Nguyen et al., 2023) is **not** redistributed here: no images, reports, labels, predictions, embeddings, retrieval index or fine-tuned weights. Its official release is on [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/) under the Restricted Health Data License 1.5.0. This study used the PNG conversion distributed by the Mammo-CLIP authors on [Kaggle](https://www.kaggle.com/datasets/shantanughosh/vindr-mammogram-dataset-dicom-to-png), as the MammoWise and Mammo-CLIP instructions direct. Stored notebook outputs were cleaned for release: images, per-study content, account metadata and local paths were removed; training traces and diagnostic numbers were kept. **If you re-run a notebook, clear its outputs before committing it anywhere:** some cells display dataset images.

## Licence and third-party code

The code written for this study is released under the [Apache License 2.0](LICENSE). Copyright 2026 Duy Nguyen and Wenjing Yang.

**The licence covers only what the authors wrote. It does not cover:**

- the **prompt templates**, which stay under CC BY 4.0 (next paragraph);
- the **code that follows MammoWise's implementation**, listed below: its GitHub repository carries no licence, so we cannot grant rights to those parts;
- **anything you download to run this code**: VinDr-Mammo, the Mammo-CLIP and MammoWise repositories, and the model weights each keep their own terms.

**Prompt templates.** The four prompt templates used in the notebooks (zero-shot, few-shot, chain-of-thought, and retrieval-augmented few-shot) are reproduced verbatim from the appendix of Jahangir, Khan, Sudheerkumar and Filkov, *MammoWise: Multi-Model Local RAG Pipeline for Mammography Report Generation*, arXiv:2602.22462, which is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The no-prompt condition is our addition.

**No MammoWise file is included in this repository**; its GitHub repository carries no licence. The frozen-OpenCLIP arm uses its `populate_db.py` and `config.py`, and `report_generation/generation_llava_ollama.ipynb` imports its `config`; Step 1 gives the clone command, the pinned commit and the archived copy. **Some helper functions in our own files do follow MammoWise's implementation, in places line for line,** so that prompts are assembled and outputs parsed the same way as in the study we replicate: in the report-generation notebooks, the helpers that build the prompts, pick and format the few-shot examples, clean the model's JSON, normalise the labels and call Ollama (`build_prompt`, `build_rag_prompt`, `sample_fewshot_examples`, `format_fewshot_block`, `clean_json`, `normalize_gt`, `normalize_gt_json_to_schema`, `image_to_base64`, `ollama_chat`); shorter re-writes of `clean_json` and `normalize_gt_json_to_schema`, and the helpers that normalise labels and compute metrics (`extract_density_letter`, `normalize_binary`, `normalize_suspicion`, `compute_metrics`), in the Colab notebooks of steps 3-4; the image-embedding and retrieval steps of `retrieval_index_and_cache/precompute_rag.py`; and parts of `preprocessing/vindr_preprocessor.py`. In the LLaVA-Med notebooks, `precompute_rag.py` and `vindr_preprocessor.py` each one names the upstream file, and usually the lines, beside it; in the Colab notebooks the same functions carry no marker. We credit the MammoWise authors (Jahangir, Khan, Sudheerkumar and Filkov, arXiv:2602.22462) for them.

**Mammo-CLIP** (Ghosh et al., CC BY-NC-SA 4.0) is likewise not included. Step 1 pins the commit that was upstream's latest during every GPU run (June-July 2026). Preprocessing was run in April against an earlier checkout (`f970cf2`); the encoder code and the VinDr annotation tables are identical in the two.
