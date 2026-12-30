# FieldLiteViT

Code, data splits and per-image predictions for the paper

> **A Lightweight Hybrid Vision Transformer for Lab-to-Field Plant Disease Recognition: A Leakage-Audited Study**
> [Author names]. Submitted, 2026.

Plant disease models trained on PlantVillage usually score above 99% on PlantVillage test images and fail on field photographs. This repository trains a small MobileViT-S model only on lab images and tests it on PlantDoc field images that it has never seen, with no PlantDoc labels used at any point. Two parts, both built from the leaf masks PlantVillage already provides, do the work:

- **SPBR** (symptom-preserving background randomisation): each leaf is pasted onto a random texture, and smartphone-like capture noise is added.
- **BAP** (background-attention penalty): a loss term that penalises class evidence falling outside the leaf.

Everything is evaluated under a seven-step leakage protocol (near-duplicate grouping, group-wise splits, cross-dataset de-duplication).

## Main results (seed 0)

| Model | Params (M) | PlantVillage macro-F1 | PlantDoc pool macro-F1 | PlantDoc official test |
|---|---|---|---|---|
| MobileViT-S, standard training | 4.95 | 99.51 | 16.27 | 20.16 |
| ResNet-50, standard training | 23.56 | 99.49 | 19.65 | 26.19 |
| ViT-B/16, standard training | 85.82 | 99.82 | 19.21 | 21.91 |
| **FieldLiteViT (MobileViT-S + SPBR + BAP + KD)** | 4.95 | 99.50 | **24.86** | **32.32** |

FieldLiteViT beats every one of ten baselines on the PlantDoc pool (paired bootstrap and McNemar, Holm-corrected, all p < 0.001). Background randomisation gives the field gain. The penalty moves class evidence onto the leaf. Distillation adds no measurable gain. Post-training INT8 removes the field gain, so we recommend deploying in FP32 (20 MB, about 45 ms per image on one CPU thread). The paper reports all numbers and their limits.

## Check the paper's numbers in five minutes (no GPU, no datasets)

```bash
pip install numpy pandas scipy
python analysis/paper_stats.py            # about 30 s; writes results/paper_numbers.md and results/tables/*.csv
```

`analysis/paper_stats.py` reads the saved per-image predictions in `results/runs/` and recomputes:

- every macro-F1 score;
- all bootstrap confidence intervals (10,000 resamples), McNemar tests and Holm corrections;
- the per-crop table;
- the equal-coverage abstention comparison;
- the random-split leakage check.

Calibration, explanation and cost numbers are read from the `metrics_*.json` files saved next to each run.

## Repository layout

```
config.py            label space (27 classes shared by PlantVillage and PlantDoc) and model registry
prepare_data.py      leakage protocol L1-L7, writes split CSVs and splits/leakage_audit.json
phash.py             rotation-invariant perceptual hashing and union-find grouping
data.py              datasets, SPBR (background randomisation + capture simulation), generic recipes
losses.py            background-attention penalty (BAP) and distillation loss
models.py            timm model wrappers that also return the class activation map
train.py             training (CE + optional KD + optional BAP), early stopping on PlantVillage validation
evaluate.py          macro-F1, ECE, AURC, abstention; saves per-image predictions
explain.py           Grad-CAM scores on PlantDoc boxes: energy-in-box, pointing game, deletion AUC
fewshot.py           frozen-feature few-shot transfer to iCassava (linear probe, nearest prototype)
export_bench.py      ONNX export, INT8 quantisation, ONNX evaluation, CPU latency and memory
metrics.py           metric and statistics helpers
make_figures.py      confusion matrices and Grad-CAM grids
run_all.sh           every training and evaluation run in the paper, in order
analysis/paper_stats.py   recomputes the reported numbers from results/
tools/relocate_splits.py  points the released split files at your copy of the datasets
splits/              released split files (paths relative to DATA_ROOT) and the leakage audit
results/runs/        metrics and per-image predictions of every reported run (no checkpoints)
results/int8/        ONNX evaluation and CPU benchmark results
notebooks/           the Kaggle and Colab notebooks that produced the results
docs/figures/        Figs. 2, 3 and S1 of the paper
tests/               synthetic-data test of the leakage protocol
```

## Reproduce from scratch

### 1. Environment

Python 3.10 or newer, and one GPU with 16 GB (we used an NVIDIA Tesla T4 on Kaggle).

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python tests/test_pipeline.py      # checks the leakage protocol on synthetic images
```

### 2. Data

Download each dataset into one folder, here called `/data`:

| Dataset | Source | Folder under `/data` |
|---|---|---|
| PlantVillage, **original release** (colour and segmented) | github.com/spMohanty/PlantVillage-Dataset | `PlantVillage-Dataset/raw/{color,segmented}` |
| PlantDoc, classification | github.com/pratikkayal/PlantDoc-Dataset | `PlantDoc-Dataset/{train,test}` |
| PlantDoc, detection (boxes, used only to score explanations) | github.com/pratikkayal/PlantDoc-Object-Detection-Dataset | `PlantDoc-Object-Detection-Dataset` |
| iCassava 2019 (few-shot transfer only) | TensorFlow Datasets `cassava`, exported as `{train,validation,test}/<class>/` | `cassava2019` |
| Describable Textures Dataset (backgrounds) | robots.ox.ac.uk/~vgg/data/dtd | `dtd/images` |

Do **not** use the Kaggle "New Plant Diseases Dataset (Augmented)" mirror. It contains rotated and flipped copies of the same leaves.

Then point the released splits at your data:

```bash
python tools/relocate_splits.py --data_root /data --out splits_local
```

These are the exact splits used in the paper. To rebuild them from scratch instead, run `prepare_data.py` (see the `data` block of `run_all.sh`). It also writes the iCassava split files and the hash contact sheets (Fig. S1).

### 3. Train and evaluate

```bash
DATA=/data bash run_all.sh                    # everything, about 45-50 T4 GPU-hours
STAGE=main DATA=/data bash run_all.sh         # or one block: data | baselines | main | ablations | controls | int8 | stats
```

Each run writes `best.pt`, `train_log.json`, `metrics_*.json` and `preds_*.npz` to `runs/<name>/seed0/`. Copy those folders into `results/runs/` and run `python analysis/paper_stats.py` to compare your numbers with ours.

On Kaggle, use the notebooks in `notebooks/` (see `notebooks/README.md`). Run them with **Save Version → Save & Run All (Commit)**, not in the interactive editor, which stops long runs.

### Settings used in the paper

| Setting | Value |
|---|---|
| Input | 224 × 224, ImageNet normalisation, test images resized without a centre crop |
| Optimiser | AdamW, weight decay 0.05, batch 64, label smoothing 0.1 |
| Learning rate | 5e-4 (2e-4 for ConvNeXt-Tiny, standard and teacher; 5e-5 for ViT-B/16), 5 warm-up epochs, cosine decay |
| Epochs | up to 30, early stopping on PlantVillage validation macro-F1, patience 7 |
| SPBR | background probability 0.7, DTD textures, mask feathering σ = 2 px, hue jitter capped at ±0.02 |
| BAP | λ = 0.5 on the last-layer CAM (7 × 7) |
| Distillation | T = 4, α = 0.5, ConvNeXt-Tiny teacher trained with SPBR + BAP |
| INT8 | ONNX Runtime static QDQ, per-channel weights, 512 PlantVillage training images for calibration |
| Latency | ONNX Runtime CPU, 200 runs after 20 warm-up runs, 1 and 4 threads |
| Seed | 0 (one run per configuration) |

None of these settings was tuned on PlantDoc or iCassava. Early stopping, temperature scaling and INT8 calibration use PlantVillage data only.

## Where each result in the paper comes from

| Paper | Files |
|---|---|
| Tables 2-4 (datasets, label space, leakage audit) | `splits/leakage_audit.json`, `config.py` |
| Tables 6-8 (in-domain, cross-domain, paired tests) | `results/runs/*/seed0/preds_*.npz` → `analysis/paper_stats.py` |
| Table 9 (per-crop) | `analysis/paper_stats.py` |
| Table 10 (iCassava few-shot) | `results/runs/*/seed0/metrics_cassava_fewshot.json` |
| Table 11 (calibration, abstention) | `results/runs/*/seed0/metrics_pd_pool.json`, `analysis/paper_stats.py` (equal coverage) |
| Table 12 (explanations) | `results/runs/*/seed0/metrics_xai_pd.json`, `metrics_pv_test.json` (`bg_reliance`) |
| Table 13 (size, latency) | `results/runs/*/seed0/cost.json`, `results/int8/bench_*.json` |
| Table 14 (ablation, plain backgrounds) | `results/runs/abl_*`, `analysis/paper_stats.py` |
| Table 15 (INT8) | `results/int8/` (entropy and FP32 predictions). The MinMax rows come from the run log of notebook 03; their prediction files were not kept. |
| Section 6.1 (random split) | `results/runs/pv27random_mobilevit_s_std`, `splits/pv27random_*.csv` |

`results/runs/vit_b16_lr5e-4_diverged` is the ViT-B/16 run at the shared learning rate, which collapsed after one epoch. It is kept for transparency and is not used in the paper's tables.

## Known limits

- One training run per configuration. Re-running the same settings on a GPU changed PlantDoc macro-F1 by 1-2 points.
- Latency was measured on a cloud CPU, not on phones or single-board computers.
- Explanation scores use Grad-CAM at the same layer that BAP trains, so part of their gain is built in. Deletion AUC, which BAP does not target, did not improve.
- Model checkpoints are not included (about 20 MB to 110 MB each). Ask the authors, or retrain with `run_all.sh`.

## Using the method on other crops

SPBR and BAP need only a leaf (or object) mask per training image and a pool of background textures. To apply them to another lab dataset:

1. Write split CSVs with the columns `path, mask_path, mask_ok, label, group`.
2. Add the class list to `config.py`.
3. Train with `--cs --br --bap 0.5`.

Use `prepare_data.py` as a template for the near-duplicate grouping, and always keep a test set from a different source.

## Licence and citation

Code: MIT (see `LICENSE`). The datasets keep their own licences; please cite their authors. If you use this work, please cite the paper (see `CITATION.cff`).
