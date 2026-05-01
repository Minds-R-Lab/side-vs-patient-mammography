# Side-Level versus Patient-Level Evaluation in Four-View Mammography Classification

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-under%20review-orange)](#citing-this-work)
[![CMMD](https://img.shields.io/badge/dataset-CMMD-lightgrey)](https://www.cancerimagingarchive.net/collection/cmmd/)

Reference implementation, per-case predictions, and post-hoc statistical reanalysis for:

> **M. A. Mabrok.** *Side-Level versus Patient-Level Evaluation in Four-View Mammography Classification: A Comprehensive Benchmark on the CMMD Dataset.* (under review, 2026.)

This repository contains everything needed to reproduce every table, figure, and statistical test in the manuscript, plus the bootstrap confidence intervals and DeLong paired AUC tests added during revision. It also contains the saved per-case predictions for all 16 (backbone, fusion) configurations on both the binary diagnosis task and the five-class BI-RADS task — so anyone can run new statistical analyses on the model outputs without re-training.

---

## Table of contents

1. [What the paper shows](#what-the-paper-shows)
2. [Repository layout](#repository-layout)
3. [Quick start (no GPU, ~30 seconds)](#quick-start-no-gpu-30-seconds)
4. [Reproducing the full benchmark (GPU, 24–48 hours)](#reproducing-the-full-benchmark-gpu-2448-hours)
5. [Reproducing every figure and table in the paper](#reproducing-every-figure-and-table-in-the-paper)
6. [Data dictionaries](#data-dictionaries)
7. [Troubleshooting](#troubleshooting)
8. [Frequently asked questions](#frequently-asked-questions)
9. [Citing this work](#citing-this-work)
10. [License](#license)
11. [Contact](#contact)

---

## What the paper shows

The paper makes three connected claims, with the central object being how *evaluation methodology* — not architecture — drives the headline performance numbers reported in mammography classification.

**1. Side-level AUC exceeds patient-level AUC by 17.5 percentage points on average.** This gap is several times larger than any architectural difference between CNN backbones in our benchmark, and it would lead a reader comparing two studies that report different granularities to severely misjudge their relative performance.

**2. The standard probability-averaging aggregation rule for patient-level multi-class BI-RADS is mathematically incompatible with the prevailing label rule under bilateral asymmetry.** Every configuration we evaluated returns macro-AUC of *exactly* 0.000 under (label = `max(y_L, y_R)`, score = mean of probability vectors). This is a property of the metric, not of the models; we propose three concrete alternatives in §5.5 of the paper and implement two of them in `scripts/bootstrap_and_delong.py`.

**3. CMMD is a biopsy-confirmed diagnostic enrichment cohort, not a screening cohort.** The four-view subset is 96.2 % malignant at the patient level, which is several orders of magnitude above population screening prevalence. Absolute AUC and accuracy reported on CMMD therefore characterise discriminative ability under enrichment, not deployment value at screening; clinical claims must be validated under realistic prevalence (we work this out explicitly in §5.6 of the paper).

The benchmark itself spans **6 backbones × 3 fusion strategies = 21 configurations** (16 of which trained successfully across both tasks), evaluated with **5-fold patient-level stratified cross-validation**.

| Family | Backbones |
|---|---|
| CNN | ResNet-18, ResNet-50, EfficientNet-B0, DenseNet-121, ConvNeXt-Tiny |
| Transformer | ViT-B/16 |

| Fusion | Description |
|---|---|
| `concat` | concatenate the four GAP-pooled view features |
| `bilateral` | concatenate per-side averages and the absolute asymmetry vector |
| `crossview` | inject multi-head cross-attention at the penultimate layer (ResNet-family only) |

---

## Repository layout

```
side-vs-patient-mammography/
├── README.md                                # this file
├── LICENSE                                  # MIT
├── CITATION.cff                             # citation metadata
├── .gitignore
├── benchmark_mammography.py                 # full benchmark (GPU, 24–48 h)
├── scripts/
│   └── bootstrap_and_delong.py              # post-hoc reanalysis (no GPU, ~30 s)
├── data/
│   ├── per_case_predictions.csv             # 22.6 k rows of per-case probabilities
│   ├── per_fold_results.csv                 # per-fold AUC/ACC/F1/Sens/Spec
│   ├── summary_results.csv                  # mean ± std across folds
│   ├── statistical_tests.csv                # 5-fold Wilcoxon pairwise tests
│   ├── bootstrap_auc_diagnosis.csv          # bootstrap 95% CIs (revision)
│   ├── corrected_patient_metrics_diagnosis.csv
│   └── delong_pairwise_diagnosis.csv        # DeLong paired AUC tests (revision)
└── figures/
    ├── plot1_grouped_bars_diagnosis.png     # Fig. 2 in the paper
    ├── plot1_grouped_bars_birads.png
    ├── plot2_radar_diagnosis.png
    ├── plot2_radar_birads.png
    ├── plot3_boxplots_diagnosis.png         # Fig. 3 in the paper
    ├── plot3_boxplots_birads.png
    ├── plot4_heatmap_diagnosis.png
    ├── plot4_heatmap_birads.png
    ├── plot5_confusion_diagnosis.png
    ├── plot5_confusion_birads.png
    ├── plot6_side_vs_patient_diagnosis.png  # Fig. 1 in the paper
    ├── plot6_side_vs_patient_birads.png
    ├── plot7_training_curves_diagnosis.png
    ├── plot7_training_curves_birads.png
    ├── plot8_significance_diagnosis.png
    └── plot8_significance_birads.png
```

---

## Quick start (no GPU, ~30 seconds)

You do **not** need the CMMD dataset or a GPU to reproduce the statistical claims of the paper — every per-case probability is saved in `data/per_case_predictions.csv` and the entire reanalysis runs in a few seconds on a laptop.

```bash
# Clone (or download as ZIP)
git clone https://github.com/Minds-R-Lab/side-vs-patient-mammography.git
cd side-vs-patient-mammography

# Install minimal dependencies
pip install numpy pandas scipy

# Reproduce all post-hoc revision analyses
python scripts/bootstrap_and_delong.py \
    --input data/per_case_predictions.csv \
    --outdir data \
    --n_boot 2000
```

This regenerates `bootstrap_auc_diagnosis.csv`, `corrected_patient_metrics_diagnosis.csv`, and `delong_pairwise_diagnosis.csv`, and prints the headline numbers cited in the paper:

```
Mean side-vs-patient AUC gap (bootstrap means):  0.175
Range: [0.127, 0.220]
Mean original (both-correct) ACC:  0.843
Mean corrected ACC:                0.932
DeLong p < 0.05:   77 / 120
DeLong p < 0.001:  56 / 120
CNN-vs-ViT  n=39  p<0.05: 39  min p=0     median p=0
CNN-vs-CNN  n=78  p<0.05: 38  min p=4.6e-10  median p=0.062
```

---

## Reproducing the full benchmark (GPU, 24–48 hours)

If you want to retrain every model from scratch, you'll need:

- A CUDA-capable GPU with at least 12 GB of VRAM (we used a single RTX 3090).
- Python 3.10+ with PyTorch 2.x and torchvision.
- The CMMD dataset, downloaded from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/cmmd/) and pre-converted to per-patient `.npy` files.

### 1. Prepare the dataset

CMMD is published as DICOM. Convert it to one folder per patient containing four NumPy arrays. The expected layout is:

```
~/datasets/cmmd_data/
├── D1-0001/
│   ├── L_CC.npy
│   ├── L_MLO.npy
│   ├── R_CC.npy
│   └── R_MLO.npy
├── D1-0002/
│   ├── L_CC.npy
│   └── ...
└── ...
```

Each `.npy` file is a 2-D array of unsigned-integer pixel intensities at the dataset's native resolution; the benchmark performs per-image min–max normalisation and resizes to 384 × 384 internally, so no preprocessing is required at this stage.

The full CMMD release contains roughly 1,360 patients but the benchmark restricts to the 706 patients with all four views available. There is no separate "split" file — `benchmark_mammography.py` constructs five stratified folds reproducibly from the patient labels with `seed=42`.

### 2. Install dependencies

```bash
pip install "torch>=2.0" "torchvision>=0.15" "scikit-learn>=1.2" "scipy>=1.10" \
            "matplotlib>=3.6" "tqdm>=4.65" "pandas>=1.5" "numpy>=1.24"
```

### 3. Run the full benchmark

```bash
python benchmark_mammography.py \
    --data_root ~/datasets/cmmd_data \
    --output_dir experiments/benchmark \
    --models all \
    --fusions all \
    --tasks both \
    --folds 5 \
    --epochs 50 \
    --batch_size 8 \
    --lr 1e-4 \
    --patience 15 \
    --image_size 384 \
    --seed 42
```

All flags shown above are the defaults and exactly match the paper. Total runtime is roughly 24–48 GPU-hours; checkpoints, per-fold metrics, plots, and per-case predictions are written under `experiments/benchmark/`.

### 4. Smoke-test (a few minutes)

If you just want to verify everything wires up end-to-end before committing GPU time:

```bash
python benchmark_mammography.py \
    --data_root ~/datasets/cmmd_data \
    --output_dir experiments/benchmark_smoke \
    --models resnet18 \
    --fusions concat \
    --tasks diagnosis \
    --folds 2 \
    --epochs 2
```

### 5. Regenerate plots from saved results

If you already have `experiments/benchmark/benchmark_results.json` (e.g., the one we provide), every figure can be regenerated without retraining:

```bash
python benchmark_mammography.py \
    --output_dir experiments/benchmark \
    --plots_only
```

---

## Reproducing every figure and table in the paper

| Item | Where it lives | How to regenerate |
|---|---|---|
| **Title page, Abstract** | manuscript only | n/a |
| **Table 1** (cross-tab of diagnosis × BI-RADS) | hand-written in the manuscript | derived from CMMD label distribution; no code |
| **Table 2** (side-level diagnosis) | `data/summary_results.csv` rows where `task=diagnosis, level=side` | filter rows in `summary_results.csv` |
| **Table 3** (patient-level diagnosis, *corrected*) | `data/corrected_patient_metrics_diagnosis.csv` | `python scripts/bootstrap_and_delong.py` |
| **Table 4** (side − patient AUC gap, Δ) | `data/summary_results.csv` (compute Δ pivot) | join side and patient rows on (backbone, fusion), subtract |
| **Table 5** (side-level BI-RADS) | `data/summary_results.csv` rows where `task=birads, level=side` | as for Table 2 |
| **Tables 6–8** (per-case error analysis) | `data/per_case_predictions.csv` | small pandas script (see `scripts/bootstrap_and_delong.py` for patterns) |
| **Supplementary Table** (bootstrap CIs) | `data/bootstrap_auc_diagnosis.csv` | `python scripts/bootstrap_and_delong.py --n_boot 2000` |
| **Figure 1** (pipeline) | manuscript only (TikZ) | n/a |
| **Figure 2** (side vs patient scatter) | `figures/plot6_side_vs_patient_diagnosis.png` | `python benchmark_mammography.py --output_dir experiments/benchmark --plots_only` |
| **Figure 3** (grouped bars) | `figures/plot1_grouped_bars_diagnosis.png` | as above |
| **Figure 4** (boxplots) | `figures/plot3_boxplots_diagnosis.png` | as above |

The `figures/` directory contains all 16 plots that `benchmark_mammography.py` produces (8 plot types × 2 tasks). The paper uses three of them (Figures 2–4 above); the others are available for the supplementary material or downstream analyses.

---

## Data dictionaries

### `data/per_case_predictions.csv` (22,592 rows × 14 cols, ~4.8 MB)

This is the most reusable artefact in the repository. Each row is one patient × one (backbone, fusion) configuration × one fold × one task, and the row contains the full predicted probability vector for both sides.

| Column | Type | Description |
|---|---|---|
| `backbone` | str | one of `resnet18`, `resnet50`, `efficientnet_b0`, `densenet121`, `convnext_tiny`, `vit_b16` |
| `fusion` | str | one of `concat`, `bilateral`, `crossview` |
| `task` | str | one of `diagnosis` (binary), `birads` (5-class) |
| `fold` | int | 0–4 |
| `patient_id` | str | CMMD patient identifier, e.g. `D1-0021` |
| `true_left` | int | ground-truth label for the left breast (0/1 for diagnosis; 0–4 for BI-RADS) |
| `pred_left` | int | argmax prediction for the left breast |
| `true_right` | int | ground-truth label for the right breast |
| `pred_right` | int | argmax prediction for the right breast |
| `left_correct` | bool | `pred_left == true_left` |
| `right_correct` | bool | `pred_right == true_right` |
| `patient_correct` | bool | both `left_correct` and `right_correct` (the original "exact-match" criterion; *not* the corrected any-malignancy criterion — see paper §3.6.3) |
| `prob_left` | str | JSON-encoded list of class probabilities for the left breast (length 2 for diagnosis, length 5 for BI-RADS) |
| `prob_right` | str | as above for the right breast |

Loading example:

```python
import pandas as pd, ast, numpy as np

df = pd.read_csv("data/per_case_predictions.csv")
df_diag = df[df.task == "diagnosis"].copy()
df_diag["p_L_malignant"] = df_diag["prob_left"].apply(lambda s: ast.literal_eval(s)[1])
df_diag["p_R_malignant"] = df_diag["prob_right"].apply(lambda s: ast.literal_eval(s)[1])

# Patient-level malignancy probability under any-malignancy semantics
df_diag["p_patient"] = np.maximum(df_diag.p_L_malignant, df_diag.p_R_malignant)
df_diag["y_patient"] = np.maximum(df_diag.true_left, df_diag.true_right)
```

### `data/per_fold_results.csv`

Per-fold metrics for every configuration on every task. Columns: `backbone, fusion, task, fold, level, metric, value, n_params` where `level ∈ {side, patient}` and `metric ∈ {auc, acc, f1, sens, spec}`.

### `data/summary_results.csv` (385 rows)

Aggregated mean ± std across the five folds. Same schema as `per_fold_results.csv` but `value` is replaced by `mean` and `std`.

### `data/statistical_tests.csv`

5-fold Wilcoxon signed-rank tests for every pair of configurations. Note that this test has a minimum achievable p-value of 0.0625 with 5 folds, which is the limitation we address with the DeLong table below.

### `data/delong_pairwise_diagnosis.csv` (120 rows)

DeLong paired AUC tests on pooled side-level per-case scores for the diagnosis task. Columns: `backbone_a, fusion_a, backbone_b, fusion_b, auc_a, auc_b, delta, p_delong, kind`. `kind` is one of `CNN-CNN`, `CNN-ViT`, `ViT-ViT` (auto-derived).

### `data/bootstrap_auc_diagnosis.csv` (16 rows)

Bootstrap 95 % confidence intervals on diagnosis AUC. Columns: `backbone, fusion, side_auc, side_lo, side_hi, patient_auc, patient_lo, patient_hi`. Default `B = 2000` bootstraps; resampling resamples patients within each fold then averages fold-level AUCs.

### `data/corrected_patient_metrics_diagnosis.csv` (16 rows)

Patient-level metrics computed under the *corrected* any-malignancy definition `yhat_patient = 1[max(p_L, p_R) > 0.5]` against `y_patient = max(y_L, y_R)`. The `acc_original_both_*` columns retain the original "both-sides-correct" exact-match criterion for comparison.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'sklearn'`** — install scikit-learn alongside the other dependencies. The reanalysis script (`scripts/bootstrap_and_delong.py`) avoids sklearn deliberately and only needs `numpy pandas scipy`, but the main benchmark needs sklearn for `StratifiedKFold` and the metric functions.

**`CUDA out of memory`** — drop `--batch_size` from 8 to 4. The batch size matters mainly for the larger backbones (ConvNeXt-Tiny, ViT-B/16). For ViT specifically you may also want to add `--num_workers 2` to reduce CPU memory pressure.

**`Swin-Tiny failed entirely`** — this is expected and reported in the paper (§4.1). torchvision's Swin-T does not expose intermediate spatial features in a layer-extractable form that our cross-view attention can hook into. ConvNeXt-Tiny + cross-view fails for a similar reason. We documented these as the "16 of 21" successful configurations.

**Bootstrap CIs differ slightly from the paper** — the bootstrap is seeded (`--seed 42`) but the exact percentile interval depends on `--n_boot`. The paper uses `--n_boot 2000`; smaller values are faster but produce slightly noisier intervals.

**Plots look different to those in the paper** — `benchmark_mammography.py --plots_only` reads from the saved `benchmark_results.json` in `--output_dir`. If you regenerate the plots from a partial run (e.g., a smoke test that only trained one configuration), they will obviously look different. Use the full saved benchmark output to reproduce the paper figures exactly.

**`pdflatex` errors when compiling the manuscript** — the manuscript uses `interact.cls` (Taylor & Francis); ensure that file is in the same folder as the `.tex` source. The revision adds `xcolor`, `ulem`, `url`, and `tikz`, all of which are in TeX Live's standard distribution.

---

## Frequently asked questions

**Why isn't the CMMD dataset itself in this repo?**
TCIA distributes CMMD under its own data-use agreement; we are not allowed to redistribute it. The repository contains the model outputs for our trained configurations, which is the artefact most useful for downstream methodological work, but the input images must be obtained directly from TCIA.

**Why did you keep `patient_correct` in `per_case_predictions.csv` if it's the wrong definition?**
For transparency. `patient_correct` is exactly what `benchmark_mammography.py` wrote to disk in the original run; it is the strict "both sides correctly classified" exact-match criterion that Reviewer 3 correctly identified as inconsistent with the patient-level AUC definition. We retain it in the file so that anyone can verify the discrepancy and reproduce both the original and the corrected numbers. The corrected metrics under any-malignancy semantics are in `corrected_patient_metrics_diagnosis.csv`.

**Why no per-case predictions for BI-RADS in the bootstrap/DeLong scripts?**
The headline statistical tests in the paper concern the diagnosis task (binary), where AUC is well-defined per-side and per-patient. For BI-RADS we deliberately demonstrate that the standard probability-averaging aggregation rule produces a degenerate AUC under bilateral asymmetry; computing further statistics on a degenerate metric would be misleading. `per_case_predictions.csv` does include the BI-RADS predictions, however, so anyone who wants to apply one of the alternative aggregators proposed in §5.5 (decision-level max-class, per-class max-pooling, or direct patient-level training) can do so.

**How were hyperparameters chosen?**
They were fixed in advance based on standard practice for fine-tuning ImageNet-pretrained backbones on small medical-imaging datasets (AdamW, lr 1e-4, weight decay 0.1, cosine schedule, batch size 8, 50 epochs with patience 15). No cross-validation-based hyperparameter search was performed. This is now stated explicitly in §3.5 of the paper.

**Why 384 × 384?**
Because all six pretrained backbones in our comparison support this resolution natively, which keeps the architectural comparison fair. We acknowledge in §3.1.2 and §5.7 of the paper that this resolution may attenuate microcalcification-level features and that higher-resolution or multi-scale pipelines could yield improved absolute performance. The central object of the paper — the side-vs-patient evaluation gap — is a property of the protocol, not of the resolution.

**Why is horizontal flipping applied per-view rather than per-patient?**
This is the default behaviour of `torchvision.transforms.RandomHorizontalFlip`, and we did not override it. We acknowledge in §3.1.2 and §5.7 that this is suboptimal for the bilateral-fusion arm (it disrupts the left/right correspondence), and we recommend per-patient (coherent) flipping or no flipping for future work. Crucially, independent flipping would *attenuate* rather than inflate the bilateral-fusion benefit, so the small advantage we report for bilateral fusion is conservative.

**Can I cite this work even though it's under review?**
Yes — please cite the GitHub repository directly (use `CITATION.cff`, which is GitHub-aware) and reference the manuscript as "under review". Once the paper is accepted we will update `CITATION.cff` with the journal citation and mint a Zenodo DOI for this repository as a permanent archival reference.

---

## Pushing this repository

Two helper scripts are included for the first push:

- `push.sh` for Linux, macOS, and Git Bash on Windows
- `push.bat` for native Windows command prompt

Both scripts initialise the local repo, commit all files, set the remote to `https://github.com/Minds-R-Lab/side-vs-patient-mammography.git`, and push to `main`. They never embed credentials; on the first push, GitHub will prompt for your username and a Personal Access Token (PAT), which your OS keychain will remember thereafter.

Security checklist before first push:

1. Create an **empty** repository on GitHub at the URL above (no README, no LICENSE — the scripts add those).
2. Generate a fresh PAT at <https://github.com/settings/tokens> with the `repo` scope and an expiration date.
3. **Never paste a PAT into a chat, an email, a screenshot, or any document.** Any token that has touched a transcript should be revoked immediately.

---

## Citing this work

If you use this code, the per-case predictions, or the analysis scripts, please cite:

```bibtex
@article{mabrok2026sidevpatient,
  title   = {Side-Level versus Patient-Level Evaluation in Four-View Mammography Classification:
             A Comprehensive Benchmark on the {CMMD} Dataset},
  author  = {Mabrok, Mohamed A.},
  year    = {2026},
  note    = {Under review.},
  url     = {https://github.com/Minds-R-Lab/side-vs-patient-mammography},
}
```

A `CITATION.cff` file is provided at the repository root; GitHub will surface a "Cite this repository" button automatically.

---

## License

The code, analysis scripts, per-case predictions, and figures in this repository are released under the [MIT License](LICENSE).

The CMMD dataset itself is **not** included or redistributed; it is publicly available through [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/cmmd/) under its own data-use agreement.

---

## Contact

**Mohamed A. Mabrok**
Department of Mathematics and Statistics, Qatar University
Email: `m.a.mabrok@qu.edu.qa`

Issues, pull requests, and questions are welcome via the GitHub issue tracker.
