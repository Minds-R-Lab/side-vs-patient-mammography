#!/usr/bin/env python3
"""
Supplementary post-hoc analyses requested by the reviewers of the
"Side-Level versus Patient-Level Evaluation in Four-View Mammography
Classification" manuscript.

Reads per_case_predictions.csv produced by benchmark_mammography.py and
computes:

  (1) Bootstrap 95% CIs on side-level and patient-level diagnosis AUC
      for every (backbone, fusion) configuration.  Bootstrap resamples
      patients within each fold; B = 2000 by default; percentile interval.

  (2) Corrected patient-level metrics under the consistent definition
          y_patient   = max(y_L, y_R)
          yhat_patient = 1[max(p_L, p_R) > 0.5]
      replacing the original "both-sides-correct" exact-match criterion
      that Reviewer 3 correctly flagged.

  (3) DeLong's paired AUC test on pooled side-level per-case scores for
      every pair of configurations -- a more powerful alternative to the
      5-fold Wilcoxon.

Outputs three CSV files in ./bootstrap_outputs/.
"""

import argparse
import ast
import os
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Lightweight AUC (avoids importing sklearn for speed parity)
# -----------------------------------------------------------------------------
def fast_auc(y, score):
    """Return ROC AUC with tie-correction (Mann-Whitney form)."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    # Mann-Whitney U via midranks
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty_like(order, dtype=float)
    # midrank
    s = score[order]
    n = len(s)
    i = 0
    cur = np.empty(n, dtype=float)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        cur[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    ranks[order] = cur
    sum_pos = ranks[y == 1].sum()
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


# -----------------------------------------------------------------------------
# DeLong's algorithm for paired AUC comparison
# -----------------------------------------------------------------------------
def _midrank(x):
    J = np.argsort(x, kind='mergesort')
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(N, dtype=float)
    out[J] = T
    return out


def delong_paired(y_true, score_a, score_b):
    """Two-sided p-value for H0: AUC_a == AUC_b on paired predictions."""
    y_true = np.asarray(y_true).astype(int)
    pos = y_true == 1
    neg = ~pos
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return float('nan'), float('nan'), 1.0
    aucs = np.empty(2, dtype=float)
    v01 = np.empty((2, m), dtype=float)
    v10 = np.empty((2, n), dtype=float)
    for r, sc in enumerate([score_a, score_b]):
        # midranks across all
        tz = _midrank(sc)
        tx = _midrank(sc[pos])
        ty = _midrank(sc[neg])
        aucs[r] = (tz[pos].sum() / m / n) - (m + 1.0) / (2.0 * n)
        v01[r] = (tz[pos] - tx) / n
        v10[r] = 1.0 - (tz[neg] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    # numpy.cov returns scalar for 1-D, here we have 2x2 because input is 2xN
    cov = sx / m + sy / n
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    from scipy.stats import norm
    p = 2.0 * (1.0 - norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(p)


# -----------------------------------------------------------------------------
# Bootstrap CI: resample patients within each fold, average fold AUCs, B times
# -----------------------------------------------------------------------------
def bootstrap_auc(per_fold, n_boot=2000, seed=42, ci=95):
    """per_fold: list of (score, label) tuples."""
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    K = len(per_fold)
    for b in range(n_boot):
        fold_aucs = []
        for sc, y in per_fold:
            n = len(y)
            idx = rng.integers(0, n, size=n)
            ys = y[idx]
            ss = sc[idx]
            if (ys == 0).all() or (ys == 1).all():
                continue
            fold_aucs.append(fast_auc(ys, ss))
        boots[b] = float(np.mean(fold_aucs)) if fold_aucs else float('nan')
    boots = boots[~np.isnan(boots)]
    lo = float(np.percentile(boots, (100 - ci) / 2))
    hi = float(np.percentile(boots, 100 - (100 - ci) / 2))
    return float(np.mean(boots)), lo, hi


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input',
        default='/sessions/optimistic-intelligent-pascal/mnt/Future_science_oa/codes/experiments/benchmark/per_case_predictions.csv')
    ap.add_argument('--outdir', default='./bootstrap_outputs')
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f'Reading {args.input}')
    df = pd.read_csv(args.input)
    df = df[df['task'] == 'diagnosis'].copy()
    print(f'  diagnosis rows: {len(df):,}')

    # Parse only the second probability (P(class 1)) -- str-slice trick first,
    # fall back to literal_eval if parsing fails.
    def parse_p1(s):
        try:
            return float(ast.literal_eval(s)[1])
        except Exception:
            return float('nan')

    print('  parsing probabilities (vectorised) ...')
    # Fast path: regex
    df['p_L1'] = df['prob_left'].str.extract(r',\s*([0-9eE\.\-\+]+)\s*\]')[0].astype(float)
    df['p_R1'] = df['prob_right'].str.extract(r',\s*([0-9eE\.\-\+]+)\s*\]')[0].astype(float)
    if df['p_L1'].isna().any():
        df.loc[df['p_L1'].isna(), 'p_L1'] = df.loc[df['p_L1'].isna(), 'prob_left'].apply(parse_p1)
    if df['p_R1'].isna().any():
        df.loc[df['p_R1'].isna(), 'p_R1'] = df.loc[df['p_R1'].isna(), 'prob_right'].apply(parse_p1)

    df['y_patient'] = np.maximum(df['true_left'], df['true_right']).astype(int)
    df['p_patient'] = np.maximum(df['p_L1'], df['p_R1'])
    df['yhat_patient'] = (df['p_patient'] > 0.5).astype(int)
    df['acc_corr'] = (df['yhat_patient'] == df['y_patient']).astype(int)

    configs = sorted(df.groupby(['backbone', 'fusion']).size().index.tolist())
    folds = sorted(df['fold'].unique().tolist())
    print(f'  {len(configs)} configurations, {len(folds)} folds')

    # ---------------- (1) Bootstrap CIs on AUC ----------------
    print(f'\n[1/3] Bootstrap 95% CIs on AUC (B = {args.n_boot}) ...')
    rows = []
    for backbone, fusion in configs:
        sub = df[(df.backbone == backbone) & (df.fusion == fusion)]
        # patient-level per fold
        pf_pat = []
        for f in folds:
            ff = sub[sub.fold == f]
            pf_pat.append((ff['p_patient'].values, ff['y_patient'].values.astype(int)))
        # side-level per fold (left and right pooled)
        pf_side = []
        for f in folds:
            ff = sub[sub.fold == f]
            sc = np.concatenate([ff['p_L1'].values, ff['p_R1'].values])
            y = np.concatenate([ff['true_left'].values, ff['true_right'].values]).astype(int)
            pf_side.append((sc, y))
        s_mean, s_lo, s_hi = bootstrap_auc(pf_side, n_boot=args.n_boot, seed=args.seed)
        p_mean, p_lo, p_hi = bootstrap_auc(pf_pat, n_boot=args.n_boot, seed=args.seed + 1)
        rows.append(dict(backbone=backbone, fusion=fusion,
                         side_auc=s_mean, side_lo=s_lo, side_hi=s_hi,
                         patient_auc=p_mean, patient_lo=p_lo, patient_hi=p_hi))
        print(f'  {backbone:>16s} | {fusion:>9s} | side {s_mean:.3f} [{s_lo:.3f}, {s_hi:.3f}] | '
              f'patient {p_mean:.3f} [{p_lo:.3f}, {p_hi:.3f}]')
    df_boot = pd.DataFrame(rows)
    df_boot.to_csv(outdir / 'bootstrap_auc_diagnosis.csv', index=False)
    print(f'  -> {outdir / "bootstrap_auc_diagnosis.csv"}')

    # ---------------- (2) Corrected patient-level metrics ----------------
    print('\n[2/3] Corrected patient-level metrics (any-malignancy definition) ...')
    rows = []
    for backbone, fusion in configs:
        sub = df[(df.backbone == backbone) & (df.fusion == fusion)]
        per = []
        per_orig = []
        for f in folds:
            ff = sub[sub.fold == f]
            y = ff['y_patient'].values.astype(int)
            yhat = ff['yhat_patient'].values.astype(int)
            score = ff['p_patient'].values
            try:
                auc = fast_auc(y, score)
            except Exception:
                auc = float('nan')
            acc = float((yhat == y).mean())
            tp = int(((yhat == 1) & (y == 1)).sum())
            fp = int(((yhat == 1) & (y == 0)).sum())
            fn = int(((yhat == 0) & (y == 1)).sum())
            tn = int(((yhat == 0) & (y == 0)).sum())
            sens = tp / (tp + fn) if (tp + fn) else float('nan')
            spec = tn / (tn + fp) if (tn + fp) else float('nan')
            f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float('nan')
            per.append((auc, acc, f1, sens, spec))
            # original "both correct"
            both = ((ff['true_left'] == ff['pred_left']) & (ff['true_right'] == ff['pred_right'])).mean()
            per_orig.append(both)
        arr = np.array(per)
        means = np.nanmean(arr, axis=0)
        stds = np.nanstd(arr, axis=0)
        rows.append(dict(
            backbone=backbone, fusion=fusion,
            auc_mean=means[0], auc_std=stds[0],
            acc_corrected_mean=means[1], acc_corrected_std=stds[1],
            f1_corrected_mean=means[2], f1_corrected_std=stds[2],
            sens_corrected_mean=means[3], sens_corrected_std=stds[3],
            spec_corrected_mean=means[4], spec_corrected_std=stds[4],
            acc_original_both_mean=float(np.mean(per_orig)),
            acc_original_both_std=float(np.std(per_orig)),
        ))
        print(f'  {backbone:>16s} | {fusion:>9s} | AUC {means[0]:.3f} | '
              f'corrected ACC {means[1]:.3f}  (orig "both-correct" ACC {np.mean(per_orig):.3f}) | '
              f'sens {means[3]:.3f}  spec {means[4]:.3f}')
    df_corr = pd.DataFrame(rows)
    df_corr.to_csv(outdir / 'corrected_patient_metrics_diagnosis.csv', index=False)
    print(f'  -> {outdir / "corrected_patient_metrics_diagnosis.csv"}')

    # ---------------- (3) DeLong paired AUC tests (side-level, pooled) ----
    print('\n[3/3] DeLong paired AUC tests on pooled side-level scores ...')
    cfg_data = {}
    for backbone, fusion in configs:
        sub = df[(df.backbone == backbone) & (df.fusion == fusion)].sort_values(['fold', 'patient_id']).reset_index(drop=True)
        sc = np.concatenate([sub['p_L1'].values, sub['p_R1'].values])
        y = np.concatenate([sub['true_left'].values, sub['true_right'].values]).astype(int)
        cfg_data[(backbone, fusion)] = (y, sc)
    ref_y = list(cfg_data.values())[0][0]
    aligned = all(np.array_equal(v[0], ref_y) for v in cfg_data.values())
    if not aligned:
        print('  WARNING: per-config label vectors differ; pairwise DeLong assumes paired predictions on the same patients/sides; results may be less precise.')

    pair_rows = []
    for (a, b) in combinations(configs, 2):
        ya, sa = cfg_data[a]
        yb, sb = cfg_data[b]
        if not np.array_equal(ya, yb):
            continue
        auc_a, auc_b, p = delong_paired(ya, sa, sb)
        pair_rows.append(dict(
            backbone_a=a[0], fusion_a=a[1],
            backbone_b=b[0], fusion_b=b[1],
            auc_a=auc_a, auc_b=auc_b,
            delta=auc_a - auc_b, p_delong=p,
        ))
    df_pair = pd.DataFrame(pair_rows).sort_values('p_delong').reset_index(drop=True)
    df_pair.to_csv(outdir / 'delong_pairwise_diagnosis.csv', index=False)
    print(f'  total pairs: {len(df_pair)}')
    print(f'  -> {outdir / "delong_pairwise_diagnosis.csv"}')

    # ---------------- summary ----------------
    cnn = {'resnet18', 'resnet50', 'efficientnet_b0', 'densenet121', 'convnext_tiny'}
    df_pair['kind'] = df_pair.apply(
        lambda r: 'CNN-ViT' if (r.backbone_a == 'vit_b16') ^ (r.backbone_b == 'vit_b16')
        else ('ViT-ViT' if r.backbone_a == r.backbone_b == 'vit_b16' else 'CNN-CNN'),
        axis=1)
    print('\n=== Summary ===')
    print(f'Pairs with DeLong p < 0.05:   {(df_pair.p_delong < 0.05).sum()} / {len(df_pair)}')
    print(f'Pairs with DeLong p < 0.001:  {(df_pair.p_delong < 0.001).sum()} / {len(df_pair)}')
    cv = df_pair[df_pair.kind == 'CNN-ViT']
    cc = df_pair[df_pair.kind == 'CNN-CNN']
    print(f'CNN-vs-ViT  n={len(cv):>2d}  p<0.05: {(cv.p_delong < 0.05).sum():>2d}  '
          f'min p={cv.p_delong.min():.2g}  median p={cv.p_delong.median():.2g}')
    print(f'CNN-vs-CNN  n={len(cc):>2d}  p<0.05: {(cc.p_delong < 0.05).sum():>2d}  '
          f'min p={cc.p_delong.min():.2g}  median p={cc.p_delong.median():.2g}')
    print(f'\nMean side-vs-patient AUC gap (bootstrap means):  '
          f'{(df_boot.side_auc - df_boot.patient_auc).mean():.3f}')
    print(f'Range: [{(df_boot.side_auc - df_boot.patient_auc).min():.3f}, '
          f'{(df_boot.side_auc - df_boot.patient_auc).max():.3f}]')
    print(f'Mean original (both-correct) ACC:  {df_corr.acc_original_both_mean.mean():.3f}')
    print(f'Mean corrected ACC:                {df_corr.acc_corrected_mean.mean():.3f}')


if __name__ == '__main__':
    main()
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                