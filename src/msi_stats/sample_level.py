"""
Sample-level analysis (MetaboAnalyst-style): one row per tissue/sample, compared between
experimental groups.

Why this exists next to the per-pixel pipeline: pixels of the same tissue are not independent
biological replicates, so when the question is "does condition A differ from condition B?"
the replicate is the TISSUE, not the pixel. This command takes each tissue's average
intensity per m/z from the SCiLS average file (one value per m/z per region/tissue), groups
the tissues by experimental condition, and runs the kind of workflow MetaboAnalyst's
"Statistics [one factor]" module runs on a samples x features table:

  1. Sample x m/z matrix from the average file; missing / non-positive values replaced by
     1/5 of the minimum positive value of that m/z (MetaboAnalyst's default). The raw table
     is also written in MetaboAnalyst's upload format (Sample, Group, features...) so the
     same data can be cross-checked there.
  2. log2(x + pseudocount) + auto-scaling (same normalization as the per-pixel pipeline).
  3. Univariate: per-m/z one-way ANOVA (t-test with 2 groups; --test kruskal for
     Kruskal-Wallis, the default of the per-pixel `fdr`) + Benjamini-Hochberg FDR, with eta²
     (eta²-H for Kruskal-Wallis) effect size and Tukey HSD post-hoc; per pair of groups a
     t-test (equal variances) + fold change (ratio of group means on the data before
     log/scaling) and a volcano plot with MetaboAnalyst's defaults (FC ≥ 2, raw p < 0.1;
     --volcano-p-type fdr for FDR q-values instead); per group, markers vs all the other
     groups (log2FC + t-test + FDR, the sample-level counterpart of `region-markers`).
  4. Multivariate: PCA (score plots PC1/PC2 and PC1/PC3 with group ellipses, scree, loading
     plot) + statistics on the PCA scores as in `analyze` (one-way ANOVA + eta² + Tukey HSD
     per PC, MANOVA on the first PCs) + PERMANOVA on the whole scaled data; PLS-DA with leave-one-out cross-validation (accuracy, Q2), permutation
     test and VIP scores.
  5. Clustering/visualization: hierarchically clustered heatmap (Euclidean, Ward), sample
     correlation heatmap, box plots of the top m/z, K-means (k = number of groups) compared
     with the real groups.
  6. Random Forest (500 trees, mtry 7, as in the MetaboAnalystR tutorial): out-of-bag
     classification error and variable importance (mean decrease in Gini impurity).
  7. As in the per-pixel pipeline: heatmap of the per-group medians (counterpart of
     `heatmap`), characterizing analytes per group with the same stepwise selection and dot
     plot as `characterizing-analytes --stepwise` (q < alpha AND |log2FC| or eta² above a
     threshold relaxed in steps), and one-vs-rest ROC/AUC for each of them (counterpart of
     `characterizing-analytes-roc`, on the samples instead of the pixels). If no m/z passes the
     FDR threshold, an exploratory selection on raw p < 0.05 is shown instead, clearly
     labeled as not FDR-corrected.

Not reproduced from the per-pixel pipeline: t-SNE/UMAP (meaningless on a handful of points),
per-pixel heatmaps and pseudo-replicates (here the samples already are the replicates).

Not reproduced from MetaboAnalyst: sPLS-DA, OPLS-DA, SAM, EBAM, SOM, R-SVM, pattern search.

Groups: from "groups" in the config ({"IR_6": "IR", ...}); otherwise from each region name
up to its last underscore (IR_6 -> IR, IRP_25 -> IRP, SH_42 -> SH). At least 2 groups, and
at least 2 samples per group, are needed.

With few samples per group (e.g. 3), p-values have low power and q-values may stay above
the threshold even for real differences: read them together with the effect sizes and fold
changes. PLS-DA always looks well separated on the training data with few samples — trust
only its cross-validated accuracy/Q2 and the permutation p-value.

Usage:
    msi-stats sample-level --config msi_config.json
    msi-stats sample-level --config msi_config.json --outdir results/sample_level

Requires: pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, seaborn.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score
from sklearn.decomposition import PCA
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests

from .analysis import (
    confidence_ellipse,
    load_average_file,
    load_run_config,
    plot_loadings,
    region_palette,
    stats_on_scores,
)
from .characterizing_analytes import build_merged_table, build_not_selected_table, plot_dotplot, select_stepwise
from .characterizing_analytes_roc import compute_roc_curves, plot_roc_by_region
from .fdr import plot_fdr
from .region_markers import plot_region_markers

INK = "#0b0b0b"
MUTED = "#898781"
UP_COLOR = "#e34948"
DOWN_COLOR = "#1f78b4"
NONSIG_COLOR = "#c9c7c0"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def default_group(region: str) -> str:
    """IR_6 -> IR, IRP_25 -> IRP; a name without '_' is its own group."""
    return region.rsplit("_", 1)[0] if "_" in region else region


def _clean_token(text: str) -> str:
    """Same cleaning load_average_file applies to the average file's column names."""
    return text.replace("reg seg", "").replace("tes tot", "").strip()


def match_average_columns(region_files: dict[str, str], avg_tokens: list[str]) -> dict[str, str]:
    """Region label -> average-file token. Tried in order: the region label itself, the
    region's file name (without '-Total Ion Count.csv'), then the one token the file name
    ends with (e.g. config label R1_17759, file 'reg seg 28711 tes tot-Total Ion Count.csv',
    average column '... - reg seg 28711 tes tot - Total Ion Count' -> token '28711')."""
    mapping, unmatched = {}, []
    for region, fname in region_files.items():
        stem = _clean_token(Path(fname).name.removesuffix(".csv").split("-Total Ion Count")[0])
        if region in avg_tokens:
            mapping[region] = region
        elif stem in avg_tokens:
            mapping[region] = stem
        else:
            hits = [t for t in avg_tokens if t and stem.endswith(t)]
            if len(hits) == 1:
                mapping[region] = hits[0]
            else:
                unmatched.append(f"{region} ({fname})")
    if unmatched:
        raise SystemExit(
            "These regions have no matching column in the average file: " + ", ".join(unmatched)
            + f".\nColumns in the average file: {avg_tokens}.\n"
            "The region names (or file names) must match the names used in the SCiLS average export."
        )
    if len(set(mapping.values())) < len(mapping):
        raise SystemExit(f"Two regions matched the same average-file column: {mapping}")
    return mapping


def build_sample_matrix(
    avg_df: pd.DataFrame, region_files: dict[str, str], groups: dict[str, str] | None
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Samples x m/z matrix (raw average intensities) + group label per sample.
    Returns (matrix, groups, number of imputed values)."""
    regions = list(region_files)
    avg_tokens = [c.removeprefix("avg_") for c in avg_df.columns if c.startswith("avg_")]
    mapping = match_average_columns(region_files, avg_tokens)
    mz_labels = [f"{mz:.3f}" for mz in avg_df["mz"]]
    x = pd.DataFrame(
        avg_df[[f"avg_{mapping[r]}" for r in regions]].to_numpy(dtype=float).T,
        index=regions, columns=mz_labels,
    )
    x = x.loc[:, ~x.columns.duplicated()]

    # MetaboAnalyst default: replace missing/non-positive values by 1/5 of the m/z's min positive
    bad = ~np.isfinite(x.to_numpy()) | (x.to_numpy() <= 0)
    n_imputed = int(bad.sum())
    if n_imputed:
        for col in x.columns:
            col_bad = ~np.isfinite(x[col]) | (x[col] <= 0)
            positive = x.loc[~col_bad, col]
            x.loc[col_bad, col] = positive.min() / 5 if len(positive) else 1e-6

    group_of = groups or {}
    labels = pd.Series([group_of.get(r, default_group(r)) for r in regions], index=regions, name="Group")
    return x, labels, n_imputed


def check_groups(labels: pd.Series):
    counts = labels.value_counts()
    if len(counts) < 2:
        raise SystemExit(
            f"Only one group found ({counts.index[0]}): a sample-level comparison needs at least "
            "2 groups. Add a \"groups\" mapping to the config, e.g. "
            '{"groups": {"IR_6": "IR", "SH_42": "SH", ...}}.'
        )
    small = counts[counts < 2]
    if len(small):
        raise SystemExit(
            f"These groups have fewer than 2 samples: {small.to_dict()}. Each group needs at "
            "least 2 samples (3 or more recommended). Check the \"groups\" mapping in the config, "
            "or the region names (the group is taken from the name up to the last '_')."
        )


def normalize(x: pd.DataFrame, pseudocount: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (log2 matrix, log2 + auto-scaled matrix)."""
    log2 = np.log2(x + pseudocount)
    std = log2.std(axis=0, ddof=1).replace(0, np.nan)
    scaled = ((log2 - log2.mean(axis=0)) / std).fillna(0.0)
    return log2, scaled


# ----------------------------------------------------------------------------
# Univariate
# ----------------------------------------------------------------------------

def univariate_tests(log2: pd.DataFrame, labels: pd.Series, alpha: float, test: str = "anova") -> pd.DataFrame:
    """Per-m/z test between groups. effect_size = eta² (ANOVA/t-test) or eta²-H (Kruskal-Wallis,
    same formula as the per-pixel `fdr` command)."""
    group_names = list(dict.fromkeys(labels))
    k, n = len(group_names), len(labels)
    rows = []
    for mz in log2.columns:
        values = [log2.loc[labels == g, mz].to_numpy() for g in group_names]
        if test == "kruskal":
            try:
                stat, p = stats.kruskal(*values)
            except ValueError:  # all values identical
                stat, p = 0.0, 1.0
            effect = (stat - k + 1) / (n - k)
        else:
            if k == 2:
                stat, p = stats.ttest_ind(*values)
            else:
                stat, p = stats.f_oneway(*values)
            all_v = log2[mz].to_numpy()
            ss_total = ((all_v - all_v.mean()) ** 2).sum()
            ss_between = sum(len(v) * (v.mean() - all_v.mean()) ** 2 for v in values)
            effect = ss_between / ss_total if ss_total > 0 else np.nan
        row = {"mz": float(mz), "statistic": stat, "p_value": p, "effect_size": effect}
        for g, v in zip(group_names, values):
            row[f"mean_log2_{g}"] = v.mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    p = df["p_value"].fillna(1.0).to_numpy()
    df["q_value"] = multipletests(p, method="fdr_bh")[1]
    df["significant"] = df["q_value"] < alpha
    df["group_highest"] = df[[f"mean_log2_{g}" for g in group_names]].idxmax(axis=1).str.removeprefix("mean_log2_")
    return df.sort_values(["q_value", "effect_size"], ascending=[True, False]).reset_index(drop=True)


def tukey_posthoc(log2: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    rows = []
    for mz in log2.columns:
        res = pairwise_tukeyhsd(log2[mz].to_numpy(), labels.to_numpy())
        tbl = pd.DataFrame(res.summary().data[1:], columns=res.summary().data[0])
        tbl.insert(0, "mz", float(mz))
        rows.append(tbl)
    return pd.concat(rows, ignore_index=True)


def pairwise_volcano_tables(
    raw: pd.DataFrame, log2: pd.DataFrame, labels: pd.Series, fc_threshold: float,
    p_threshold: float, p_type: str,
) -> dict[tuple[str, str], pd.DataFrame]:
    group_names = list(dict.fromkeys(labels))
    out = {}
    for a, b in itertools.combinations(group_names, 2):
        ia, ib = labels == a, labels == b
        _, p = stats.ttest_ind(log2[ia], log2[ib], axis=0, equal_var=True)
        p = np.nan_to_num(p, nan=1.0)
        fc = raw[ia].mean(axis=0) / raw[ib].mean(axis=0)
        df = pd.DataFrame({
            "mz": [float(c) for c in raw.columns],
            f"mean_{a}": raw[ia].mean(axis=0).to_numpy(),
            f"mean_{b}": raw[ib].mean(axis=0).to_numpy(),
            "fold_change": fc.to_numpy(),
            "log2_fc": np.log2(fc.to_numpy()),
            "p_value": p,
        })
        df["q_value"] = multipletests(df["p_value"], method="fdr_bh")[1]
        p_col = "q_value" if p_type == "fdr" else "p_value"
        sig = (df[p_col] < p_threshold) & (df["log2_fc"].abs() >= np.log2(fc_threshold))
        df["direction"] = np.where(sig & (df["log2_fc"] > 0), f"up in {a}",
                                   np.where(sig & (df["log2_fc"] < 0), f"up in {b}", "n.s."))
        out[(a, b)] = df.sort_values("p_value").reset_index(drop=True)
    return out


def group_markers(raw: pd.DataFrame, log2: pd.DataFrame, labels: pd.Series, alpha: float) -> pd.DataFrame:
    """Each group vs all the other groups pooled (sample-level counterpart of region-markers)."""
    rows = []
    for g in dict.fromkeys(labels):
        ig = labels == g
        _, p = stats.ttest_ind(log2[ig], log2[~ig], axis=0)
        fc = raw[ig].mean(axis=0) / raw[~ig].mean(axis=0)
        df = pd.DataFrame({"group": g, "mz": [float(c) for c in raw.columns],
                           "log2_fc_vs_rest": np.log2(fc.to_numpy()), "p_value": np.nan_to_num(p, nan=1.0)})
        df["q_value"] = multipletests(df["p_value"], method="fdr_bh")[1]
        df["marker"] = (df["q_value"] < alpha) & (df["log2_fc_vs_rest"] >= 1)
        rows.append(df.sort_values("log2_fc_vs_rest", ascending=False))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------
# Multivariate
# ----------------------------------------------------------------------------

def permanova(x: np.ndarray, labels: np.ndarray, n_perm: int, seed: int) -> dict:
    """One-way PERMANOVA (Anderson 2001) on Euclidean distances."""
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    n = len(labels)
    groups = np.unique(labels)
    k = len(groups)
    ss_total = d2[np.triu_indices(n, 1)].sum() / n

    def pseudo_f(lab):
        ss_within = 0.0
        for g in groups:
            idx = np.where(lab == g)[0]
            sub = d2[np.ix_(idx, idx)]
            ss_within += sub[np.triu_indices(len(idx), 1)].sum() / len(idx)
        ss_between = ss_total - ss_within
        return (ss_between / (k - 1)) / (ss_within / (n - k)), ss_between / ss_total

    f_obs, r2 = pseudo_f(labels)
    rng = np.random.default_rng(seed)
    f_perm = np.array([pseudo_f(rng.permutation(labels))[0] for _ in range(n_perm)])
    p = (np.sum(f_perm >= f_obs - 1e-12) + 1) / (n_perm + 1)
    return {"pseudo_F": f_obs, "R2": r2, "p_value": p, "n_permutations": n_perm}


def _plsda_fit_predict(x_train, y_train, x_test, n_comp):
    pls = PLSRegression(n_components=n_comp, scale=False)
    pls.fit(x_train, y_train)
    return pls.predict(x_test)


def plsda_loocv(x: np.ndarray, y_onehot: np.ndarray, n_comp: int) -> tuple[float, float]:
    """Leave-one-out predicted class accuracy and Q2."""
    n = len(x)
    pred = np.zeros_like(y_onehot, dtype=float)
    for i in range(n):
        train = np.arange(n) != i
        pred[i] = _plsda_fit_predict(x[train], y_onehot[train], x[i:i + 1], n_comp)[0]
    accuracy = float(np.mean(pred.argmax(axis=1) == y_onehot.argmax(axis=1)))
    press = ((y_onehot - pred) ** 2).sum()
    tss = ((y_onehot - y_onehot.mean(axis=0)) ** 2).sum()
    return accuracy, float(1 - press / tss)


def vip_scores(pls: PLSRegression) -> np.ndarray:
    t, w, q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
    p = w.shape[0]
    ss = (q ** 2).sum(axis=0) * (t ** 2).sum(axis=0)
    w_norm = w / np.linalg.norm(w, axis=0)
    return np.sqrt(p * (w_norm ** 2 @ ss) / ss.sum())


def run_plsda(scaled: pd.DataFrame, labels: pd.Series, n_comp: int, n_perm: int, seed: int) -> dict:
    group_names = list(dict.fromkeys(labels))
    y = np.array([[1.0 if lab == g else 0.0 for g in group_names] for lab in labels])
    x = scaled.to_numpy()
    n_comp = max(1, min(n_comp, len(x) - 2, x.shape[1]))
    pls = PLSRegression(n_components=n_comp, scale=False).fit(x, y)
    acc, q2 = plsda_loocv(x, y, n_comp)

    rng = np.random.default_rng(seed)
    perm_acc, perm_q2 = [], []
    for _ in range(n_perm):
        yp = y[rng.permutation(len(y))]
        a, q = plsda_loocv(x, yp, n_comp)
        perm_acc.append(a)
        perm_q2.append(q)
    perm_acc, perm_q2 = np.array(perm_acc), np.array(perm_q2)
    return {
        "model": pls, "n_components": n_comp, "groups": group_names,
        "loocv_accuracy": acc, "Q2": q2,
        "perm_accuracy": perm_acc, "perm_Q2": perm_q2,
        "p_accuracy": (np.sum(perm_acc >= acc) + 1) / (n_perm + 1),
        "p_Q2": (np.sum(perm_q2 >= q2) + 1) / (n_perm + 1),
        "vip": pd.Series(vip_scores(pls), index=scaled.columns),
        "r2y": float(pls.score(x, y)),
    }


def characterizing_analytes(
    uni: pd.DataFrame, markers: pd.DataFrame, group_order: list[str], alpha: float, n_explore: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Same stepwise selection as `characterizing-analytes --stepwise`, with the per-sample
    univariate test in place of the pseudo-bulk test and group markers in place of region
    markers. Returns (selected, not_selected, merged, exploratory): `exploratory` is empty
    unless nothing passes q < alpha, in which case it holds, per group, the n_explore m/z
    with raw p < 0.05 and the highest log2FC in that group (not FDR-corrected)."""
    fdr_like = uni[["mz", "q_value", "effect_size"]]
    markers_like = markers.rename(columns={"group": "region", "log2_fc_vs_rest": "log2fc"})[["mz", "region", "log2fc"]]
    merged = build_merged_table(fdr_like, markers_like, group_order)
    merged = merged.merge(uni[["mz", "p_value"]], on="mz", how="left")
    selected, _ = select_stepwise(merged, group_order, alpha, 1.0, 0.14, 0.2, 0.02, 2, 0.1, 0.02)
    not_selected = build_not_selected_table(
        fdr_like, merged, selected, alpha, "below the relaxed biological threshold")
    exploratory = merged.iloc[0:0]
    if selected.empty:
        cand = merged[merged["p_value"] < 0.05]
        chunks = [cand[cand["best_region"] == g].sort_values("best_region_log2fc", ascending=False).head(n_explore)
                  for g in group_order]
        exploratory = pd.concat(chunks, ignore_index=True) if chunks else cand.iloc[0:0]
        exploratory["best_region"] = pd.Categorical(exploratory["best_region"], categories=group_order, ordered=True)
        exploratory = exploratory.sort_values(["best_region", "best_region_log2fc"],
                                              ascending=[True, False]).reset_index(drop=True)
    return selected, not_selected, merged, exploratory


def kmeans_vs_groups(scaled: pd.DataFrame, labels: pd.Series, seed: int) -> tuple[pd.DataFrame, float, pd.Series]:
    k = labels.nunique()
    km = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(scaled.to_numpy())
    clusters = pd.Series([f"cluster {c + 1}" for c in km.labels_], index=scaled.index, name="kmeans_cluster")
    table = pd.crosstab(labels, clusters)
    return table, adjusted_rand_score(labels, km.labels_), clusters


def random_forest(scaled: pd.DataFrame, labels: pd.Series, seed: int) -> dict:
    mtry = min(7, scaled.shape[1])
    rf = RandomForestClassifier(n_estimators=500, max_features=mtry, oob_score=True,
                                random_state=seed, n_jobs=-1).fit(scaled.to_numpy(), labels.to_numpy())
    oob_pred = rf.classes_[np.nan_to_num(rf.oob_decision_function_, nan=0).argmax(axis=1)]
    confusion = pd.crosstab(pd.Series(labels.to_numpy(), name="true"), pd.Series(oob_pred, name="predicted (OOB)"))
    importance = pd.Series(rf.feature_importances_, index=scaled.columns, name="mean_decrease_gini")
    return {"oob_error": 1 - rf.oob_score_, "confusion": confusion,
            "importance": importance.sort_values(ascending=False), "mtry": mtry}


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def group_colors(labels: pd.Series) -> dict[str, str]:
    names = list(dict.fromkeys(labels))
    return dict(zip(names, region_palette(len(names))))


def scatter_by_group(ax, coords: np.ndarray, labels: pd.Series, colors: dict, annotate: bool = True):
    for g, color in colors.items():
        m = (labels == g).to_numpy()
        confidence_ellipse(ax, coords[m, 0], coords[m, 1], n_std=2.4477,  # 95% for 2D normal
                           facecolor=color, alpha=0.12, edgecolor=color, linewidth=1.2)
        ax.scatter(coords[m, 0], coords[m, 1], s=60, color=color, edgecolor="white", linewidth=0.8,
                   label=f"{g} (n={m.sum()})", zorder=3)
    if annotate:
        for (xv, yv), name in zip(coords[:, :2], labels.index):
            ax.annotate(name, (xv, yv), fontsize=7, color=MUTED, xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color=NONSIG_COLOR, linewidth=0.6, zorder=0)
    ax.axvline(0, color=NONSIG_COLOR, linewidth=0.6, zorder=0)
    ax.legend(fontsize=8)


def save(fig, outdir: Path, name: str):
    fig.savefig(outdir / "figures" / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pca(pca, scores, labels, colors, perm, outdir):
    ev = pca.explained_variance_ratio_ * 100
    pairs = [(0, 1)] + ([(0, 2)] if scores.shape[1] >= 3 else [])
    for pcx, pcy in pairs:
        fig, ax = plt.subplots(figsize=(7, 6))
        scatter_by_group(ax, scores[:, [pcx, pcy]], labels, colors)
        ax.set_xlabel(f"PC{pcx + 1} ({ev[pcx]:.1f}%)")
        ax.set_ylabel(f"PC{pcy + 1} ({ev[pcy]:.1f}%)")
        ax.set_title(f"PCA of samples (one point per tissue)\n"
                     f"PERMANOVA: R²={perm['R2']:.2f}, pseudo-F={perm['pseudo_F']:.2f}, p={perm['p_value']:.4f}")
        save(fig, outdir, f"score_plot_PC{pcx + 1}_PC{pcy + 1}.svg")

    fig, ax = plt.subplots(figsize=(6, 4))
    n = len(ev)
    ax.bar(range(1, n + 1), ev, color="#1f78b4", label="% variance")
    ax.plot(range(1, n + 1), np.cumsum(ev), "o-", color=INK, label="cumulative %")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("% variance explained")
    ax.set_xticks(range(1, n + 1))
    ax.legend(fontsize=8)
    save(fig, outdir, "scree_plot.svg")


def plot_plsda(res, labels, colors, outdir: Path, n_top: int):
    pls = res["model"]
    scores = pls.x_scores_
    fig, ax = plt.subplots(figsize=(7, 6))
    coords = scores if scores.shape[1] >= 2 else np.column_stack([scores[:, 0], np.zeros(len(scores))])
    scatter_by_group(ax, coords, labels, colors)
    ax.set_xlabel("PLS-DA component 1")
    ax.set_ylabel("PLS-DA component 2" if scores.shape[1] >= 2 else "")
    ax.set_title(
        f"PLS-DA ({res['n_components']} components) — training fit, always looks separated\n"
        f"leave-one-out accuracy={res['loocv_accuracy']:.2f} (perm. p={res['p_accuracy']:.3f}), "
        f"Q2={res['Q2']:.2f} (perm. p={res['p_Q2']:.3f})",
        fontsize=9,
    )
    save(fig, outdir, "plsda_scores.svg")

    vip = res["vip"].sort_values(ascending=False).head(n_top)
    fig, ax = plt.subplots(figsize=(6, max(4, 0.28 * len(vip) + 1.5)))
    ax.barh(range(len(vip)), vip.to_numpy(), color=["#1f78b4" if v >= 1 else NONSIG_COLOR for v in vip])
    ax.axvline(1, color=UP_COLOR, linestyle="--", linewidth=1, label="VIP = 1")
    ax.set_yticks(range(len(vip)))
    ax.set_yticklabels(vip.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("VIP score")
    ax.set_ylabel("m/z")
    ax.set_title(f"PLS-DA: top {len(vip)} m/z by VIP")
    ax.legend(fontsize=8)
    save(fig, outdir, "plsda_vip_top.svg")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, obs, p in [(axes[0], "perm_accuracy", res["loocv_accuracy"], res["p_accuracy"]),
                            (axes[1], "perm_Q2", res["Q2"], res["p_Q2"])]:
        ax.hist(res[key], bins=30, color=NONSIG_COLOR)
        ax.axvline(obs, color=UP_COLOR, linewidth=2, label=f"observed = {obs:.2f}")
        name = "LOO accuracy" if key == "perm_accuracy" else "Q2"
        ax.set_title(f"Permutation test on {name}: p = {p:.3f}")
        ax.set_xlabel(f"{name} with shuffled group labels")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, outdir, "plsda_permutation_test.svg")


def plot_volcano(df: pd.DataFrame, a: str, b: str, fc_threshold: float, p_threshold: float,
                 p_type: str, outdir: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = df["direction"].map(lambda d: UP_COLOR if d == f"up in {a}" else DOWN_COLOR if d == f"up in {b}" else NONSIG_COLOR)
    y = -np.log10(df["p_value"].clip(lower=1e-300))
    ax.scatter(df["log2_fc"], y, c=colors, s=22, edgecolor="none")
    for x0 in (np.log2(fc_threshold), -np.log2(fc_threshold)):
        ax.axvline(x0, color=MUTED, linestyle="--", linewidth=0.8)
    if p_type == "raw":
        ax.axhline(-np.log10(p_threshold), color=MUTED, linestyle=":", linewidth=0.8)
    for _, r in df.head(10).iterrows():
        ax.annotate(f"{r['mz']:.3f}", (r["log2_fc"], -np.log10(max(r["p_value"], 1e-300))),
                    fontsize=7, color=INK, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"log2 fold change ({a} / {b})")
    ax.set_ylabel("-log10 p-value (t-test)")
    n_up_a = (df["direction"] == f"up in {a}").sum()
    n_up_b = (df["direction"] == f"up in {b}").sum()
    ax.set_title(f"Volcano {a} vs {b}: {n_up_a} up in {a}, {n_up_b} up in {b}\n"
                 f"(|FC| ≥ {fc_threshold:g} and {'raw p' if p_type == 'raw' else 'FDR q'} < {p_threshold:g}; "
                 "labels = 10 lowest p-values)", fontsize=9)
    save(fig, outdir, f"volcano_{a}_vs_{b}.svg")


def plot_clustered_heatmap(scaled: pd.DataFrame, labels: pd.Series, colors: dict, columns: list[str],
                           title: str, outdir: Path, name: str):
    data = scaled[columns].T  # rows = m/z, columns = samples (MetaboAnalyst orientation)
    lim = float(np.nanpercentile(np.abs(data.to_numpy()), 98)) or 1.0
    height = max(5, 0.16 * len(columns) + 3)
    g = sns.clustermap(
        data, method="ward", metric="euclidean", cmap="RdBu_r", vmin=-lim, vmax=lim,
        col_colors=labels.map(colors), figsize=(max(6, 0.45 * len(labels) + 4), height),
        yticklabels=len(columns) <= 60, xticklabels=True,
        cbar_kws={"label": "log2 + auto-scaled"},
    )
    g.ax_heatmap.set_xlabel("sample")
    g.ax_heatmap.set_ylabel("m/z")
    g.ax_heatmap.tick_params(axis="y", labelsize=6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    g.ax_heatmap.legend(handles, list(colors), title="Group", fontsize=8, title_fontsize=8,
                        loc="upper left", bbox_to_anchor=(1.12, 1.0), frameon=False)
    g.fig.suptitle(title, y=1.02)
    g.savefig(outdir / "figures" / name, dpi=200, bbox_inches="tight")
    plt.close(g.fig)


def plot_sample_correlation(scaled: pd.DataFrame, labels: pd.Series, colors: dict, outdir: Path):
    corr = np.corrcoef(scaled.to_numpy())
    corr = pd.DataFrame(corr, index=scaled.index, columns=scaled.index)
    g = sns.clustermap(corr, method="average", cmap="RdBu_r", vmin=-1, vmax=1,
                       row_colors=labels.map(colors), col_colors=labels.map(colors),
                       figsize=(max(6, 0.45 * len(corr) + 4),) * 2, cbar_kws={"label": "Pearson r"})
    g.fig.suptitle("Sample-sample correlation (log2 + auto-scaled data)", y=1.02)
    g.savefig(outdir / "figures" / "sample_correlation.svg", dpi=200, bbox_inches="tight")
    plt.close(g.fig)


def plot_message(outdir: Path, name: str, title: str, message: str):
    """Placeholder figure for an analysis that produced nothing to plot, so the file is still
    there and says why."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    ax.set_title(title, color=INK)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10, color=MUTED, wrap=True,
            transform=ax.transAxes)
    save(fig, outdir, name)


def plot_selection(selected: pd.DataFrame, name: str, title: str, roc_title: str, scaled: pd.DataFrame,
                   labels: pd.Series, group_order: list[str], effect_name: str, outdir: Path):
    """Dot plot + one-vs-rest ROC/AUC for a set of characterizing analytes."""
    plot_dotplot(selected, group_order, outdir, out_name=f"{name}_dotplot.svg", title=title,
                 axis_name="Group", size_label=effect_name)
    roc_summary, curves = compute_roc_curves(
        scaled.to_numpy(), list(scaled.columns), labels.reset_index(drop=True),
        selected.assign(best_region=selected["best_region"].astype(str)))
    roc_summary.to_csv(outdir / "tables" / f"{name}_roc_auc.csv", index=False)
    plot_roc_by_region(roc_summary, curves, group_order, outdir, title=roc_title)
    (outdir / "figures" / "characterizing_analytes_roc.svg").replace(outdir / "figures" / f"{name}_roc.svg")


def plot_group_heatmap(scaled: pd.DataFrame, labels: pd.Series, colors: dict, outdir: Path) -> pd.DataFrame:
    """Counterpart of the per-pixel `heatmap`: one column per group (median of its samples)."""
    med = scaled.groupby(labels.to_numpy(), sort=False).median().T  # rows = m/z, columns = groups
    med = med[list(colors)]
    lim = float(np.nanpercentile(np.abs(med.to_numpy()), 98)) or 1.0
    g = sns.clustermap(
        med, method="ward", metric="euclidean", cmap="RdBu_r", vmin=-lim, vmax=lim,
        col_cluster=med.shape[1] >= 3, col_colors=pd.Series(colors), yticklabels=True,
        figsize=(max(4, 0.9 * med.shape[1] + 3), max(6, 0.13 * med.shape[0] + 3)),
        dendrogram_ratio=(0.15, 1.5 / max(6, 0.13 * med.shape[0] + 3)), colors_ratio=(0.03, 0.01),
        cbar_kws={"label": "scaled median"}, cbar_pos=(0.02, 0.86, 0.03, 0.1),
    )
    g.ax_heatmap.tick_params(axis="y", labelsize=5)
    g.ax_heatmap.set_xlabel("group")
    g.ax_heatmap.set_ylabel("m/z")
    g.fig.suptitle(f"All {med.shape[0]} m/z — median per group, Ward clustering", y=1.02)
    g.savefig(outdir / "figures" / "heatmap_groups_median.svg", dpi=200, bbox_inches="tight")
    plt.close(g.fig)
    return med


def plot_rf_importance(importance: pd.Series, oob_error: float, outdir: Path, n_top: int):
    top = importance.head(n_top)
    fig, ax = plt.subplots(figsize=(6, max(4, 0.28 * len(top) + 1.5)))
    ax.barh(range(len(top)), top.to_numpy(), color="#1f78b4")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("mean decrease in Gini impurity")
    ax.set_ylabel("m/z")
    ax.set_title(f"Random Forest (500 trees): top {len(top)} m/z\nout-of-bag error = {oob_error:.2f}")
    save(fig, outdir, "random_forest_importance.svg")


def plot_top_boxplots(log2: pd.DataFrame, labels: pd.Series, colors: dict, uni: pd.DataFrame, outdir: Path, n: int = 12):
    top = uni.head(n)
    ncols = 4
    nrows = int(np.ceil(len(top) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.9 * nrows), squeeze=False)
    order = list(colors)
    for ax, (_, r) in zip(axes.flat, top.iterrows()):
        col = f"{r['mz']:.3f}"
        df = pd.DataFrame({"value": log2[col].to_numpy(), "Group": labels.to_numpy()})
        sns.boxplot(data=df, x="Group", y="value", hue="Group", order=order, hue_order=order,
                    palette=colors, ax=ax, fliersize=0, width=0.55, boxprops={"alpha": 0.35}, legend=False)
        sns.stripplot(data=df, x="Group", y="value", hue="Group", order=order, hue_order=order,
                      palette=colors, ax=ax, size=6, jitter=0.12, legend=False)
        ax.set_title(f"m/z {col}\nq={r['q_value']:.2g}, effect={r['effect_size']:.2f}", fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("log2 intensity", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(top):]:
        ax.axis("off")
    fig.suptitle(f"Top {len(top)} m/z by FDR q-value (one point per sample)")
    fig.tight_layout()
    save(fig, outdir, "boxplots_top_mz.svg")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basedir", type=str, default=".")
    parser.add_argument("--outdir", type=str, default="sample_level_output")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--alpha", type=float, default=0.05, help="FDR threshold on q-values")
    parser.add_argument("--test", choices=["anova", "kruskal"], default="anova",
                        help="Per-m/z test between groups: one-way ANOVA (t-test with 2 groups, default) or "
                        "Kruskal-Wallis. With ~3 samples per group the non-parametric test has very little power.")
    parser.add_argument("--fc-threshold", type=float, default=2.0, help="Fold-change threshold for the volcano plots")
    parser.add_argument("--volcano-p", type=float, default=0.1,
                        help="p threshold for the volcano plots (MetaboAnalyst default 0.1 on raw p)")
    parser.add_argument("--volcano-p-type", choices=["raw", "fdr"], default="raw",
                        help="Apply --volcano-p to raw p-values (MetaboAnalyst default) or to FDR q-values")
    parser.add_argument("--plsda-components", type=int, default=2)
    parser.add_argument("--n-permutations", type=int, default=1000, help="For the PLS-DA permutation test")
    parser.add_argument("--permanova-permutations", type=int, default=9999)
    parser.add_argument("--top-n", type=int, default=25, help="m/z shown in the top-N figures")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base_dir = Path(args.basedir).resolve()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = base_dir / outdir
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    cfg = load_run_config(args.config, base_dir)
    regions = list(cfg["region_files"].keys())

    print("1) Building the sample x m/z matrix from the average file (one row per tissue)...")
    avg_df = load_average_file(base_dir / cfg["average_file"])
    raw, labels, n_imputed = build_sample_matrix(avg_df, cfg["region_files"], cfg.get("groups"))
    check_groups(labels)
    colors = group_colors(labels)
    print(f"   {raw.shape[0]} samples x {raw.shape[1]} m/z; groups: "
          + ", ".join(f"{g} (n={n})" for g, n in labels.value_counts().reindex(list(colors)).items()))
    print(f"   {n_imputed} missing/non-positive values replaced by 1/5 of the m/z's minimum")
    for r in regions:
        print(f"     {r} -> {labels[r]}")

    ma = raw.copy()
    ma.insert(0, "Group", labels)
    ma.index.name = "Sample"
    ma.to_csv(outdir / "tables" / "metaboanalyst_input.csv")

    print("\n2) Normalization: log2(x + pseudocount) + auto-scaling...")
    log2, scaled = normalize(raw, cfg["pseudocount"])
    scaled.to_csv(outdir / "tables" / "normalized_log2_autoscaled.csv")

    k = labels.nunique()
    test_name = "Kruskal-Wallis" if args.test == "kruskal" else ("t-test" if k == 2 else "one-way ANOVA")
    print(f"\n3) Univariate: {test_name} per m/z + FDR (Benjamini-Hochberg)...")
    uni = univariate_tests(log2, labels, args.alpha, args.test)
    uni.to_csv(outdir / "tables" / "univariate_per_mz.csv", index=False)
    print(f"   {int(uni['significant'].sum())}/{len(uni)} m/z with q < {args.alpha}")
    print(uni[["mz", "p_value", "q_value", "effect_size", "group_highest"]].head(10).to_string(index=False))
    if k > 2:
        tukey_posthoc(log2, labels).to_csv(outdir / "tables" / "tukey_posthoc_per_mz.csv", index=False)

    print("\n   Pairwise volcano (t-test + fold change)...")
    volcano = pairwise_volcano_tables(raw, log2, labels, args.fc_threshold, args.volcano_p, args.volcano_p_type)
    for (a, b), df in volcano.items():
        df.to_csv(outdir / "tables" / f"volcano_{a}_vs_{b}.csv", index=False)
        plot_volcano(df, a, b, args.fc_threshold, args.volcano_p, args.volcano_p_type, outdir)
        print(f"   {a} vs {b}: {(df['direction'] != 'n.s.').sum()} m/z beyond the thresholds")

    plot_fdr(uni, args.alpha, args.test, outdir, out_name="fdr_per_analyte.svg")

    markers = group_markers(raw, log2, labels, args.alpha)
    markers.to_csv(outdir / "tables" / "group_markers.csv", index=False)
    plot_region_markers(markers.rename(columns={"group": "region", "log2_fc_vs_rest": "log2fc"}),
                        list(colors), 15, outdir)
    (outdir / "figures" / "region_markers.svg").replace(outdir / "figures" / "group_markers.svg")

    print("\n4) PCA + PERMANOVA...")
    n_pc = min(len(raw) - 1, raw.shape[1], 10)
    pca = PCA(n_components=n_pc, svd_solver="full").fit(scaled.to_numpy())
    scores = pca.transform(scaled.to_numpy())
    pd.DataFrame(scores, index=raw.index, columns=[f"PC{i + 1}" for i in range(n_pc)]).assign(
        Group=labels).to_csv(outdir / "tables" / "pca_scores.csv")
    pd.DataFrame({"PC": [f"PC{i + 1}" for i in range(n_pc)],
                  "explained_variance_ratio": pca.explained_variance_ratio_}).to_csv(
        outdir / "tables" / "pca_explained_variance.csv", index=False)
    loadings = pd.DataFrame({"mz": [float(c) for c in raw.columns],
                             "loading_PC1": pca.components_[0], "loading_PC2": pca.components_[1]})
    loadings["magnitude_PC1_PC2"] = np.hypot(loadings["loading_PC1"], loadings["loading_PC2"])
    if "Color" in avg_df.columns:
        color_of = dict(zip((f"{m:.3f}" for m in avg_df["mz"]), avg_df["Color"]))
        loadings["Color"] = [color_of.get(c) for c in raw.columns]
    loadings = loadings.merge(uni[["mz", "group_highest"]], on="mz", how="left")
    loadings = loadings.sort_values("magnitude_PC1_PC2", ascending=False).reset_index(drop=True)
    loadings.to_csv(outdir / "tables" / "pca_loadings.csv", index=False)
    perm = permanova(scaled.to_numpy(), labels.to_numpy(), args.permanova_permutations, args.seed)
    pd.DataFrame([perm]).to_csv(outdir / "tables" / "permanova.csv", index=False)
    print(f"   PC1 {pca.explained_variance_ratio_[0]:.1%}, PC2 {pca.explained_variance_ratio_[1]:.1%}; "
          f"PERMANOVA R²={perm['R2']:.2f}, p={perm['p_value']:.4f}")
    plot_pca(pca, scores, labels, colors, perm, outdir)
    plot_loadings(loadings, pca, outdir, min(15, len(loadings)))

    n_manova = min(2, n_pc, len(raw) - k - 1)
    print("\n   Statistics on the PCA scores (as in `analyze`, with samples instead of pixels):")
    try:
        stats_on_scores(scores, labels.reset_index(drop=True), min(3, n_pc), max(n_manova, 1), outdir)
    except Exception as e:  # MANOVA needs more samples than PCs + groups
        print(f"   (PCA-score statistics skipped: {e})")

    print(f"\n5) PLS-DA + leave-one-out cross-validation + permutation test ({args.n_permutations} permutations)...")
    pls_res = run_plsda(scaled, labels, args.plsda_components, args.n_permutations, args.seed)
    pls_res["vip"].sort_values(ascending=False).rename("VIP").rename_axis("mz").to_csv(
        outdir / "tables" / "plsda_vip.csv")
    pd.DataFrame([{k_: pls_res[k_] for k_ in ["n_components", "r2y", "loocv_accuracy", "Q2", "p_accuracy", "p_Q2"]}]).to_csv(
        outdir / "tables" / "plsda_performance.csv", index=False)
    print(f"   LOO accuracy={pls_res['loocv_accuracy']:.2f} (p={pls_res['p_accuracy']:.3f}), "
          f"Q2={pls_res['Q2']:.2f} (p={pls_res['p_Q2']:.3f})")
    plot_plsda(pls_res, labels, colors, outdir, min(args.top_n, raw.shape[1]))

    print("\n6) Clustering and visualization...")
    plot_clustered_heatmap(scaled, labels, colors, list(scaled.columns),
                           f"All {scaled.shape[1]} m/z — Ward clustering, Euclidean distance", outdir,
                           "heatmap_clustered_all_mz.svg")
    top_cols = [f"{mz:.3f}" for mz in uni["mz"].head(args.top_n)]
    plot_clustered_heatmap(scaled, labels, colors, top_cols,
                           f"Top {len(top_cols)} m/z by FDR q-value — Ward clustering", outdir,
                           "heatmap_clustered_top_mz.svg")
    plot_sample_correlation(scaled, labels, colors, outdir)
    plot_top_boxplots(log2, labels, colors, uni, outdir)
    km_table, ari, clusters = kmeans_vs_groups(scaled, labels, args.seed)
    km_table.to_csv(outdir / "tables" / "kmeans_vs_groups.csv")
    clusters.to_frame().assign(Group=labels).to_csv(outdir / "tables" / "kmeans_clusters.csv")
    print(f"   K-means (k={labels.nunique()}) vs real groups: adjusted Rand index = {ari:.2f} "
          "(1 = clusters identical to the groups, ~0 = unrelated)")
    print(km_table.to_string())

    med = plot_group_heatmap(scaled, labels, colors, outdir)
    med.rename_axis("mz").to_csv(outdir / "tables" / "group_medians_scaled.csv")

    print("\n7) Characterizing analytes per group (stepwise selection, as in `characterizing-analytes --stepwise`)...")
    group_order = list(colors)
    effect_name = "eta²-H" if args.test == "kruskal" else "eta²"
    selected, not_selected, merged, exploratory = characterizing_analytes(uni, markers, group_order, args.alpha)
    merged.to_csv(outdir / "tables" / "characterizing_analytes_merged.csv", index=False)
    not_selected.to_csv(outdir / "tables" / "characterizing_analytes_stepwise_not_selected.csv", index=False)
    selected.to_csv(outdir / "tables" / "characterizing_analytes_stepwise.csv", index=False)
    print(f"   {len(selected)} m/z selected: " + ", ".join(
        f"{g} {int((selected['best_region'] == g).sum())}" for g in group_order))
    n_samples = len(labels)
    if not selected.empty:
        plot_selection(
            selected, "characterizing_analytes_stepwise",
            f"Characterizing analytes per group\ncolor = log2FC vs other groups, size = {effect_name} "
            "(one point per sample)",
            f"One-vs-rest ROC per characterizing analyte (group vs the rest, {n_samples} samples)",
            scaled, labels, group_order, effect_name, outdir)
    else:
        msg = (f"No m/z passes FDR q < {args.alpha} between groups, so the stepwise selection is empty.\n"
               "See characterizing_analytes_stepwise_not_selected.csv for each m/z's q-value, and the\n"
               "EXPLORATORY dot plot (raw p < 0.05, not FDR-corrected) for hypothesis generation.")
        print("   " + msg.replace("\n", " "))
        plot_message(outdir, "characterizing_analytes_stepwise_dotplot.svg", "Characterizing analytes per group", msg)
        plot_message(outdir, "characterizing_analytes_stepwise_roc.svg", "One-vs-rest ROC per characterizing analyte", msg)
    if not exploratory.empty:
        exploratory.to_csv(outdir / "tables" / "characterizing_analytes_exploratory_rawp.csv", index=False)
        print(f"   EXPLORATORY selection (raw p < 0.05, not FDR-corrected, top 5 per group by log2FC): "
              f"{len(exploratory)} m/z")
        plot_selection(
            exploratory, "characterizing_analytes_exploratory_rawp",
            "Characterizing analytes per group — EXPLORATORY (raw p < 0.05, not FDR-corrected)\n"
            f"color = log2FC vs other groups, size = {effect_name} (one point per sample)",
            f"One-vs-rest ROC (group vs the rest, {n_samples} samples) — exploratory selection",
            scaled, labels, group_order, effect_name, outdir)
    if not selected.empty or not exploratory.empty:
        print("   With few samples per group AUC takes few distinct values (and 1.0 is easy to reach): "
              "read it together with the q-values.")

    print("\n8) Random Forest (500 trees)...")
    rf = random_forest(scaled, labels, args.seed)
    rf["importance"].rename_axis("mz").to_csv(outdir / "tables" / "random_forest_importance.csv")
    rf["confusion"].to_csv(outdir / "tables" / "random_forest_oob_confusion.csv")
    print(f"   out-of-bag error = {rf['oob_error']:.2f} (mtry={rf['mtry']})")
    print(rf["confusion"].to_string())
    plot_rf_importance(rf["importance"], rf["oob_error"], outdir, min(args.top_n, raw.shape[1]))

    print(f"\nDone. Results in: {outdir}")


if __name__ == "__main__":
    main()
