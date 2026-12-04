"""Statistical tests for E4: Pass^k, exact McNemar, Wilcoxon, Holm-Bonferroni, and 10k bootstrap."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon


def pass_at_k(per_task_runs: Sequence[Sequence[bool]], k: int) -> float:
    """Computes Pass^k = E_task[ C(c, k) / C(n, k) ] across k repeated runs."""
    if not per_task_runs:
        return 0.0
    vals: List[float] = []
    for runs in per_task_runs:
        n = len(runs)
        if n < k or k <= 0:
            vals.append(0.0)
            continue
        c = sum(1 for r in runs if r)
        if c < k:
            vals.append(0.0)
        else:
            vals.append(math.comb(c, k) / math.comb(n, k))
    return float(sum(vals) / len(vals))


def pass_k_summary(per_task_runs: Sequence[Sequence[bool]]) -> Dict[str, float]:
    """Returns Pass^1, Pass^3, and Pass^5."""
    return {
        "pass_1": pass_at_k(per_task_runs, 1),
        "pass_3": pass_at_k(per_task_runs, 3),
        "pass_5": pass_at_k(per_task_runs, 5),
    }


def exact_mcnemar_test(a_outcomes: Sequence[bool], b_outcomes: Sequence[bool]) -> float:
    """Two-sided exact McNemar test on paired binary outcomes."""
    if len(a_outcomes) != len(b_outcomes):
        raise ValueError("Paired McNemar inputs must have equal length")
    b_only = 0
    a_only = 0
    for a, b in zip(a_outcomes, b_outcomes):
        if a and not b:
            a_only += 1
        elif b and not a:
            b_only += 1
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    return float(binomtest(min(a_only, b_only), discordant, 0.5, alternative="two-sided").pvalue)


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank test."""
    if len(x) != len(y):
        raise ValueError("Paired Wilcoxon inputs must have equal length")
    diffs = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.all(diffs == 0.0):
        return 1.0
    res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    p = float(res.pvalue)
    return 1.0 if math.isnan(p) else p


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        cand = min(1.0, p * (m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact ROC-AUC via average rank (handles ties deterministically)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_s, kind="mergesort")
    sorted_scores = y_s[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    orig_ranks = np.empty_like(ranks)
    orig_ranks[order] = ranks
    pos_rank_sum = float(np.sum(orig_ranks[y_t == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def f1_score(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    """Binary F1 score."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and yp)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and not yp)
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom > 0 else 0.0


def donor_paired_bootstrap_ci(
    y_true: Sequence[int],
    y_score: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """10,000-resample donor-paired bootstrap 95% CI for ROC-AUC.

    Pairs `(pos_idx, neg_idx)` are resampled together as donor pairs so every
    bootstrap replicate preserves the exact 50/50 donor-pair structure.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]
    n_pairs = min(len(pos_idx), len(neg_idx))
    if n_pairs == 0:
        val = roc_auc(y_t, y_s)
        return val, val, val

    rng = np.random.default_rng(seed)
    point = roc_auc(y_t, y_s)
    pair_indices = rng.integers(0, n_pairs, size=(n_resamples, n_pairs))
    boots = np.empty(n_resamples, dtype=np.float64)
    pos_scores = y_s[pos_idx[:n_pairs]]
    neg_scores = y_s[neg_idx[:n_pairs]]

    for b in range(n_resamples):
        idx = pair_indices[b]
        ps = pos_scores[idx]
        ns = neg_scores[idx]
        # Vectorized U statistic for paired resamples:
        diff = ps[:, None] - ns[None, :]
        wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
        boots[b] = wins / float(n_pairs * n_pairs)

    low, high = np.percentile(boots, [2.5, 97.5])
    return float(point), float(low), float(high)


def bootstrap_f1_ci(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """10,000-resample bootstrap 95% CI for binary F1 score."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    n = len(yt)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = f1_score(yt, yp)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_resamples, n))
    tp = np.sum(yt[idx_mat] & yp[idx_mat], axis=1)
    fp = np.sum((~yt[idx_mat]) & yp[idx_mat], axis=1)
    fn = np.sum(yt[idx_mat] & (~yp[idx_mat]), axis=1)
    denom = 2 * tp + fp + fn
    boots = np.where(denom > 0, (2 * tp) / np.maximum(denom, 1), 0.0)
    low, high = np.percentile(boots, [2.5, 97.5])
    return float(point), float(low), float(high)
