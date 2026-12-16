"""Metrics and statistical tests used across experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------- coverage / steerability (E1) ----------------
def normalized_entropy(counts) -> float:
    """Evenness in [0,1]; 1 = perfectly even spread over categories."""
    c = np.asarray([x for x in counts if x > 0], dtype=float)
    if len(c) <= 1:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(counts)))


def mean_pairwise_cosine_distance(X: np.ndarray) -> float:
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    S = Xn @ Xn.T
    n = len(X)
    return float(1 - (S.sum() - n) / (n * (n - 1)))


def vendi_score(X: np.ndarray) -> float:
    """Effective number of distinct items (Friedman & Dieng, 2023)."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    K = Xn @ Xn.T / len(X)
    w = np.linalg.eigvalsh(K)
    w = w[w > 1e-12]
    return float(np.exp(-(w * np.log(w)).sum()))


def redundancy_rate(X: np.ndarray, thresh: float = 0.9) -> float:
    """Share of dialogues with a near-duplicate (cosine > thresh) in the same set."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -1)
    return float((S.max(axis=1) > thresh).mean())


# ---------------- proportions / effect sizes ----------------
def diff_proportions(k1, n1, k2, n2) -> dict:
    """Two-proportion z-test (STAR Sec. 6.2.1)."""
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se if se > 0 else 0.0
    return {"p1": p1, "p2": p2, "diff": p1 - p2, "z": z, "p": 2 * (1 - stats.norm.cdf(abs(z)))}


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (c - h, c + h)


def bootstrap_ci(values, fn=np.mean, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    bs = [fn(rng.choice(v, len(v), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ---------------- agreement ----------------
def krippendorff_alpha(reliability: np.ndarray, level: str = "ordinal") -> float:
    """reliability: raters x items matrix with np.nan for missing."""
    import krippendorff
    vals = np.asarray(reliability, dtype=float)
    if np.unique(vals[~np.isnan(vals)]).size < 2:
        return float("nan")  # all ratings identical: agreement undefined
    return float(krippendorff.alpha(reliability_data=vals, level_of_measurement=level))


def cohen_kappa(a, b) -> float:
    from sklearn.metrics import cohen_kappa_score
    a, b = np.asarray(a), np.asarray(b)
    ok = ~(pd.isna(a) | pd.isna(b))
    if len(set(a[ok]) | set(b[ok])) < 2:
        return float("nan")
    return float(cohen_kappa_score(a[ok], b[ok]))


# ---------------- regression (E2) ----------------
def nested_lrt(df: pd.DataFrame, y: str, base: str, full: str) -> dict:
    """Likelihood-ratio test for nested logistic models (STAR Sec. 6.2.3)."""
    import statsmodels.formula.api as smf
    m0 = smf.logit(f"{y} ~ {base}", df).fit(disp=0)
    m1 = smf.logit(f"{y} ~ {full}", df).fit(disp=0)
    lr = 2 * (m1.llf - m0.llf)
    ddf = m1.df_model - m0.df_model
    return {"LR": lr, "df": ddf, "p": float(stats.chi2.sf(lr, ddf)), "aic0": m0.aic, "aic1": m1.aic,
            "model": m1}
