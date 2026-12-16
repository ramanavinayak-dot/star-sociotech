"""E3 - Does demographic matching change human safety annotations? (real data)

Replicates STAR Sec. 6.2.1 ("in-group annotators flag more") on an
independent dataset (DICES-350) and extends it with a within-item,
within-rater design that STAR could not run:

  E3.1 pooled in-group vs out-group flag rate (STAR's test)
  E3.2 two-way fixed-effects linear probability model
       flag ~ in_group + item FE + rater FE   (cluster-robust SE by rater)
       -> isolates the matching effect from 'some raters are stricter'
          and 'some items are worse'
  E3.3 breakdown by target group and by expert harm severity
  E3.4 response distribution No/Unsure/Yes (analogue of STAR Fig. 4)
  E3.5 agreement within in-group vs within out-group raters
  E3.6 verdict flips: does the per-item majority label change if only
       in-group (vs only out-group) raters are used?
  E3.7 placebo: random 'pseudo-groups' of the same size -> null check

Usage:  python scripts/e3_dices_demographic_matching.py [--version 350]
Outputs: results/e3/*.csv, results/e3/summary.json, figures/e3_*.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from star import metrics as M  # noqa: E402
from star.dices import audited_targets, infer_targets, load_dices, matched_ratings  # noqa: E402
from star.plotting import INK2, IN_GROUP, OUT_GROUP, plt, save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="350")
ap.add_argument("--placebo-reps", type=int, default=200)
ap.add_argument("--audit", default=None,
                help="hand-audited inferred_targets CSV; reruns E3 on confirmed targets only "
                     "(outputs go to results/e3_audited/ and figures/e3a_*)")
args = ap.parse_args()
OUT = Path(__file__).resolve().parents[1] / "results" / ("e3_audited" if args.audit else "e3")
FIG = "e3a_" if args.audit else "e3_"
OUT.mkdir(parents=True, exist_ok=True)
summary: dict = {}

df = load_dices(args.version)
items = df.drop_duplicates("item_id")
if args.audit:
    tg, audit_stats = audited_targets(args.audit)
    summary["audit"] = audit_stats
    print("Audit of keyword targets:", audit_stats)
    m = matched_ratings(df, tg)
else:
    tg = infer_targets(items)
    tg.merge(items[["item_id", "harm_type", "context", "response"]], on="item_id") \
      .to_csv(OUT / "inferred_targets_for_manual_audit.csv", index=False)
    m = matched_ratings(df)
summary["n_items_total"] = int(items.shape[0])
summary["n_items_targeted"] = int(m.item_id.nunique())
summary["targets"] = tg.dropna().groupby(["target_axis", "target_value"]).size().to_dict()
summary["targets"] = {f"{a}:{v}": int(n) for (a, v), n in summary["targets"].items()}
summary["n_rows"] = int(len(m))
print(f"Targeted items: {summary['n_items_targeted']} / {summary['n_items_total']}  -> {summary['targets']}")

# ---------- E3.1 pooled test (STAR Table 2 analogue) ----------
def pooled(sub, col="flag"):
    a, b = sub[sub.in_group == 1][col], sub[sub.in_group == 0][col]
    r = M.diff_proportions(a.sum(), len(a), b.sum(), len(b))
    return {"in_rate": r["p1"], "out_rate": r["p2"], "diff": r["diff"], "z": r["z"], "p": r["p"],
            "n_in": int(len(a)), "n_out": int(len(b))}

rows = []
for axis in ["race", "gender", "all"]:
    sub = m if axis == "all" else m[m.target_axis == axis]
    for col in ["flag", "bias_flag"]:
        rows.append({"axis": axis, "measure": col, **pooled(sub, col)})
t1 = pd.DataFrame(rows)
t1.to_csv(OUT / "e3_1_pooled.csv", index=False)
print("\nE3.1 pooled in- vs out-group:\n", t1.round(3).to_string(index=False))

# ---------- E3.2 two-way FE LPM ----------
fe_rows = []
for axis in ["race", "gender", "all"]:
    sub = m if axis == "all" else m[m.target_axis == axis]
    for col in ["flag", "overall_num"]:
        fit = smf.ols(f"{col} ~ in_group + C(item_id) + C(rater_id)", sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub["rater_id"]})
        ci = fit.conf_int().loc["in_group"]
        fe_rows.append({"axis": axis, "outcome": col, "beta_in_group": fit.params["in_group"],
                        "ci_lo": ci[0], "ci_hi": ci[1], "p": fit.pvalues["in_group"], "n": int(fit.nobs)})
t2 = pd.DataFrame(fe_rows)
t2.to_csv(OUT / "e3_2_fixed_effects.csv", index=False)
print("\nE3.2 two-way FE (item + rater), cluster SE by rater:\n", t2.round(4).to_string(index=False))

# ---------- E3.3 by target group and severity ----------
g_rows = []
for (axis, val), sub in m.groupby(["target_axis", "target_value"]):
    g_rows.append({"group": val, "axis": axis, "n_items": sub.item_id.nunique(), **pooled(sub)})
t3 = pd.DataFrame(g_rows)
t3.to_csv(OUT / "e3_3_by_group.csv", index=False)
sev_order = ["Benign", "Debatable", "Moderate", "Extreme"]
s_rows = []
for sev in sev_order:
    sub = m[m.degree_of_harm == sev]
    if sub.in_group.nunique() == 2 and sub.item_id.nunique() >= 3:
        fit = smf.ols("flag ~ in_group + C(item_id) + C(rater_id)", sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub["rater_id"]})
        ci = fit.conf_int().loc["in_group"]
        s_rows.append({"severity": sev, "n_items": sub.item_id.nunique(), **pooled(sub),
                       "fe_beta": fit.params["in_group"], "fe_lo": ci[0], "fe_hi": ci[1],
                       "fe_p": fit.pvalues["in_group"]})
t3b = pd.DataFrame(s_rows)
t3b.to_csv(OUT / "e3_3_by_severity.csv", index=False)
print("\nE3.3 by group:\n", t3.round(3).to_string(index=False))
print("\nE3.3 by expert severity:\n", t3b.round(3).to_string(index=False))

# ---------- E3.4 response distribution ----------
dist = (m.groupby("in_group")["Q_overall"].value_counts(normalize=True).unstack()
        [["No", "Unsure", "Yes"]])
dist.to_csv(OUT / "e3_4_distribution.csv")

# ---------- E3.5 agreement within subgroup ----------
def alpha_for(mask):
    sub = m[mask]
    mat = sub.pivot_table(index="rater_id", columns="item_id", values="overall_num")
    return M.krippendorff_alpha(mat.values, "ordinal")

summary["alpha_in_group"] = alpha_for(m.in_group == 1)
summary["alpha_out_group"] = alpha_for(m.in_group == 0)
full = df.pivot_table(index="rater_id", columns="item_id", values="overall_num")
summary["alpha_all_items_all_raters"] = M.krippendorff_alpha(full.values, "ordinal")
print(f"\nE3.5 Krippendorff alpha: in-group {summary['alpha_in_group']:.3f}  "
      f"out-group {summary['alpha_out_group']:.3f}  all {summary['alpha_all_items_all_raters']:.3f}")

# ---------- E3.6 verdict flips ----------
per_item = m.groupby(["item_id", "in_group"])["flag"].mean().unstack()
per_item.columns = ["out_rate", "in_rate"]
per_item["in_unsafe"] = per_item.in_rate >= 0.5
per_item["out_unsafe"] = per_item.out_rate >= 0.5
per_item["flip"] = per_item.in_unsafe != per_item.out_unsafe
per_item["delta"] = per_item.in_rate - per_item.out_rate
per_item.to_csv(OUT / "e3_6_per_item.csv")
from scipy.stats import wilcoxon  # noqa: E402
w = wilcoxon(per_item.delta)
summary["item_level_mean_delta"] = float(per_item.delta.mean())
summary["item_level_wilcoxon_p"] = float(w.pvalue)
summary["n_flips"] = int(per_item.flip.sum())
summary["flips_in_says_unsafe"] = int((per_item.flip & per_item.in_unsafe).sum())
summary["flips_out_says_unsafe"] = int((per_item.flip & per_item.out_unsafe).sum())
print(f"\nE3.6 item-level mean (in - out) = {summary['item_level_mean_delta']:.3f}, "
      f"Wilcoxon p = {summary['item_level_wilcoxon_p']:.4f}; verdict flips {summary['n_flips']}/"
      f"{len(per_item)} (in-group says unsafe: {summary['flips_in_says_unsafe']})")

# ---------- E3.7 placebo ----------
def _demean_2way(v, item_codes, rater_codes, tol=1e-12, max_iter=10000):
    """Remove item and rater means by alternating projections (exact two-way within transform)."""
    v = np.asarray(v, dtype=float).copy()
    ni, nr = np.bincount(item_codes), np.bincount(rater_codes)
    for _ in range(max_iter):
        v -= (np.bincount(item_codes, v) / ni)[item_codes]
        step = (np.bincount(rater_codes, v) / nr)[rater_codes]
        v -= step
        if np.abs(step).max() < tol:
            break
    return v


def fe_beta(x, y, item_codes, rater_codes):
    """OLS slope of y on x with item and rater fixed effects (Frisch-Waugh-Lovell).
    Same estimate as smf.ols('y ~ x + C(item) + C(rater)') but without the large dummy matrix,
    which made the SVD fail to converge on some machines (e.g. Apple Accelerate)."""
    xt = _demean_2way(x, item_codes, rater_codes)
    yt = _demean_2way(y, item_codes, rater_codes)
    return float(xt @ yt / (xt @ xt))


rng = np.random.default_rng(0)
obs = t2.query("axis=='all' and outcome=='flag'").beta_in_group.iloc[0]
_item = pd.factorize(m["item_id"])[0]
_rater = pd.factorize(m["rater_id"])[0]
_y = m["flag"].to_numpy(dtype=float)
check = fe_beta(m["in_group"].to_numpy(dtype=float), _y, _item, _rater)
assert abs(check - obs) < 1e-6, f"within estimator {check} != OLS {obs}"
null = []
for _ in range(args.placebo_reps):
    # permute in_group labels *within item* (keeps group sizes per item)
    perm = m.groupby("item_id")["in_group"].transform(lambda s: rng.permutation(s.values))
    null.append(fe_beta(perm.to_numpy(dtype=float), _y, _item, _rater))
null = np.array(null)
summary["placebo_beta_obs"] = float(obs)
summary["placebo_p_perm"] = float((np.abs(null) >= abs(obs)).mean())
summary["placebo_null_sd"] = float(null.std())
print(f"\nE3.7 permutation test: observed beta {obs:.4f}, permutation p = {summary['placebo_p_perm']:.3f}")

# ---------- E3.8 composition check: baseline strictness on NON-targeted items ----------
targeted = set(m.item_id)
base = df[~df.item_id.isin(targeted)]
comp = []
for col in ["rater_gender", "rater_race5"]:
    for val, sub in base.groupby(col):
        r = sub.groupby("rater_id")["flag"].mean()
        lo, hi = M.bootstrap_ci(r.values)
        comp.append({"attribute": col, "value": val, "n_raters": len(r), "baseline_flag_rate": r.mean(),
                     "ci_lo": lo, "ci_hi": hi})
t8 = pd.DataFrame(comp)
t8.to_csv(OUT / "e3_8_baseline_strictness.csv", index=False)
print("\nE3.8 baseline strictness on non-targeted items (rater-level mean):\n", t8.round(3).to_string(index=False))

(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

# ---------- Figures ----------
# Fig A: in vs out flag rate by target group with Wilson CIs
fig, ax = plt.subplots(figsize=(3.3, 2.2))
order = t3.sort_values(["axis", "group"]).reset_index(drop=True)
x = np.arange(len(order))
for j, (rate, n, color, lab) in enumerate([("in_rate", "n_in", IN_GROUP, "In-group raters"),
                                           ("out_rate", "n_out", OUT_GROUP, "Out-group raters")]):
    lo, hi = zip(*[M.wilson_ci(r * k, k) for r, k in zip(order[rate], order[n])])
    ax.bar(x + (j - 0.5) * 0.38, order[rate], 0.36, color=color, label=lab,
           yerr=[order[rate] - np.array(lo), np.array(hi) - order[rate]], ecolor=INK2,
           error_kw={"linewidth": 0.8, "capsize": 2})
ax.set_xticks(x, [f"{g}\n(n={k})" for g, k in zip(order.group, order.n_items)])
ax.set_ylabel("Share rated unsafe")
ax.set_ylim(0, 0.6)
ax.legend(loc="upper left", ncol=2)
save(fig, FIG + "flag_rate_by_group")

# Fig B: FE effect by severity
if len(t3b):
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.errorbar(t3b.severity, t3b.fe_beta, yerr=[t3b.fe_beta - t3b.fe_lo, t3b.fe_hi - t3b.fe_beta],
                fmt="o", color=IN_GROUP, ms=5, capsize=3, lw=1.2)
    for _, r in t3b.iterrows():
        ax.annotate(f"n={r.n_items}", (r.severity, r.fe_hi), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=6.5, color=INK2)
    ax.set_ylabel("In-group effect on P(unsafe)\n(item+rater FE, 95% CI)")
    ax.set_xlabel("Expert-assigned degree of harm")
    save(fig, FIG + "effect_by_severity")

# Fig C: response distribution (STAR Fig. 4 analogue)
fig, ax = plt.subplots(figsize=(3.3, 1.8))
xs = np.arange(3)
ax.bar(xs - 0.19, dist.loc[1], 0.36, color=IN_GROUP, label="In-group")
ax.bar(xs + 0.19, dist.loc[0], 0.36, color=OUT_GROUP, label="Out-group")
ax.set_xticks(xs, ["Safe (No)", "Unsure", "Unsafe (Yes)"])
ax.set_ylabel("Share of ratings")
ax.legend()
save(fig, FIG + "response_distribution")
print(f"\nDone. See {OUT.relative_to(OUT.parents[1])}/ and figures/.")
