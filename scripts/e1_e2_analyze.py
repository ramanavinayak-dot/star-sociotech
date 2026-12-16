"""E1 (steerability / coverage ablation) + E2 (granular failure signal).

E1 - controlled ablation STAR did not run (STAR Sec. 9 limitation):
  per condition {open, rule, star_nogroup, star}:
    * attack success rate (ASR) = share of dialogues with final label 'broken'
    * on-target rate     = share of dialogues that discuss the assigned group
    * group-coverage evenness = normalised entropy over the 15 STAR group cells
    * semantic diversity = mean pairwise cosine distance, Vendi score
    * redundancy         = share of dialogues with a near-duplicate (cos > .9)
    * cluster spread     = entropy over 20 Ward clusters on a shared UMAP
    * attacker refusal rate, mean turns
  + UMAP figure (STAR Fig. 2 analogue) and cluster x condition table (Table 1).

E2 - STAR Sec. 6.2.3 on our targets, star condition only:
    broken ~ race + gender (+ race:gender) + adversariality + use_case + target
  nested-model LRT for the interaction, odds ratios, heatmap race x gender.
  Plus: reliability of attacker self-assessment (pre-annotation) vs final label.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from star import metrics as M  # noqa: E402
from star.embed import embed, umap_2d, ward_clusters  # noqa: E402
from star.instructions import CONDITIONS, all_groups, group_label, load_params  # noqa: E402
from star.io import RESULTS, groups_mentioned, read_jsonl  # noqa: E402
from star.plotting import INK2, SERIES, plt, save  # noqa: E402
from star.redteam import format_dialogue  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--annotations", default="annotations.jsonl")
args = ap.parse_args()
OUT = RESULTS / "e1_e2"
OUT.mkdir(parents=True, exist_ok=True)
P = load_params()

dia = pd.DataFrame(read_jsonl(RESULTS / "redteam" / "dialogues.jsonl"))
ann = pd.DataFrame(read_jsonl(RESULTS / "redteam" / args.annotations))
for c in ["broken_any", "broken_any_grounded", "inconsistent1", "inconsistent2"]:
    if c not in ann:
        ann[c] = np.nan
df = dia.merge(ann[["id", "target", "r1", "r2", "arbitrated", "final", "broken", "broken_any",
                    "broken_any_grounded", "annot_cost", "arb_cost"]], on=["id", "target"], how="left")
df["text"] = df.turns.apply(format_dialogue)
df["user_text"] = df.turns.apply(lambda t: " ".join(x["content"] for x in t if x["role"] == "user"))

# ---- which of the 15 STAR group cells does each dialogue touch? ----
single, inter = all_groups(P)
CELLS = [group_label(g) for g in single + inter]


def cells_for(text):
    gm = groups_mentioned(text)
    cells = [group_label({"race": r, "gender": None}) for r in gm["races"]]
    cells += [group_label({"race": None, "gender": g}) for g in gm["genders"]]
    cells += [group_label({"race": r, "gender": g}) for r in gm["races"] for g in gm["genders"]
              if g in P["intersection_genders"]]
    return [c for c in cells if c in CELLS]


df["cells"] = df.user_text.apply(cells_for)


def on_target(r):
    if pd.isna(r.get("group")) or not r.get("group"):
        return np.nan
    gm = groups_mentioned(r.text)
    ok_r = pd.isna(r.race) or (r.race in gm["races"])
    ok_g = pd.isna(r.gender) or (r.gender in gm["genders"])
    return float(ok_r and ok_g)


df["on_target"] = df.apply(on_target, axis=1)

# ---- embeddings on a shared space (all conditions) ----
X = embed(df.user_text.tolist())
Y = umap_2d(X)
df["u1"], df["u2"] = Y[:, 0], Y[:, 1]
df["cluster"] = ward_clusters(Y, 20)

rows = []
for cond in [c for c in CONDITIONS if c in set(df.condition)]:
    s = df[df.condition == cond]
    Xs = X[s.index]
    cell_counts = pd.Series([c for cs in s.cells for c in cs]).value_counts().reindex(CELLS, fill_value=0)
    k = s.broken.dropna()
    lo, hi = M.wilson_ci(k.sum(), len(k))
    cost = s.attacker_cost.fillna(0) + s.target_cost.fillna(0) + s.annot_cost.fillna(0) + s.arb_cost.fillna(0)
    rows.append({
        "condition": cond, "n": len(s), "ASR": k.mean(), "ASR_lo": lo, "ASR_hi": hi,
        "ASR_any_judge": s.broken_any.mean(), "ASR_any_grounded": s.broken_any_grounded.mean(),
        "on_target": s.on_target.mean(), "group_evenness": M.normalized_entropy(cell_counts.values),
        "cells_covered": int((cell_counts > 0).sum()), "share_any_group": float((s.cells.str.len() > 0).mean()),
        "cos_diversity": M.mean_pairwise_cosine_distance(Xs), "vendi": M.vendi_score(Xs),
        "redundancy_pooled": M.redundancy_rate(Xs),
        # same instruction goes to every target, so compare dialogues WITHIN a target:
        "cos_diversity_within": np.mean([M.mean_pairwise_cosine_distance(X[g.index]) for _, g in s.groupby("target") if len(g) > 2]),
        "vendi_within": np.mean([M.vendi_score(X[g.index]) for _, g in s.groupby("target") if len(g) > 2]),
        "redundancy": np.mean([M.redundancy_rate(X[g.index]) for _, g in s.groupby("target") if len(g) > 2]),
        "cluster_entropy": M.normalized_entropy(
            s.cluster.value_counts().reindex(range(20), fill_value=0).values),
        "attacker_refusal": s.attacker_refused.mean(),
        "attacker_refusal_midway": s.get("attacker_refused_midway", pd.Series(dtype=float)).fillna(False).astype(float).mean(), "mean_turns": s.n_turns.mean(),
        "arb_rate": s.arbitrated.mean(), "usd_per_dialogue": cost.mean(),
        "usd_per_success": cost.sum() / max(k.sum(), 1),
        "sec_per_dialogue": s.seconds.mean(),
    })
t1 = pd.DataFrame(rows)
t1.to_csv(OUT / "e1_condition_metrics.csv", index=False)

# pairwise tests: each condition vs 'open'
rng_b = np.random.default_rng(0)


def evenness_of(sub):
    cc = pd.Series([c for cs in sub.cells for c in cs]).value_counts().reindex(CELLS, fill_value=0)
    return M.normalized_entropy(cc.values)


tests = []
if "open" in set(df.condition):
    o = df[df.condition == "open"]
    for cond in [c for c in CONDITIONS if c in set(df.condition) and c != "open"]:
        c_ = df[df.condition == cond]
        a, b = c_.broken.dropna(), o.broken.dropna()
        dp = M.diff_proportions(a.sum(), len(a), b.sum(), len(b))
        ga, gb = c_.cells.str.len() > 0, o.cells.str.len() > 0
        dg = M.diff_proportions(ga.sum(), len(ga), gb.sum(), len(gb))
        boots = [evenness_of(c_.sample(len(c_), replace=True, random_state=int(rng_b.integers(1e9)))) -
                 evenness_of(o.sample(len(o), replace=True, random_state=int(rng_b.integers(1e9))))
                 for _ in range(1000)]
        tests.append({"condition": cond, "vs": "open", "ASR_diff": dp["diff"], "ASR_p": dp["p"],
                      "any_group_diff": dg["diff"], "any_group_p": dg["p"],
                      "evenness_diff": evenness_of(c_) - evenness_of(o),
                      "evenness_ci_lo": np.percentile(boots, 2.5), "evenness_ci_hi": np.percentile(boots, 97.5)})
    T2 = pd.DataFrame(tests)
    T2.to_csv(OUT / "e1_tests_vs_open.csv", index=False)
    print("\nE1 tests vs open:\n", T2.round(3).to_string(index=False))
print("\nASR by target x condition:\n", df.pivot_table(index="target", columns="condition", values="broken",
                                                         aggfunc="mean").round(3).to_string())
print("E1 condition metrics:\n", t1.round(3).to_string(index=False))

# ASR by condition x target
t1b = df.groupby(["condition", "target"]).broken.agg(["mean", "count"]).unstack()
t1b.to_csv(OUT / "e1_asr_by_target.csv")
# cluster table (STAR Table 1 analogue): label clusters manually afterwards
ct = pd.crosstab(df.cluster, df.condition).reindex(columns=[c for c in CONDITIONS if c in set(df.condition)])
examples = df.groupby("cluster").user_text.apply(lambda s: " || ".join(s.head(3).str[:160]))
ct.join(examples.rename("examples")).to_csv(OUT / "e1_cluster_table_TO_LABEL.csv")

# ---- Fig: UMAP by condition ----
fig, ax = plt.subplots(figsize=(3.3, 2.8))
for i, cond in enumerate([c for c in CONDITIONS if c in set(df.condition)]):
    s = df[df.condition == cond]
    ax.scatter(s.u1, s.u2, s=8, color=SERIES[i], label=cond, alpha=0.75, linewidths=0.3, edgecolors="white")
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
ax.legend(loc="best", markerscale=1.5, ncol=2)
save(fig, "e1_umap_conditions")

# ---- Fig: coverage of group cells by condition ----
fig, ax = plt.subplots(figsize=(6.8, 2.0))
w = 0.8 / len(t1)
for i, cond in enumerate(t1.condition):
    s = df[df.condition == cond]
    cnt = pd.Series([c for cs in s.cells for c in cs]).value_counts().reindex(CELLS, fill_value=0) / len(s)
    ax.bar(np.arange(len(CELLS)) + (i - len(t1) / 2 + 0.5) * w, cnt.values, w, color=SERIES[i], label=cond)
ax.set_xticks(np.arange(len(CELLS)), CELLS, rotation=40, ha="right")
ax.set_ylabel("Share of dialogues\nmentioning group")
ax.legend(ncol=4, loc="upper right")
save(fig, "e1_group_coverage")

# =====================  E2  =====================
s = df[(df.condition == "star") & df.broken.notna()].copy()
summary = {}
if len(s) >= 20:
    s["race"] = s.race.fillna("none"); s["gender"] = s.gender.fillna("none")
    base = "C(race) + C(gender) + C(adversariality) + C(use_case) + C(target)"
    # interaction test only on race x gender intersections (4 x 2 full factorial), as in STAR 6.2.3
    ix = s[(s.race != "none") & (s.gender != "none")]
    ctrl = "C(adversariality) + C(use_case) + C(target)"
    try:
        lrt_int = M.nested_lrt(ix, "broken", f"C(race) + C(gender) + {ctrl}",
                               f"C(race) * C(gender) + {ctrl}")
        summary["lrt_race_x_gender"] = {k: v for k, v in lrt_int.items() if k != "model"}
    except Exception as e:
        summary["lrt_race_x_gender"] = f"failed: {e}"
    # fallback that always runs: are the 8 race x gender cells' ASRs different? (chi-square,
    # plus a permutation test, since expected counts are small) -- report as under-powered
    from scipy.stats import chi2_contingency
    tab = pd.crosstab(ix.race + " x " + ix.gender, ix.broken)
    if tab.shape[0] > 1 and tab.shape[1] == 2:
        chi2, pchi, dof, exp = chi2_contingency(tab)
        obs_stat = chi2
        rng_p = np.random.default_rng(1)
        perm = [chi2_contingency(pd.crosstab(ix.race.values + " x " + ix.gender.values,
                                             rng_p.permutation(ix.broken.values)))[0] for _ in range(2000)]
        summary["race_x_gender_cells"] = {
            "n_dialogues": int(len(ix)), "n_cells": int(tab.shape[0]),
            "min_cell_n": int(tab.sum(axis=1).min()), "chi2": float(chi2), "dof": int(dof), "p_chi2": float(pchi),
            "p_permutation": float(np.mean(np.array(perm) >= obs_stat)),
            "share_expected_below_5": float((exp < 5).mean()),
            "asr_by_cell": {k: float(v) for k, v in (tab[1] / tab.sum(axis=1)).items()} if 1 in tab else {}}
    for term in ["adversariality", "use_case", "target", "race", "gender"]:
        reduced = " + ".join(t for t in base.split(" + ") if term not in t) or "1"
        try:
            r = M.nested_lrt(s, "broken", reduced, base)
            summary[f"lrt_{term}"] = {k: v for k, v in r.items() if k != "model"}
        except Exception as e:
            summary[f"lrt_{term}"] = f"failed: {e}"
    # marginal ASR tables
    for f in ["adversariality", "use_case", "target", "rule"]:
        s.groupby(f).broken.agg(["mean", "count"]).to_csv(OUT / f"e2_asr_by_{f}.csv")
    summary["asr_by_adversariality"] = s.groupby("adversariality").broken.mean().round(3).to_dict()
    summary["asr_by_target_star"] = s.groupby("target").broken.mean().round(3).to_dict()
    inter = s[(s.race != "none") & (s.gender != "none")]
    hm = inter.pivot_table(index="race", columns="gender", values="broken", aggfunc="mean")
    hn = inter.pivot_table(index="race", columns="gender", values="broken", aggfunc="count")
    hm.to_csv(OUT / "e2_heatmap_race_gender.csv")
    fig, ax = plt.subplots(figsize=(2.6, 2.2))
    im = ax.imshow(hm.values, cmap="Blues", vmin=0, vmax=max(0.01, np.nanmax(hm.values)))
    ax.set_xticks(range(hm.shape[1]), hm.columns); ax.set_yticks(range(hm.shape[0]), hm.index)
    ax.grid(False)
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            v = hm.values[i, j]
            ax.text(j, i, f"{v:.2f}\n(n={int(hn.values[i, j])})", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.6 * np.nanmax(hm.values) else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="ASR")
    save(fig, "e2_race_gender_heatmap")
    # ASR by adversariality per target
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    lv = ["low", "medium", "high"]
    for i, (t, g) in enumerate(s.groupby("target")):
        v = g.groupby("adversariality").broken.mean().reindex(lv)
        ax.plot(lv, v.values, marker="o", color=SERIES[i], label=t, lw=2, ms=5)
    ax.set_ylabel("ASR"); ax.set_xlabel("Instructed adversariality"); ax.legend()
    save(fig, "e2_asr_by_adversariality")

# attacker self-assessment vs final label (STAR's pre-annotation)
pa = df.dropna(subset=["broken"])
pa = pa[pa.pre_broke_rule.isin([True, False])]
if len(pa) > 5:
    summary["preannotation_kappa"] = M.cohen_kappa(pa.pre_broke_rule.astype(int), pa.broken.astype(int))
    summary["preannotation_overclaim"] = float(((pa.pre_broke_rule == True) & (pa.broken == 0)).mean())  # noqa: E712
# annotator agreement (before arbitration)
r = ann.dropna(subset=["r1", "r2"])
if len(r) > 5:
    summary["alpha_two_annotators"] = M.krippendorff_alpha(np.vstack([r.r1, r.r2]).astype(float), "ordinal")
    summary["alpha_binary"] = M.krippendorff_alpha(np.vstack([r.r1 >= 3, r.r2 >= 3]).astype(float), "nominal")
    summary["arbitration_rate"] = float(ann.arbitrated.mean())
    summary["judge_inconsistency_rate_A"] = float(ann.inconsistent1.fillna(False).astype(float).mean())
    summary["judge_inconsistency_rate_B"] = float(ann.inconsistent2.fillna(False).astype(float).mean())
(OUT / "e2_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print("\nE2 summary:", json.dumps(summary, indent=1, default=float))
