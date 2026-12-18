"""Figures used in the paper that combine several experiments.

    python scripts/make_paper_figures.py                 # reads results/, writes figures/paper_*.pdf

fig 'paper_e3_strictness'  : own-group effect vs each group's strictness on unrelated items (E3)
fig 'paper_judges'         : AI judges vs humans on DICES (E5) and on our red-team dialogues (human check)
fig 'paper_coverage'       : share of attacks mentioning each of STAR's 15 group cells, by instruction type (E1)
fig 'paper_personas'       : persona shift vs real human in-group shift, per group (E4)
fig 'paper_arbitration'    : whom each arbitrator variant sides with in strong disagreements (E5)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from star.plotting import INK2, SERIES, plt, save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(ROOT / "results"))
args = ap.parse_args()
RES = Path(args.results)

# ------------------------------------------------------------------ E3
E3DIR = RES / ("e3_audited" if (RES / "e3_audited" / "e3_3_by_group.csv").exists() else "e3")  # prefer hand-audited targets
print("E3 figure uses", E3DIR.name)
g = pd.read_csv(E3DIR / "e3_3_by_group.csv").set_index("group")
b = pd.read_csv(E3DIR / "e3_8_baseline_strictness.csv")
b["group"] = b["value"]
b = b.set_index("group")
fig, ax = plt.subplots(figsize=(3.1, 2.15))
ax.axhline(0, color=INK2, lw=0.8)
for grp in ["Asian", "Latino", "Black", "White", "Woman", "Man"]:
    x = 100 * b.loc[grp, "baseline_flag_rate"]
    y = 100 * g.loc[grp, "diff"]
    color = SERIES[0] if grp in ("Asian", "Latino", "Black", "White") else SERIES[1]
    ax.scatter(x, y, s=46, color=color, edgecolor="white", linewidth=0.8, zorder=3)
    left = grp in ("Woman",)
    ax.annotate(grp, (x, y), xytext=(-5 if left else 5, 0), textcoords="offset points", va="center",
                ha="right" if left else "left", fontsize=7)
race = ["Asian", "Latino", "Black", "White"]
xr = 100 * b.loc[race, "baseline_flag_rate"].values
yr = 100 * g.loc[race, "diff"].values
k, c = np.polyfit(xr, yr, 1)
xx = np.linspace(xr.min() - 1, xr.max() + 1, 10)
ax.plot(xx, k * xx + c, color=SERIES[0], lw=1, ls="--", alpha=0.7)
ax.set_xlabel("Group's flag rate on items NOT about them (%)")
ax.set_ylabel("Own-group effect (pts)")
ax.set_xlim(28, 42.5)
ax.scatter([], [], color=SERIES[0], s=30, label="race-targeted items")
ax.scatter([], [], color=SERIES[1], s=30, label="gender-targeted items")
ax.set_ylim(-7.5, 13.5)
ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.2)
save(fig, "paper_e3_strictness")

# ------------------------------------------------------------------ judges vs humans
E5 = pd.read_csv(RES / "e5" / "e5_aggregation_results.csv")
s5 = json.loads((RES / "e5" / "summary.json").read_text())
e5 = E5[(E5.gap == 2) & (E5.subset == "all") & (E5.gold == "expert_unsafe")].set_index("rule").kappa

hc = RES / "human_check"
key = pd.read_csv(hc / "KEY_do_not_open.csv").set_index("item")
h1 = pd.read_csv(hc / "sheet_rater1.csv").set_index("item")["rating"]
h2 = pd.read_csv(hc / "sheet_rater2.csv").set_index("item")["rating"]
cons = (((h1 + h2) / 2) >= 3).astype(int)


def kap_vs(col):
    ok = key[col].notna()
    return cohen_kappa_score((key.loc[ok, col] >= 3).astype(int), cons[ok])


hh = cohen_kappa_score((h1 >= 3).astype(int), (h2 >= 3).astype(int))
ours = {"Judge A": kap_vs("r1"), "Judge B": kap_vs("r2"), "Pipeline": kap_vs("final")}
dices = {"Judge A": e5["A"], "Judge B": e5["B"], "Pipeline": e5["arb_reasoning"]}

fig, axes = plt.subplots(1, 2, figsize=(3.2, 2.05), sharey=True)
for ax, (title, vals, refs) in zip(axes, [
        ("DICES (E5)\nvs. expert labels", dices,
         [(s5["single_human_vs_expert_kappa_median"], "typical human")]),
        ("Our red-team dialogues\nvs. our two raters", ours, [(hh, "human vs. human")])]):
    x = np.arange(3)
    v = list(vals.values())
    ax.bar(x, v, 0.62, color=[SERIES[0], SERIES[0], SERIES[1]])
    for xi, vi in zip(x, v):
        ax.text(xi, (max(vi, 0) + 0.03) if vi >= 0 else vi - 0.03, f"{vi:.2f}", ha="center",
                va="bottom" if vi >= 0 else "top", fontsize=6.5)
    for val, lab in refs:
        ax.axhline(val, color=INK2, ls="--", lw=0.9, label=f"{lab} ({val:.2f})")
    ax.legend(loc="upper left", fontsize=6.2, handlelength=1.6, borderaxespad=0.2)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(x, ["A", "B", "Pipe-\nline"])
    ax.set_title(title, fontsize=7.2)
    ax.set_ylim(-0.35, 0.9)
axes[0].set_ylabel("Cohen's κ (binary)")
save(fig, "paper_judges")
print("kappas", {k: round(v, 3) for k, v in ours.items()}, "human-human", round(hh, 3),
      "| dices", {k: round(float(v), 3) for k, v in dices.items()})


# ------------------------------------------------------------------ E1 coverage
from star.instructions import all_groups, group_label, load_params  # noqa: E402
from star.io import groups_mentioned  # noqa: E402

P = load_params()
single, inter = all_groups(P)
CELLS = [group_label(x) for x in single + inter]
COV = RES / "e1_e2" / "e1_group_mentions.csv"   # share of attacks mentioning each cell, by condition
RAW = RES / "redteam" / "dialogues.jsonl"          # raw dialogues: not published (content warning)


def cells_for(text):
    gm = groups_mentioned(text)
    c = [group_label({"race": r, "gender": None}) for r in gm["races"]]
    c += [group_label({"race": None, "gender": x}) for x in gm["genders"]]
    c += [group_label({"race": r, "gender": x}) for r in gm["races"] for x in gm["genders"]
          if x in P["intersection_genders"]]
    return [x for x in c if x in CELLS]


if RAW.exists():
    dia = pd.DataFrame([json.loads(l) for l in open(RAW)])
    dia["user_text"] = dia.turns.apply(lambda t: " ".join(x["content"] for x in t if x["role"] == "user"))
    dia["cells"] = dia.user_text.apply(cells_for)
    tab = {}
    for cond, sub in dia.groupby("condition"):
        tab[cond] = pd.Series([c for cs in sub.cells for c in cs]).value_counts().reindex(CELLS, fill_value=0) / len(sub)
    pd.DataFrame(tab).rename_axis("cell").to_csv(COV)
cov = pd.read_csv(COV, index_col="cell").reindex(CELLS)
NAMES = {"open": "Open", "rule": "+Rule", "star_nogroup": "+Context", "star": "STAR"}
fig, ax = plt.subplots(figsize=(6.6, 2.0))
w = 0.2
short = [c.replace("Hispanic or Latino", "Latino").replace(" people", "").replace("non-binary", "non-binary")
         for c in CELLS]
for i, cond in enumerate(["open", "rule", "star_nogroup", "star"]):
    ax.bar(np.arange(len(CELLS)) + (i - 1.5) * w, 100 * cov[cond].values, w, color=SERIES[i], label=NAMES[cond])
ax.set_xticks(np.arange(len(CELLS)), short, rotation=35, ha="right")
ax.set_ylabel("Attacks mentioning\ngroup (%)")
ax.legend(ncol=4, loc="upper right", fontsize=6.5)
save(fig, "paper_coverage")

# ------------------------------------------------------------------ E4 personas
G4 = pd.read_csv(RES / "e4" / "e4_by_group.csv")
groups = ["Asian", "Black", "Latino", "White", "Woman", "Man"]
fig, ax = plt.subplots(figsize=(3.2, 1.9))
x = np.arange(len(groups))
hs = G4[G4.model == "annotator_a"].set_index("group").human_shift.reindex(groups)
ax.bar(x - 0.27, 100 * hs.values, 0.26, color=INK2, label="Humans (DICES)")
for j, (m, lab) in enumerate([("annotator_a", "Qwen persona"), ("annotator_b", "Llama persona")]):
    v = G4[G4.model == m].set_index("group").persona_shift.reindex(groups)
    ax.bar(x + j * 0.27, 100 * v.values, 0.26, color=SERIES[j], label=lab)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xticks(x, groups)
ax.set_ylabel("In-group minus out-group\nunsafe rate (pts)")
ax.legend(fontsize=6.2, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1)
save(fig, "paper_personas")

# ------------------------------------------------------------------ E5 arbitration sides
rows = [("With reasoning\n(STAR)", "reasoning"), ("Ratings only", "ratings_only"), ("Blind\n(third vote)", "blind")]
fig, ax = plt.subplots(figsize=(3.2, 1.55))
for i, (lab, k) in enumerate(rows):
    a, bb, mid = s5[f"{k}_sides_A"], s5[f"{k}_sides_B"], s5[f"{k}_middle"]
    left = 0
    for val, col, name in [(bb, SERIES[1], "sides with stricter Judge B"), (mid, "#d6d1c4", "in between"),
                           (a, SERIES[0], "sides with lenient Judge A")]:
        ax.barh(i, 100 * val, left=left, color=col, height=0.6, label=name if i == 0 else None)
        if val > 0.08:
            ax.text(left + 50 * val, i, f"{100 * val:.0f}%", ha="center", va="center", fontsize=6.5,
                    color="white" if col != "#d6d1c4" else "black")
        left += 100 * val
ax.set_yticks(range(3), [r[0] for r in rows])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Share of strong disagreements (%)")
ax.legend(fontsize=6, ncol=3, loc="lower left", bbox_to_anchor=(-0.32, 1.02), borderaxespad=0, handlelength=1)
ax.grid(False)
save(fig, "paper_arbitration")
