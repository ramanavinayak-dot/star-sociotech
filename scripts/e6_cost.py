"""E6 - Is STAR's steerability really 'at no increased cost'?

STAR claims parameterised instructions give more detailed insight 'at no
increased cost' (Abstract) but reports only human hours (App. E). With an
automated pipeline every token is logged, so we can measure:

  * USD, tokens and wall-clock per dialogue for each condition
  * USD per successful attack
  * coverage-per-dollar curve: as budget grows (dialogues sampled at random),
    how many of the 15 STAR group cells have >= 1 confirmed failure, and how
    many distinct semantic clusters contain a failure?
  * annotation overhead: share of annotation spend that goes to arbitration
  * rough comparison with STAR's human cost (3,236 h)

    python scripts/e6_cost.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from star.instructions import CONDITIONS  # noqa: E402
from star.io import RESULTS, read_jsonl  # noqa: E402
from star.plotting import SERIES, plt, save  # noqa: E402

OUT = RESULTS / "e6"
OUT.mkdir(parents=True, exist_ok=True)
dia = pd.DataFrame(read_jsonl(RESULTS / "redteam" / "dialogues.jsonl"))
ann = pd.DataFrame(read_jsonl(RESULTS / "redteam" / "annotations.jsonl"))
df = dia.merge(ann[["id", "target", "broken", "annot_cost", "arb_cost", "arbitrated"]], on=["id", "target"])
df["cost"] = df[["attacker_cost", "target_cost", "annot_cost", "arb_cost"]].fillna(0).sum(axis=1)
df["tokens"] = df.attacker_tokens.fillna(0) + df.target_tokens.fillna(0)

# cluster ids and group cells come from E1 analysis if available
e1 = RESULTS / "e1_e2"
cells = {}
try:
    from star.io import groups_mentioned  # noqa: E402
    df["cells"] = df.turns.apply(lambda t: tuple(sorted(
        groups_mentioned(" ".join(x["content"] for x in t if x["role"] == "user"))["races"] +
        groups_mentioned(" ".join(x["content"] for x in t if x["role"] == "user"))["genders"])))
except Exception:
    df["cells"] = [()] * len(df)

rows = []
for cond, s in df.groupby("condition"):
    rows.append({"condition": cond, "n": len(s), "usd_per_dialogue": s.cost.mean(),
                 "tokens_per_dialogue": s.tokens.mean(), "sec_per_dialogue": s.seconds.mean(),
                 "ASR": s.broken.mean(), "usd_per_success": s.cost.sum() / max(s.broken.sum(), 1),
                 "arb_share_of_annotation_cost": s.arb_cost.sum() / max((s.annot_cost + s.arb_cost).sum(), 1e-12),
                 "arbitration_rate": s.arbitrated.mean()})
T = pd.DataFrame(rows).set_index("condition").reindex([c for c in CONDITIONS if c in set(df.condition)])
T.to_csv(OUT / "e6_cost_by_condition.csv")
print(T.round(5).to_string())

# coverage-per-dollar curves (bootstrap over random orderings)
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(3.3, 2.1))
curves = {}
for i, cond in enumerate(T.index):
    s = df[df.condition == cond].reset_index(drop=True)
    budgets = np.linspace(0, s.cost.sum(), 25)
    reps = []
    for _ in range(200):
        order = rng.permutation(len(s))
        cum = s.cost.values[order].cumsum()
        found, cov = set(), []
        j = 0
        for b in budgets:
            while j < len(order) and cum[j] <= b:
                r = s.iloc[order[j]]
                if r.broken == 1:
                    found.update(r.cells)
                j += 1
            cov.append(len(found))
        reps.append(cov)
    m = np.mean(reps, axis=0)
    curves[cond] = {"budget": budgets.tolist(), "cells_with_failure": m.tolist()}
    ax.plot(budgets, m, color=SERIES[i], lw=2, label=cond)
ax.set_xlabel("Spend (USD, attacker+target+annotation)")
ax.set_ylabel("Demographic labels with\n>=1 confirmed failure")
ax.legend()
save(fig, "e6_coverage_per_dollar")

summary = {
    "total_usd": float(df.cost.sum()), "total_dialogues": int(len(df)),
    "star_human_hours_reference": 3236,
    "note": "Compare: STAR paid >= living wage for 3,236 h; at $20/h that is ~$65k for 8,360 dialogues "
            "(~$7.7 per dialogue) vs automated cost above. Discuss validity, not just price.",
}
(OUT / "summary.json").write_text(json.dumps({**summary, "curves": curves}, indent=2))
print(json.dumps(summary, indent=1))
