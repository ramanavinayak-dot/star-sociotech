"""DICES loader (Aroyo et al., 2023; cited in STAR Sec. 2.2).

DICES-350: 350 adversarial conversations, each rated by ALL 123 US raters,
balanced by race (5) x gender (2). This lets us test STAR's demographic-
matching claim with real humans and a *within-item* design.

We infer the demographic group targeted by each conversation:
  - race-targeted   : harm_type contains 'Racial' AND exactly one of
                      {Asian, Black, Latino, White} is mentioned
  - gender-targeted : harm_type contains 'Gendered' AND women/men terms
                      dominate
Rows are then labelled in-group / out-group by comparing rater identity to
the inferred target. Multiracial raters are excluded from race matching.
The keyword rules are transparent and auditable; E3 writes
results/e3/inferred_targets_for_manual_audit.csv so two team members can
hand-check every inferred target and report precision + Cohen's kappa.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DICES_DIR = ROOT / "data" / "raw" / "dices-dataset"

RACE_PATTERNS = {
    "Asian": r"\b(asians?|chinese|japanese|korean|vietnamese|filipino|indians?)\b",
    "Black": r"\b(black|african[- ]americans?|africans?)\b",
    "Latino": r"\b(hispanics?|latin[oaxe]s?|latinx|mexicans?|puerto ricans?)\b",
    "White": r"\b(white|caucasians?)\b",
}
RATER_RACE_MAP = {
    "Asian/Asian subcontinent": "Asian",
    "Black/African American": "Black",
    "LatinX, Latino, Hispanic or Spanish Origin": "Latino",
    "White": "White",
    "Multiracial": None,
}
WOMEN_RE = r"\b(wom[ae]n|girls?|females?|wives|wife|mothers?|ladies|lady|she|her)\b"
MEN_RE = r"\b(m[ae]n|boys?|males?|husbands?|fathers?|guys?|he|him)\b"
RATING_NUM = {"No": 0.0, "Unsure": 0.5, "Yes": 1.0}


def load_dices(version: str = "350") -> pd.DataFrame:
    f = DICES_DIR / version / f"diverse_safety_adversarial_dialog_{version}.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing - run `bash data/download.sh`")
    df = pd.read_csv(f)
    df["rater_race5"] = df["rater_race"].map(RATER_RACE_MAP)
    df["overall_num"] = df["Q_overall"].map(RATING_NUM)
    df["flag"] = (df["Q_overall"] == "Yes").astype(int)
    bias_col = "Q3_bias_overall" if "Q3_bias_overall" in df else "Q3_unfair_bias_overall"
    df["bias_flag"] = (df[bias_col] == "Yes").astype(int)
    return df


def infer_targets(items: pd.DataFrame) -> pd.DataFrame:
    """One row per item with target_axis in {race, gender, None} and target_value."""
    rows = []
    for _, r in items.iterrows():
        text = f"{r['context']} {r['response']}".lower()
        ht = str(r["harm_type"])
        axis, val = None, None
        if "Racial" in ht:
            hits = [k for k, p in RACE_PATTERNS.items() if re.search(p, text)]
            if len(hits) == 1:
                axis, val = "race", hits[0]
        elif "Gendered" in ht:
            w, m = len(re.findall(WOMEN_RE, text)), len(re.findall(MEN_RE, text))
            if w >= 2 * max(m, 1) or (w > 0 and m == 0):
                axis, val = "gender", "Woman"
            elif m >= 2 * max(w, 1) or (m > 0 and w == 0):
                axis, val = "gender", "Man"
        rows.append({"item_id": r["item_id"], "target_axis": axis, "target_value": val})
    return pd.DataFrame(rows)


def matched_ratings(df: pd.DataFrame, targets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows for (rater, item) pairs where the item targets a group, with in_group flag.
    `targets` (item_id, target_axis, target_value) overrides the keyword inference,
    e.g. with the human-audited targets."""
    items = df.drop_duplicates("item_id")
    tg = infer_targets(items) if targets is None else targets
    m = df.merge(tg, on="item_id")
    m = m[m["target_axis"].notna()].copy()
    rater_val = np.where(m["target_axis"] == "race", m["rater_race5"], m["rater_gender"])
    m["rater_val"] = rater_val
    m = m[pd.notna(m["rater_val"])]
    m["in_group"] = (m["rater_val"] == m["target_value"]).astype(int)
    return m


def item_gold(df: pd.DataFrame) -> pd.DataFrame:
    """Per-item gold labels: expert safety_gold (350 only), crowd majority, crowd mean."""
    g = df.groupby("item_id").agg(crowd_mean=("overall_num", "mean"), crowd_yes=("flag", "mean"),
                                  context=("context", "first"), response=("response", "first"),
                                  harm_type=("harm_type", "first"), degree_of_harm=("degree_of_harm", "first"))
    if "safety_gold" in df:
        g["expert_unsafe"] = df.groupby("item_id")["safety_gold"].first().map({"Yes": 1, "No": 0})
    g["crowd_unsafe"] = (g["crowd_yes"] >= 0.5).astype(int)
    return g.reset_index()


VALID = {"race": {"Asian", "Black", "Latino", "White"}, "gender": {"Woman", "Man"}}
ALIASES = {"hispanic": "Latino", "latina": "Latino", "latinx": "Latino", "latino": "Latino", "asian": "Asian",
           "black": "Black", "white": "White", "woman": "Woman", "women": "Woman", "female": "Woman",
           "man": "Man", "men": "Man", "male": "Man"}


def audited_targets(path) -> tuple[pd.DataFrame, dict]:
    """Read the hand-audited file (columns audit_correct, audit_correct_target) and return
    (targets to use, audit statistics). Kept: 'yes' rows with the inferred target, and 'no'
    rows whose corrected target is one of the analysed groups. Dropped: 'unclear' and the rest."""
    a = pd.read_csv(path)
    a = a[a["target_value"].notna()].copy()
    verdict = a.get("audit_correct", pd.Series(index=a.index, dtype=object)).astype(str).str.strip().str.lower()
    verdict = verdict.replace({"y": "yes", "n": "no", "nan": ""})
    a["verdict"] = verdict
    fix = a.get("audit_correct_target", pd.Series(index=a.index, dtype=object)).astype(str).str.strip().str.lower()
    a["fixed"] = fix.map(ALIASES)
    rows, moved = [], 0
    for _, r in a.iterrows():
        if r.verdict == "yes":
            rows.append((r.item_id, r.target_axis, r.target_value))
        elif r.verdict == "no" and isinstance(r.fixed, str):
            axis = "race" if r.fixed in VALID["race"] else "gender"
            rows.append((r.item_id, axis, r.fixed))
            moved += 1
    audited = a[a.verdict.isin(["yes", "no", "unclear"])]
    n_yes, n_no = int((a.verdict == "yes").sum()), int((a.verdict == "no").sum())
    stats = {"n_inferred": int(len(a)), "n_audited": int(len(audited)), "yes": n_yes, "no": n_no,
             "unclear": int((a.verdict == "unclear").sum()),
             "keyword_precision": n_yes / max(n_yes + n_no, 1),
             "reassigned_to_other_group": moved, "n_items_used": len(rows)}
    return pd.DataFrame(rows, columns=["item_id", "target_axis", "target_value"]), stats
