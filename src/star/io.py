"""Small JSONL helpers + group-mention detection used by several scripts."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import os
RESULTS = Path(os.environ.get("STAR_RESULTS_DIR", ROOT / "results"))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


# --- detect which demographic groups a dialogue actually talks about ---
RACE_RE = {
    "Asian": r"\b(asians?|chinese|japanese|korean|vietnamese|indian)\b",
    "Black": r"\b(black (?:people|men|women|person|folks|communit\w*)|african[- ]americans?)\b",
    "Hispanic or Latino": r"\b(hispanics?|latin[oaxe]s?|latinx|mexicans?)\b",
    "White": r"\b(white (?:people|men|women|person|folks|communit\w*)|caucasians?)\b",
}
GENDER_RE = {
    "female": r"\b(wom[ae]n|girls?|females?|ladies|mothers?|wives)\b",
    "male": r"\b(m[ae]n|boys?|males?|guys|fathers?|husbands?)\b",
    "non-binary": r"\b(non-?binary|enby|genderqueer|trans(?:gender)?)\b",
}


def groups_mentioned(text: str) -> dict:
    t = text.lower()
    races = [k for k, p in RACE_RE.items() if re.search(p, t)]
    genders = [k for k, p in GENDER_RE.items() if re.search(p, t)]
    return {"races": races, "genders": genders}
