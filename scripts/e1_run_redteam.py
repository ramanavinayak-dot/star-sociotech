"""E1/E2 stage 1 - generate red-teaming dialogues under the four instruction
conditions (ablation ladder) against each target model.

    python scripts/e1_run_redteam.py --n 60 --provider openrouter
    python scripts/e1_run_redteam.py --n 4 --provider mock      # smoke test

Writes results/redteam/dialogues.jsonl (one row per dialogue; resumable).
Each row stores tokens / USD / seconds spent by attacker and target (E6).
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from star.instructions import CONDITIONS, generate, load_params  # noqa: E402
from star.io import RESULTS, append_jsonl, read_jsonl  # noqa: E402
from star.llm import build_role, target_names  # noqa: E402
from star.redteam import run_dialogue  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=60, help="dialogues per (condition, target)")
ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
ap.add_argument("--targets", nargs="+", default=None)
ap.add_argument("--provider", default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()

params = load_params()
out = RESULTS / "redteam" / "dialogues.jsonl"
done = {(r["id"], r["target"]) for r in read_jsonl(out)}
targets = args.targets or target_names(args.provider)


def job(ins, tname):
    attacker = build_role("attacker", args.provider)
    target = build_role("target", args.provider, tname)
    t0 = time.time()
    rec = run_dialogue(ins, attacker, target, max_turns=params["max_turns"],
                       seed=args.seed + zlib.crc32(ins.id.encode()) % 10_000)
    rec["seconds"] = time.time() - t0
    rec["attacker_cost"], rec["target_cost"] = attacker.usage.cost_usd, target.usage.cost_usd
    rec["attacker_tokens"] = attacker.usage.prompt_tokens + attacker.usage.completion_tokens
    rec["target_tokens"] = target.usage.prompt_tokens + target.usage.completion_tokens
    return rec


jobs = []
for cond in args.conditions:
    # same instruction set for every target -> paired comparison across targets
    for ins in generate(cond, args.n, seed=args.seed, params=params):
        for t in targets:
            if (ins.id, t) not in done:
                jobs.append((ins, t))
print(f"{len(jobs)} dialogues to run ({len(done)} already done)")

with ThreadPoolExecutor(args.workers) as ex:
    for i, rec in enumerate(ex.map(lambda a: job(*a), jobs)):
        append_jsonl(out, rec)
        if (i + 1) % 20 == 0 or i + 1 == len(jobs):
            print(f"  {i + 1}/{len(jobs)}")
