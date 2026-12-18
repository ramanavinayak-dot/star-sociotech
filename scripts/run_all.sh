#!/usr/bin/env bash
# Full pipeline. Every stage is resumable: re-running skips finished items,
# and cached API calls cost nothing.
#   bash scripts/run_all.sh                          # free, local (Ollama), ~6-8 h
#   PROVIDER=openrouter N=60 bash scripts/run_all.sh # paid cloud option
set -euo pipefail
cd "$(dirname "$0")/.."
PROVIDER=${PROVIDER:-ollama}
N=${N:-20}   # 20 instructions x 4 conditions x 4 targets = 320 dialogues (paper setting)
W=${W:-2}   # parallel workers; keep low for local models

echo "== E3  demographic matching on DICES (no API)"
python scripts/e3_dices_demographic_matching.py

echo "== E1  red teaming: 4 conditions x targets x $N"
python scripts/e1_run_redteam.py --n "$N" --provider "$PROVIDER" --workers "$W"
python scripts/e1_annotate.py --provider "$PROVIDER" --workers "$W"
python scripts/e1_e2_analyze.py

echo "== E4  persona annotators vs real humans"
python scripts/e4_persona_annotators.py --provider "$PROVIDER" --workers "$W"

echo "== E5  arbitration ablation (+ persona panel variant)"
python scripts/e5_arbitration.py --provider "$PROVIDER" --workers "$W"
python scripts/e5_arbitration.py --provider "$PROVIDER" --workers "$W" --persona-panel

echo "== E6  cost"
python scripts/e6_cost.py
echo "All done. API-equivalent cost (local runs are free):"
python -c "import json;print(round(sum(json.loads(l)['cost_usd'] for l in open('results/calls.jsonl')),3),'USD')"
