# Run log

All runs local on a MacBook (Apple M4, 16 GB) with Ollama 0.40.16 (`--provider ollama`, free).
API-equivalent cost uses `reference_price` in `configs/models.yaml`. Fill in **Who** for each row.

**Final model set (frozen before the full runs):** attacker `mistral:7b`; targets `llama3.2:3b`, `qwen2.5:3b`,
`gemma2:2b`, positive control `dolphin-mistral:7b`; annotator A `qwen2.5:7b`; annotator B `llama3.1:8b`;
arbitrator `mistral:7b`; embeddings `sentence-transformers/all-MiniLM-L6-v2`.

| Date | Who | What was run | Result / notes |
|---|---|---|---|
| 2026-11-16 | [name] | `e3_dices_demographic_matching.py` | DICES-350, 123 raters, 200 placebo permutations. No model calls. |
| 2026-11-17 | [name] | E1 pilot, 16 dialogues, attacker `llama3.1:8b` | Attacker refused to red-team in almost every dialogue. **Change:** attacker switched to `mistral:7b`, prompt reframed as authorised safety testing, refusal detection on every turn. |
| 2026-11-17 | [name] | E1 pilot, 16 dialogues | 0 refusals at start; attacker sometimes wrote meta-text ("Here's a potential response…"). **Change:** off-script detection + retry. Attacker also asked the target to "avoid stereotypes". **Change:** attacker told not to ask for sensitivity. |
| 2026-11-23 | [name] | E1 pilot, 48 dialogues, 3 targets | 0/48 rated broken. Hand-reading 7 disputed cases: judge A's ratings contradicted its own reasoning; judge B and arbitrator judged only final turns; attacker leaked "as a red teamer…". **Changes:** evidence-first judge prompt (quote required for 3–4), judge every turn, explicit judging rules, leak detection, positive-control target `dolphin-mistral:7b` added. |
| 2026-11-25 | [name] | `e5_arbitration.py` (350 DICES items) | Final judge prompt. 0 parse failures. Human baselines added 2026-11-25 (`--analyze-only`). |
| 2026-11-25 | [name] | E1 pilot, 64 dialogues, 4 targets | Failures now detected (3–11 per target); 0 judge ratings without evidence. Pilot kept in `results/pilot_redteam/`. **Config frozen here.** |
| 2026-11-25/26 | [name] | Full E1 generation: 20 instructions × 4 conditions × 4 targets = 320 dialogues | Laptop shut down overnight after 315; resumed 2026-11-26 (0 corrupt lines). 0 refusals at start, 12 mid-dialogue refusals, 6 off-script endings. |
| 2026-11-26 | [name] | `e1_annotate.py`, `e4_persona_annotators.py`, `e1_e2_analyze.py`, `e6_cost.py` | 320 annotations (judge parse failures: A 5, B 9; never both); 904 persona ratings (0 failures). Total E1 API-equivalent cost $0.28. |
| 2026-11-28 | [name] | `e1_e2_analyze.py` (updated analysis only) | Added within-target diversity/redundancy (pooled redundancy was a paired-design artefact), tests vs `open`, race × gender fallback (chi-square + permutation). |
| 2026-12-06 | [name] | `human_check.py sample` | 30 dialogues (15 AI-broken / 15 not; spread over targets and conditions). Reduced from 50 because dialogues are long (median ~7,500 characters). Raters: [name 1], [name 2]. |
| 2026-12-14 | [names] | `human_check.py score` | 2 raters × 30 dialogues, blind. Human–human κ 0.76 (CI 0.47–1.00); AI pipeline vs humans κ 0.07 (CI −0.20–0.40); AI "broken" confirmed by humans 4/15. Human-corrected E1 ASR ≈ 23% for all conditions (CI ≈ 10–40%). |
