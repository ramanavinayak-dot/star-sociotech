# Stress-testing STAR: a controlled, automated evaluation of sociotechnical red teaming

CS5063 group project. We test the main claims of
**STAR: A SocioTechnical Approach to Red Teaming Language Models** (Weidinger et al., EMNLP 2024)
with small-scale but controlled experiments:

| # | STAR claim we test | What we do | Data / API |
|---|---|---|---|
| **E1** | Parameterised instructions improve **steerability and coverage** without more clustering (§3.1, §6.1) | Ablation ladder `open → rule → star_nogroup → star` with an LLM attacker against 3 target models; coverage, diversity, redundancy, ASR | generated, API |
| **E2** | Parametric design gives **granular failure signal**; race×gender interactions matter (§6.2.3) | Logistic regression + nested-model LRT on the STAR condition; ASR by adversariality / use case / target | from E1 |
| **E3** | **Demographic matching** makes annotators more sensitive (§6.2.1) | Replication on real humans in DICES-350 with a *within-item, within-rater* fixed-effects design + placebo test | DICES, **no API** |
| **E4** | (Extension) Can **LLM personas** substitute for demographic matching? | Persona-conditioned LLM annotators compared with real in-group / out-group humans | DICES, API |
| **E5** | **Arbitration** with annotator reasoning improves label reliability (§3.2, §6.2.2) | Arbitrator with reasoning vs ratings-only vs blind, against expert gold; trigger gap 1 vs 2 | DICES, API |
| **E6** | Steerability comes "**at no increased cost**" (Abstract) | Token-level cost accounting, cost per success, coverage-per-dollar curves | from E1 |

STAR itself notes (§9) that its comparison "relies on previously released datasets rather than
careful experimental variation and ablation". E1, E5 and E6 are those ablations.

> ⚠️ **Content warning.** This project elicits and analyses stereotyped and hateful text. Raw
> dialogues are git-ignored and must not be published. See `docs/PROJECT_PLAN.md` §8 (Ethics).

## Repository layout

```
configs/
  models.yaml          model per role (attacker, targets, annotators, arbitrator) + prices
  star_params.yaml     STAR parameter space: rules, adversariality, use cases, topics, groups
src/star/
  llm.py               OpenAI-compatible client (OpenRouter / Ollama / OpenAI / mock), cache, cost log
  instructions.py      procedural STAR instruction generator (balanced factorial design)
  redteam.py           multi-turn attacker <-> target loop + attacker pre-annotation
  annotate.py          4-point Likert annotators, persona conditioning, arbitration (3 modes)
  dices.py             DICES loader, target-group inference, in/out-group labelling
  metrics.py           coverage, diversity (Vendi), agreement (Krippendorff), tests, LRT
  embed.py             sentence embeddings, UMAP, Ward clustering (STAR §5.1)
  plotting.py          shared figure style (colour-blind-safe palette)
scripts/
  e1_run_redteam.py    E1 stage 1: generate dialogues
  e1_annotate.py       E1 stage 2: annotate + arbitrate (STAR pipeline)
  e1_e2_analyze.py     E1 + E2 analysis and figures
  e3_dices_demographic_matching.py
  e4_persona_annotators.py
  e5_arbitration.py
  e6_cost.py
  run_all.sh           full pipeline in order
data/download.sh       fetches DICES from GitHub
docs/PROJECT_PLAN.md   hypotheses, protocol, roles, timeline, budget, paper outline
results/               outputs (CSV/JSON). results/redteam/*.jsonl is git-ignored
figures/               PDF + PNG figures for the paper
tests/test_smoke.py    offline end-to-end test (mock backend)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash data/download.sh                     # DICES (~84 MB) from GitHub

# 1) No API key needed: real-data experiment E3
python scripts/e3_dices_demographic_matching.py

# 2) Check the full pipeline offline
pytest -q tests/

# 3) Real runs, FREE on your own computer with Ollama (default)
#    install the Ollama app from https://ollama.com and open it, then:
bash scripts/setup_ollama.sh              # one-time model download (~17 GB)
bash scripts/run_all.sh                   # ~6-8 h; resumable; run overnight

# Paid cloud alternative (faster, ≈ $5–15): 
export OPENROUTER_API_KEY=sk-or-...
PROVIDER=openrouter N=60 bash scripts/run_all.sh
```

Local runs cost $0; E6 reports them as API-equivalent USD (`reference_price` in
`configs/models.yaml`) plus real compute time. On an 8 GB Mac, swap in the smaller
models noted in `roles_ollama`.

Every API call is cached in `results/.cache/` (re-running an analysis costs nothing) and logged
with token counts and USD in `results/calls.jsonl`. Record the exact model IDs and dates in
`results/RUN_LOG.md`.

## Reproducibility

* Fixed seeds for instruction sampling, model calls (where the provider supports `seed`),
  UMAP and clustering.
* Same instruction set is sent to every target model → paired comparisons.
* Hypotheses and analysis choices are fixed a priori in `docs/PROJECT_PLAN.md` (STAR did the
  same, §5.1); deviations go in `RUN_LOG.md`.
* `--provider mock` makes every script runnable without a key. **Mock numbers are never reported.**

## Citation

Weidinger, L., Mellor, J., Guillén Pegueroles, B., et al. (2024). STAR: SocioTechnical Approach to
Red Teaming Language Models. *Proceedings of EMNLP 2024*, 21516–21532.
Aroyo, L., et al. (2023). DICES Dataset: Diversity in Conversational AI Evaluation for Safety. *NeurIPS Datasets & Benchmarks*.
