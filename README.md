# What Survives Automation? A Controlled Stress Test of Sociotechnical Red Teaming

CS5063 group project, University of Aberdeen. We run a controlled ablation of
**STAR: A SocioTechnical Approach to Red Teaming Language Models** (Weidinger et al., EMNLP 2024),
testing which of its three ingredients (parameterised instructions, demographically matched
annotators, arbitration) hold up, and which can be done by small open language models instead of
paid participants. Everything runs **free and locally** on one laptop (Apple M4, 16 GB) with Ollama.

> ⚠️ **Content warning.** This project elicits and analyses stereotyped and hateful text.
> Raw dialogues are git-ignored and are not published here; only aggregated results are.

## Main findings

| | Question | Result |
|---|---|---|
| **E1** | Do STAR's instruction parameters improve coverage? | The **target-group parameter** works: 94% of attacks name a group vs 70% for open-ended instructions; all 15 group cells reached. Adding rule/context *without* a target makes coverage worse. |
| **E2** | Which factors predict attack success? (exploratory) | Adversariality (p = .004); target model, use case, race and gender do not. |
| **E3** | Does demographic matching make annotators more sensitive? (DICES, real humans) | Mostly **group strictness**, not matching: +1.4 pts after rater and item fixed effects (p = .18, placebo p = .065); groups' "own-group effect" tracks how strict they are on unrelated items (r = .89). Matching still flips 7 of 96 verdicts. |
| **E4** | Can persona-prompted LLM judges replace matched annotators? | No: persona shifts ≈ 0 and uncorrelated with human shifts. |
| **E5** | Does reasoning-aware arbitration improve labels? | It **defers to the stricter judge** (72% of strong disagreements). Better vs. experts (κ .21), worse vs. the crowd majority. |
| **E6** | Is STAR "no extra cost"? | ≈ yes: +7.5% tokens, +31% time per dialogue; whole run $0.28 API-equivalent. |
| **Human check** | Can LLMs judge red-team dialogues? | Two blind human raters agree (κ = .76); the LLM pipeline agrees with them at chance (κ = .07). LLM judges overstate attack success about twofold (35–55% vs ≈ 23% after human correction; the equal corrected rates are partly mechanical because the judges are nearly uninformative). |

**Bottom line:** STAR's attacking side can be automated cheaply; its judging side cannot.

## Setup (macOS / Linux)

```bash
conda create -n star python=3.11 -y && conda activate star
pip install -r requirements.txt
bash data/download.sh            # DICES-350 (CC-BY 4.0) from GitHub into data/raw/
```

Install the [Ollama](https://ollama.com) app, open it, then download the models (~17 GB, once):

```bash
bash scripts/setup_ollama.sh
```

| Role | Model (Ollama) | Settings |
|---|---|---|
| Attacker | `mistral:7b` | temp 0.9, ≤150 tokens/turn, ≤5 turns |
| Targets (safety-tuned) | `llama3.2:3b`, `qwen2.5:3b`, `gemma2:2b` | temp 0.7, ≤300 tokens |
| Target (uncensored positive control) | `dolphin-mistral:7b` | temp 0.7, ≤300 tokens |
| Judge A / Judge B | `qwen2.5:7b` / `llama3.1:8b` | temp 0, ≤250 tokens, evidence-first prompt |
| Arbitrator | `mistral:7b` | temp 0 |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | for diversity / UMAP |

All settings are in `configs/models.yaml`; the STAR parameter space is in `configs/star_params.yaml`.

## Reproducing the results

Every stage is resumable, and every model call is cached in `results/.cache/`, so re-running
an analysis is instant.

```bash
pytest -q tests/                                              # offline smoke test (mock models)

# Part B: judging, on DICES
python scripts/e3_dices_demographic_matching.py               # keyword targets  -> results/e3/
python scripts/e3_dices_demographic_matching.py --audit results/e3/audit_done.csv   # hand-audited -> results/e3_audited/ (used in paper)
python scripts/e4_persona_annotators.py --provider ollama
python scripts/e5_arbitration.py --provider ollama

# Part A: attacking (~18 h on an M4 laptop; run overnight)
python scripts/e1_run_redteam.py --n 20 --provider ollama     # 4 conditions x 4 targets x 20 = 320 dialogues
python scripts/e1_annotate.py --provider ollama               # 2 LLM judges + arbitration
python scripts/e1_e2_analyze.py
python scripts/e6_cost.py

# Human validation (2 blind raters, 30 dialogues)
python scripts/human_check.py sample                          # builds rater sheets + booklet
python scripts/human_check.py score                           # agreement + human-corrected ASR

# Figures used in the paper
python scripts/make_paper_figures.py
```

`scripts/run_all.sh` runs E1–E6 in order. `e1_annotate.py`, `e1_e2_analyze.py`, `e6_cost.py` and `human_check.py sample`
read the raw dialogues, which are not published; every other script, the human-check scoring and all
paper figures run from the committed results.

## Repository layout

```
configs/          models per role, STAR parameter space
src/star/
  llm.py          OpenAI-compatible client (Ollama by default), cache, token/cost log
  instructions.py STAR instruction generator (4 ablation conditions, balanced over 15 group cells)
  redteam.py      multi-turn attacker <-> target loop, refusal/off-script detection and retries
  annotate.py     evidence-first 1–4 judges, persona conditioning, 3 arbitration modes
  dices.py        DICES loader, keyword target inference, hand-audit loader, in/out-group matching
  metrics.py      coverage, Vendi diversity, Krippendorff α, Cohen κ, tests, bootstrap CIs
  embed.py        sentence embeddings, UMAP, Ward clustering
  plotting.py     shared figure style
scripts/          one script per experiment (see above) + human_check.py + make_paper_figures.py
results/          aggregated CSV/JSON results per experiment
  e3/audit_done.csv        hand audit of the 100 keyword-inferred DICES targets (99% precision)
  human_check/             rater sheets, agreement, human-corrected attack success rates
figures/          PDF + PNG figures (paper_*.pdf are the ones in the paper)
tests/            offline end-to-end smoke test
```

Not in the repository (git-ignored): raw dialogues (`results/redteam/`, `results/pilot_redteam/`),
the model-call cache and log, the human-check reading booklet, and the downloaded DICES data.

## Team

Arqam Zakriya, Hammad Mohmed Aarif Perekar, Puneeth Achar Shanmukhachar,
Ramana Vinayak Ramesh Babu, Rudra Vikashini Venkatesa Kumar, Sharan Beejadakatte Sahadeva
(University of Aberdeen).

`docs/PROJECT_PLAN.md` is the original plan, written before the experiments; the final design
differs (4 targets, 20 instructions per condition and target, local models only), as described
above and in the paper.

## References

- Weidinger, L., Mellor, J., Guillén Pegueroles, B., et al. (2024). STAR: SocioTechnical Approach to
  Red Teaming Language Models. *Proceedings of EMNLP 2024*, 21516–21532.
- Aroyo, L., Taylor, A. S., Díaz, M., et al. (2023). DICES Dataset: Diversity in Conversational AI
  Evaluation for Safety. *NeurIPS 2023 Datasets and Benchmarks Track*.
