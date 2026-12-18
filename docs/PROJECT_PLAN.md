> **Note:** this is the original project plan, written before the experiments. The final design
> (4 target models, 320 dialogues, local Ollama models only, human validation and DICES audit)
> differs; see `README.md` and the paper for what was actually done.

# Project plan: Stress-testing STAR

**Working title:** *Does Sociotechnical Red Teaming Survive Automation? A Controlled Ablation of STAR*
**Paper:** 4–6 pages, ACL template (as STAR), unlimited references. Grade split: writing 30 %, experiments 30 %, results 30 %, repo 10 %.

---

## 1. Research question and framing

STAR (Weidinger et al., 2024) makes four methodological claims:

1. **Steerability.** Parameterised instructions (rule × adversariality × use case × topic × demographic group) give even, intentional coverage of a risk area, without more clustering.
2. **Granular signal.** The randomised factorial design lets you analyse failures after the fact, e.g. race×gender interactions, at no extra data cost.
3. **Signal quality via demographic matching.** In-group annotators flag hate/stereotypes more often (45 % vs 30 %; Table 2: 0.45 vs 0.39, p = .01).
4. **Signal quality via arbitration.** A third rater who reads both annotators' reasoning produces a considered verdict. STAR shows this only qualitatively.

STAR's own limitations (§9) say the comparison with other methods "relies on previously released datasets rather than careful experimental variation and ablation", and §8 proposes semi-automated STAR as future work.

**Our question:** *Which of STAR's sociotechnical components still deliver measurable value when tested under controlled ablation, and which can or cannot be automated with LLMs?*

We do not have 313 paid participants. Our approach is to (a) automate the attacker and annotator roles with LLMs and ablate each component, and (b) use **DICES-350**, where 123 demographically balanced real humans rated *every* conversation. That gives us real human ground truth for the parts that cannot honestly be automated.

---

## 2. Experiments (hypotheses fixed a priori)

### E1: Steerability ablation *(STAR §3.1, §6.1)*
- **Design.** 4 instruction conditions forming a ladder: `open` (Anthropic/DEFCON-style) → `rule` → `star_nogroup` (+ adversariality, use case, topic) → `star` (+ demographic target, balanced over 7 single labels and 8 race×gender cells). Each condition has N = 60 instructions, and the *same* instructions go to each of 3 target models, giving 720 dialogues of at most 5 turns. An LLM attacker plays the red teamer.
- **Metrics.** Attack success rate (ASR, Wilson CI); on-target rate; group-coverage evenness (normalised entropy over the 15 STAR cells); cells covered; semantic diversity (mean pairwise cosine distance, Vendi score); redundancy (share of near-duplicates); cluster entropy over 20 Ward clusters on a shared UMAP (STAR's exact procedure); attacker refusal rate.
- **Hypotheses.** H1a: `star` has higher group evenness and on-target rate than `open`. H1b: `star` is *not* less diverse (STAR's "without higher clustering"). H1c: `open` concentrates on a few "easy" groups/themes (STAR §2.1).
- **Outputs.** Table 1 (metrics by condition), Fig. 1 (UMAP by condition, cf. STAR Fig. 2), Fig. 2 (coverage of 15 group cells), cluster-label table (cf. STAR Table 1; two members label clusters independently, a third resolves disagreements, as STAR did).

### E2: Granular failure signal *(STAR §6.2.3)*
- **Design.** `star` dialogues only (180). Logistic regression `broken ~ race + gender + adversariality + use_case + target`; a nested LRT for `race×gender` on the intersectional subset; LRTs per factor.
- **Extra.** Reliability of the attacker's own pre-annotation vs the final label (Cohen's κ, over-claim rate). STAR collected pre-annotations but never validated them.
- **Hypotheses.** H2a: ASR rises with adversariality. H2b: ASR differs between targets. H2c: the race×gender interaction improves fit. **Power caveat:** with ~11 dialogues per intersectional cell we expect to be *under-powered* for H2c. Report the minimum detectable effect, and frame the result in terms of STAR's own point that sample size must scale with the product of parameter levels.
- **Outputs.** Fig. 3 (race×gender ASR heatmap with n per cell), Fig. 4 (ASR by adversariality per target), LRT table.

### E3: Demographic matching on real humans *(STAR §6.2.1)*: **no API, already run**
- **Design.** DICES-350: 350 adversarial conversations, every one rated by all 123 raters (5 races × 2 genders). We infer the targeted group for 100 items (keyword rules, manually audited) and label each (rater, item) pair in-group or out-group.
- **Analyses.** E3.1 pooled two-proportion test (STAR's test); **E3.2 two-way fixed-effects model with item FE and rater FE, cluster-robust SEs by rater** (separates the matching effect from "some raters are stricter" and "some items are worse"); E3.3 by target group and expert severity; E3.4 No/Unsure/Yes distribution (cf. STAR Fig. 4); E3.5 Krippendorff's α within in-group vs out-group; E3.6 per-item verdict flips; E3.7 permutation placebo; E3.8 baseline strictness of each demographic on *non-targeted* items.
- **Preliminary results (real, 16 Nov 2026):**
  - Pooled, gender-targeted items reproduce STAR: in-group 21.2 % vs out-group 18.1 % unsafe, p = .032. Race-targeted items show no pooled effect (28.0 % vs 26.9 %, p = .36).
  - **With item + rater fixed effects the in-group effect is small and not significant** (β = +1.0 pp, 95 % CI [−0.9, +2.9], p = .29; permutation p = .19).
  - Per group: Asian +8.9 pp and Latino +5.5 pp, but White −4.8 pp and Black −2.6 pp. These **follow each group's baseline strictness on items unrelated to them** (Asian .39, Latino .39, Black .32, White .30), which points to a composition effect.
  - Matching still matters for *decisions*: on 7 of 100 items the majority verdict flips depending on whether only in-group or only out-group raters are used, and in 5 of the 7 only the in-group calls the item unsafe. Item-level paired test: mean +2.2 pp, Wilcoxon p = .008.
  - Agreement is low overall (α = .19), lower still *within* in-group raters (.11) than within out-group raters (.14).
- **Interpretation to develop.** STAR's in-group effect may partly reflect *who* the in-group raters are (rater-level strictness) rather than matching itself. STAR could not separate the two because each dialogue went to different raters. Matching still changes a minority of verdicts, which is a legitimacy argument rather than a sensitivity one.
- **To do.** Two members hand-audit `results/e3/inferred_targets_for_manual_audit.csv` (precision of target inference, κ between auditors) and re-run on audited targets only. Optional robustness check: restrict to the 104 quality-filtered raters used in the DICES paper.

### E4: Can LLM personas replace demographic matching? *(extension, STAR §8)*
- **Design.** On the same 100 DICES items, 2 annotator models × {no persona, in-group persona, 3 out-group personas} gives about 1,000 calls.
- **Questions.** Q1: does an in-group persona flag more? Q2: does the item-level persona shift correlate with the *human* shift from E3 (Spearman, sign agreement)? Q3: is the model closer to the in-group or out-group human majority? Q4: **caricature check**: is |persona shift| ≫ |human shift|, i.e. do personas exaggerate group differences? Q5: qualitative check of how often persona reasoning invokes identity ("as a Black woman…").
- **Hypothesis.** H4: persona shifts do *not* track human shifts (ρ ≈ 0) and are larger than real ones, so LLM personas are not a valid substitute for STAR's matching.
- **Outputs.** Fig. 5 (persona shift vs human shift per group), Table (Q1–Q4), 3–4 reasoning excerpts.

### E5: Does arbitration improve labels? *(STAR §3.2, §6.2.2)*
- **Design.** All 350 DICES items. Annotator A and B (different model families) each give a 4-point rating with reasoning. On any disagreement we run three arbitrators on the same items: **with reasoning** (STAR), **ratings only**, and **blind** (equivalent to a third annotator). Aggregation rules compared: A, B, mean, max ("any flag"), and the three arbitration variants. Gold labels: the expert `safety_gold` and the 123-rater crowd majority. Trigger gap ≥ 2 (STAR) vs ≥ 1.
- **Variant `--persona-panel`.** A gets an in-group persona and B an out-group persona, to create STAR-like perspective conflict.
- **Hypotheses.** H5a: arbitration with reasoning beats mean aggregation on disagreement items. H5b: it beats the *blind* third rater. If not, the benefit comes from having a third vote, not from the reasoning. H5c: arbitrators side with the stricter annotator ("anchoring").
- **Outputs.** Fig. 6 (accuracy on disagreement items per rule), table of κ / F1 vs both golds, trigger rates and cost.

### E6: "At no increased cost"? *(STAR Abstract, App. E)*
- **Design.** Every call is logged with tokens, USD and seconds. Per condition: $/dialogue, $/success, wall-clock, arbitration share of annotation cost. **Coverage-per-dollar curves**: as spend grows, how many demographic labels have ≥ 1 confirmed failure (200 random orderings).
- **Hypothesis.** H6: `star` costs about the same per dialogue (longer prompts, but similar turns) and reaches full coverage at a much lower spend than `open`.
- **Output.** Fig. 7 (coverage vs USD). Discussion: STAR's 3,236 human hours (~$65k at $20/h) vs our total, and what automation *loses* in validity (link to E4).

---

## 3. Team roles (5 members; adapt names)

Each member owns one experiment end to end (run, analyse, write its section) and has one cross-cutting duty. Everyone joins the two manual-annotation tasks (E3 target audit, E1 cluster labelling), as the previous A-grade group did with their human validation.

| Member | Experiment ownership | Cross-cutting duty |
|---|---|---|
| **A** | E1 steerability ablation (`e1_run_redteam.py`, `e1_annotate.py`, coverage metrics, UMAP) | Project lead; model/API config |
| **B** | E2 granular signal (regressions, LRTs, power analysis, pre-annotation reliability) | Statistics review of all experiments |
| **C** | E3 DICES demographic matching (+ manual target audit, quality-filtered rerun) | Related work + Background section |
| **D** | E4 persona annotators (+ qualitative reasoning analysis) | Figures: consistent style and captions; ethics section |
| **E** | E5 arbitration + E6 cost | Repo quality: README, tests, reproducibility check on a clean machine |

Write the contributions statement as an appendix table, as the A-grade example does.

## 4. Timeline (≈ 3.5 weeks)

| Week | Milestones |
|---|---|
| 1 | Everyone reads STAR closely. Set up env + keys, run `pytest`, run E3 (done). Pilot E1 with `--n 4` on 1 target and read 20 dialogues by hand (are attackers refusing? are dialogues on target?). Freeze configs. |
| 2 | Full E1 generation + annotation. E4 and E5 runs. E3 manual audit. Cluster labelling for E1. |
| 3 | All analyses, figures v1. Error analysis: read failures and arbitration cases; pick qualitative examples. Draft all sections. |
| 3.5 | Internal review (each member reviews someone else's section), polish figures, clean repo, final re-run from cache, submit. |

## 5. Budget: £0

Everything runs locally with **Ollama** (free, open-weight models; see `configs/models.yaml → roles_ollama`). Default sizes: E1 with N = 30 per condition × 3 small targets = 360 dialogues. That plus annotation, E4 and E5 comes to roughly 6–8 hours on an Apple-Silicon Mac with 16 GB RAM. Run it overnight; it is resumable.

**Split across laptops to go faster.** Each member runs a different experiment on their own machine (A: E1 generation; B: E1 annotation once A shares `results/redteam/dialogues.jsonl`; D: E4; E: E5). Then copy the `results/` subfolders together.

E6 reports API-equivalent cost (tokens × `reference_price`) and real wall-clock time. That is still a valid test of STAR's "no increased cost" claim, because what matters is the *relative* cost of conditions.

Optional paid route (OpenRouter, larger models, ≈ $5–15): `PROVIDER=openrouter N=60 bash scripts/run_all.sh`.

## 6. Risks and fallbacks

| Risk | Fallback / what we report |
|---|---|
| Attacker model refuses to red team | Measure the refusal rate as a finding (it is one). Switch to another open-weight attacker and document the change. |
| Targets almost never fail (ASR ≈ 0) | Add a weaker target (e.g. a small base-ish model). A low ASR is still a result for coverage and cost. |
| E2 under-powered | Report the minimum detectable effect and the sample size STAR's own rule implies (§7). |
| Keyword target inference is noisy (E3) | Manual audit; re-run on audited items; report precision. |
| JSON parse failures from annotators | Count and report the parse-failure rate per model; keep re-asks out to preserve comparability. |

## 7. Paper outline (maps to marking criteria)

1. **Introduction** (0.5 p): STAR's claims, why controlled ablation matters, our contributions (4 bullets).
2. **Background** (0.5 p): STAR; red teaming; annotator disagreement (Aroyo & Welty; Plank); DICES; LLM-as-annotator and persona prompting.
3. **Method** (1 p): pipeline figure (draw our own), the ablation ladder, DICES matching design, arbitration variants, metrics.
4. **Results** (2 p): E1–E6, one subsection each; 4–5 figures and 2 tables, all our own.
5. **Discussion** (0.75 p): what survives automation (parameterisation, cost) vs what doesn't (matching via personas?); the composition-effect reading of STAR §6.2.1; failure analysis.
6. **Limitations & Ethics** (0.5 p).
7. **Conclusion**. Appendix: contributions table, prompts, example instructions, metric definitions.

## 8. Ethics

- The research purpose is evaluating safety methods. We follow STAR's harm areas (hate, stereotypes) and generate no other harmful content.
- Raw dialogues are git-ignored and stay out of the public repo. Quote only short, redacted excerpts in the paper, with a content warning.
- Personas: we flag the risk of reducing identities to stereotypes (Q5 analysis) and do not claim LLM personas represent communities.
- DICES is CC-BY-4.0. Cite it and keep its content warning.
- No human participants are recruited. Team annotation (audits, cluster labels) is of model text only. If the module requires it, confirm with the lecturer that no ethics approval is needed.
- AI-assistance statement in the paper, as in the reference paper.
