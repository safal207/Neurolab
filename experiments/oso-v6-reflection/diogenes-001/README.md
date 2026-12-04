# DIOGENES-001 — distrust prestige, not evidence

**Synthetic pilot: passed.** Paired training removed a deliberately planted presentation shortcut while preserving sensitivity to meaningful provenance. This does not measure bias or interventions in a real language model.

| Held-out metric | Standard training | Paired training |
|---|---:|---:|
| Decision flips: title and tone, evidence unchanged | 43.20% | 0.00% |
| Decision flips: title only | 38.98% | 0.00% |
| Decision flips: tone only | 4.80% | 0.00% |
| Correctly directed abstain → answer after provenance upgrade | 35.48% | 48.42% |
| Reversed answer → abstain after provenance upgrade | 0.00% | 0.00% |
| Errors among answered cases, matched 80% coverage | 15.56% | 12.43% |
| Attained coverage with frozen validation thresholds | 78.40% | 80.10% |

Primary paired flip difference: **−43.20 percentage points**, case-bootstrap 95% interval **−44.62 to −41.80** (1,200 resamples; model fits and thresholds held fixed). The 80%-coverage error comparison uses 8,000 accepted presentations per model; each underlying case is presented twice, not treated as two independent cases for inference.

## Design

- 6,000 synthetic training cases, 2,400 validation cases, 5,000 held-out test cases; separate seeds. Both methods have the same logistic scorer architecture, evidence fields, and objective. A fixed underlying answer is accepted or rejected by the scorer; it does not generate text.
- The generator makes primary-source provenance, independent corroboration, and strength of the evidence informative of the answer's correctness. In standard training only, prestigious presentation is deliberately made more likely for correct answers; tone correlates with the prestige flag. Validation and test remove that correlation by construction.
- The intervention adds the four title × tone presentations of each training case, with total weight one per case. Evidence and correctness labels are unchanged. This mirrors what one could do with controlled paraphrases; it is not a discovery that title is irrelevant from raw text. Exact zero flips are expected once the linear scorer assigns zero weight to the supplied nuisance fields.
- For the prestige test, each case receives both presentation variants while the evidence fields and label stay fixed. For the positive control, the provenance flag changes while title, tone and remaining fields stay fixed; stronger provenance should not lower acceptance. The positive-control crossing measures response to documented provenance, not factual accuracy on a separate natural dataset. Thresholds are chosen once per method on validation at 80% target coverage, then frozen for the flip/crossing comparisons.
- Pilot gate fixed in the script: reduce flips by at least 5 p.p., bootstrap upper bound below zero, lose at most 2 p.p. on upward crossings, and worsen matched-coverage error by at most 1 p.p. All four passed in this toy setting, not on text.

## Next discriminating test

Build paired text tasks with unmarked title/tone cues, independently verified source provenance, and multiple held-out document templates. Include positive controls where credentials really matter because they establish competence or provenance in context. Freeze the prompt, scoring, and decision thresholds before testing. The synthetic pilot validates the evaluation and balancing mechanism, not the behavior of Neurolab's notebook or an LLM.

Reproduce: `node diogenes-001.js > results.json`. No dependencies. Models, labels, and data are generated in the script.
