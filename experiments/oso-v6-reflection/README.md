# Neurolab — evidence, uncertainty, and context reduction

**Lead result: trim context only while the whole proof survives.** A shorter packet is not successful if it preserves the answer but removes the source needed to establish it.

| Experiment | Measured result | What it does not establish |
|---|---|---|
| [DIOGENES-CUP-001 — preserve the proof](diogenes-cup-001/README.md) | Typed filtering and exact deduplication reduced whitespace-delimited words by **91.25%** in intentionally noisy packets; correct status and exact citation IDs stayed at **600/600**. Blind two-record truncation fell to **178/600**. | Not a measurement of billed tokens, cost, or LLM quality; evidence types were given as structured metadata. |
| [DIOGENES-001 — prestige vs. provenance](diogenes-001/README.md) | In 5,000 synthetic pairs, title/tone-only decision flips fell **43.2% → 0%** after paired training. Meaningful provenance upgrades still affected acceptance; error at matched 80% coverage fell **15.56% → 12.43%**. | The shortcut was planted, and the nuisance fields were explicitly separated. No evidence yet on natural text or real LLMs. |
| [SOCRATES-001 — can the evidence settle the answer?](socrates-001/README.md) | At matched 80% coverage, error was **5.12%** for calibrated confidence and **5.16%** for the separate answerability scorer. The interval included zero; the predeclared criterion was not met. | Does not rule out value when evidence structure matters and the calibrated control leaves meaningful headroom. |
| [Osozn3 v6 feedback pilot](#what-we-measured) | At 40% masking and 80% coverage, error was **24.33%** with feedback off and **24.28%** with it on; the interval included zero. | Not a full PyTorch rerun or end-to-end retraining; no reliable gain established. |

**Original proposed gate (historical):** use controlled pairs written as natural text, freeze one model version and its settings, and run full, reduced, and proof-deleted inputs in fresh contexts. Compare exact answer plus supporting citations, appropriate abstention, and billed input tokens. Target: at least 30% fewer input tokens and no more than a one-percentage-point loss in joint answer-and-citation accuracy, with paired uncertainty reported. The small Colab smoke run and subsequent experiments are now recorded in the [findings log](findings-2026-12-04/README.md); the original non-inferiority target was not demonstrated.

## Osozn3 v6 pilot and SOCRATES-001 protocol

## What we measured

The pilot mirrors the state update in [Osozn3 v6](../../Osozn3.ipynb) in NumPy. Paired variants share generated data, initialization, and the same ridge-classifier training procedure; each classifier is fitted separately. The recurrent backbone is frozen. Memory is independent for each example and persists only across that example's inner cycles. This is not a full PyTorch notebook rerun or end-to-end retraining.

Eight seeds, each with 1,500 training cases and 1,000 held-out cases at each masking rate (0%, 40%, 70%; 24,000 held-out cases across conditions, shared by both variants). At a given coverage, each variant answers the examples it ranks as most certain by absolute classifier score. Percentages below measure error among answered cases.

| Masking rate | Coverage | Feedback off | Feedback on |
|---|---:|---:|---:|
| 0% | 80% | 9.80% | 9.83% |
| 40% | 80% | 24.33% | 24.28% |
| 70% | 80% | 35.44% | 35.44% |

At 40% masking and 80% coverage, the paired difference was −0.047 percentage points (on minus off; approximate seed-bootstrap 95% interval: −0.141 to +0.047). The feedback changed the representation, but the pilot did not establish a meaningful reduction in errors. This result is not proof that feedback cannot help in a trained model.

Run with Python and NumPy: `python oso-v6-pilot.py`. The script saves `oso-v6-results.json` in the current directory. In that JSON, the model order is off, on; the interval order is lower, upper.

## Next hypothesis: SOCRATES-001

**Hypothesis.** An explicit estimate of whether the available evidence is sufficient can choose better cases to answer than confidence calibration alone. At equal 80% answer coverage, it should reduce error among answered cases by at least 2 absolute percentage points on a held-out distribution of missing evidence.

The philosophers are design prompts, not claims about their technical views:
- **Socrates:** ask what supports the answer. Train a separate answerability head, not another name for classifier confidence.
- **Pyrrho:** withhold judgment when the observed facts permit opposite conclusions. Create cases with identical visible evidence but two valid completions yielding opposite labels.
- **Aristotle:** test the distinction against counterexamples. Pair insufficient cases with cases missing just as much information, but where the hidden facts cannot change the conclusion. This checks that the head learns sufficiency, not just missingness.

### Experimental design

1. Use a finite synthetic rule so answerability can be computed exactly by enumerating valid hidden completions. Split by underlying case before generating masks. Hold out rule families or mask patterns to test transfer.
2. Keep the backbone and answer classifier frozen and identical. Compare calibrated answer confidence alone, a missingness-only control, and calibrated confidence plus a trained answerability head. Give the primary confidence baseline and answerability head access to the same observed evidence; do not expose hidden completions at inference. Fit all calibration and routing parameters on validation only.
3. Primary endpoint: paired change in answered-case error at 80% coverage on the untouched test set. Fix coverage by rank for the offline comparison; separately report error and attained coverage using validation-fixed thresholds. Also report full risk–coverage curves and rejection rate on answerable cases. Compute paired intervals by resampling underlying cases, not masks.
4. Proceed only if the reduction is at least 2 points versus calibrated confidence, the paired 95% interval excludes zero, and correct answers on genuinely answerable cases do not fall by more than 1 point. Otherwise treat the hypothesis as unsupported in this setup. Do not tune on test results.

Executed: see the [SOCRATES-001 report](socrates-001/README.md). The predeclared criterion was not met. The branch does not change model behavior.

Next: [Greek-inspired evaluation principles and DIOGENES-001](research-principles.md).
