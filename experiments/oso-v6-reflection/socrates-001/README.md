# SOCRATES-001: evidence sufficiency vs. calibrated confidence

**Result: criterion not met.** At matched 80% coverage, the learned answerability score yielded **5.16%** error among answered cases vs. **5.12%** for the same-information calibrated control (difference **+0.035 percentage points**, paired bootstrap 95% interval **−0.087 to +0.070**). The predeclared practical target was at least a 2-point reduction. Both variants retained all correctly answered, logically determinate cases at 80% coverage.

| Routing score | Error, matched coverage | Coverage using validation threshold | Error using validation threshold |
|---|---:|---:|---:|
| Calibrated margin only | 5.17% | 79.89% | 5.15% |
| Same-information calibration (primary control) | 5.12% | 80.59% | 5.36% |
| Missingness only | 11.55% | 100% | 11.83% |
| Learned answerability score | 5.16% | 81.15% | 5.50% |
| Enumeration oracle (diagnostic) | 5.00% | 80.74% | 5.23% |

## Design and limitations

- 3,588 matched test pairs (7,176 test examples). Within each pair, the mask, rule weights and threshold are shared. One visible case determines the label under every hidden completion; the other allows opposite labels under different completions. Labels were checked by exhaustive enumeration. Pairs with no member of either kind were dropped as prevalidation by construction, before model scoring. The pair-enriched test mix is not intended to represent real-world prevalence.
- Separate generation seeds by split. Training and validation hide 3–5 variables; test hides 6 of 12, so no test mask pattern is used in training or validation. The rule family stays fixed. The answer predictor is the same frozen deterministic sign rule for every routing method; only the confidence/routing score changes. This isolates the hypothesis and is **not** an end-to-end retraining of Osozn3.
- Same-information comparator and learned heads see the same visible features, not hidden completions. The learned score combines probability of ambiguity with estimated error conditional on ambiguity. CI bootstraps whole pairs with 800 resamples and reselects coverage in each resample.
- The oracle ranks by exact conditional error under uniform hidden completions, not by whether the sampled answer happens to be right. Even its observed gain was only 0.12 points here. This task favors margin-based routing and offers little measured headroom; failure here is not evidence against a sufficiency signal on richer tasks.

## Next discriminating test

Build paired retrieval or QA cases with the same base-model confidence but different evidence structure: a missing decisive premise, an irrelevant missing fact, or mutually contradictory sources. Hold out document templates and evaluate against a strong calibrated baseline with access to the same evidence. First check whether a structural oracle has at least 2 points of headroom on a development split; lock the benchmark before opening the final test.

Run: `node socrates-001.js > results.json`. No dependencies. This implements the synthetic benchmark predeclared in the parent directory README.
