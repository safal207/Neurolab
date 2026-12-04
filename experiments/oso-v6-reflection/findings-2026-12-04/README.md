# Neurolab findings log · 2026-12-04

**Plain-language rule: the current case needs its own evidence.** A toy car passed on a dry track. Moving it to a wet track does not turn the old pass into a current pass. Wait for the wet-track result; if two valid reports disagree, hold the decision for review. A wording-only edit on the same case changes nothing.

## What we keep

1. Bind evidence to its version, place, conditions, scenario and run. On a materially different run, start at WAIT. Discard out-of-scope evidence even when it arrives later.
2. With one applicable signed-off outcome, use it; with a conflict, flag REVIEW; after a valid retraction, recompute. “Signed-off” is a fixture field, not a cryptographic trust claim.
3. For synthetic text, start from one small question with an explicit “outcome not documented” answer. Keep the model advisory: an exact quote does not guarantee correct interpretation.
4. Save negative results as well as improvements. Every finding needs the matched baseline, denominator, raw evidence, a rerun command and a claim it does not support. Do not combine different case sets into one trend.

## Results

| Run | What actually happened | Limit |
|---|---|---|
| Diogenes Cup 002 (Colab smoke) | Qwen input 47,720 → 8,532 tokens (−82.1%); status 14/24 vs 13/24. Strict status + references: 0/24 in both. With decisive evidence removed, 0/24 abstained. | Not evidence of unchanged quality or a billing estimate. |
| [RAW-EVIDENCE-005](evidence/Neurolab-RAW-EVIDENCE-005.zip) | Code chose the scoped records; Qwen classified each note. 21/24 case verdicts, versus 11/24 with keyword control. Three unnecessary abstentions. | The known scope was given. Eighteen unique note texts underlie the 24 cases. A source-correct quote can still be read backward. |
| [RAW-SCOPE-006](evidence/Neurolab-RAW-SCOPE-006.zip) | Whole-packet Qwen 7/28, 14 wrong definitive calls. Scope gate + Qwen 16/28, 9 wrong definitive calls. Scoped keywords also 16/28 with 2 wrong definitive calls, but more missed outcomes. Swapping only the past result changed 1/12 paired decisions. | The alias map was supplied. Agreement with a stale record does not by itself prove copying. |
| [RAW-EXECUTION-007](evidence/Neurolab-RAW-EXECUTION-007.zip) | One question: 26/32. A prior “did it run?” question: 18/32. It suppressed eight correct decisions without reducing wrong definitive calls on this set. | Do not keep this extra model gate. No production guarantee; this set has no mixed-version packets. |
| [TRANSITION-008](evidence/Neurolab-TRANSITION-008.zip) | 24 synthetic routes, 216 labeled event steps. Carry last verdict 96/216; latest result for current attempt 184/216; current context, evidence, and conflict handling 216/216. Premature final calls: 104, 24, 0. | Structured unit test only. No model was run; no source authentication or real-world latency was measured. |

Diogenes suggests cutting unnecessary steps; Heraclitus suggests checking what changed; Aristotle and the Pyrrhonists suggest testing the chain and holding at disagreement. The transition metaphor inspired by the six bardos is an analogy for a state machine, not a claim about a Buddhist teaching proving an engineering result.

The linked archives contain the synthetic materials and recorded outputs. See [SHA-256 manifest](manifest.json). Run the latest transition benchmark without extra dependencies: python3 transition.py. It writes trajectory.json in the working directory. Nothing here changes the live runtime, model, or existing notebook.
