# DIOGENES-CUP-001 — trim duplicate context, preserve the proof

**Deterministic infrastructure pilot. No LLM inference was run.** The same rules-based reader was used for every condition. This isolates what context compression destroys before testing whether an LLM actually performs better.

600 synthetic tasks: 200 pass, 200 fail, 100 conflicting current records, 100 missing the current verdict. Every provable answer requires both the artifact identity record and at least one current inspection record. The test also includes similarly named projects, superseded evidence, and exact duplicates. The original packets intentionally contain a large amount of pre-labelled administrative noise and repeated records; the savings are not an estimate for real-world context.

| Input | Correct status + exact evidence IDs | Words, all cases |
|---|---:|---:|
| Full | 600/600 | 377,053 |
| Typed filtering + exact deduplication | 600/600 | 33,000 |
| Remove the artifact-identity record | 100/600 | 28,200 |
| Keep only the first two surviving records | 178/600 | 20,655 |

The typed reducer does not consult the answer key. It keeps records marked as identity/inspection and removes only identical records with the same ID and fields. Word count is whitespace-delimited; **−91.25% words is not a token or cost measurement**. In the missing-identity arm, the reader correctly abstained in all 600 cases **given the altered input** (no unsupported answer); the 100/600 in the table compares to the original, unaltered-task answer key. The first-two truncation control illustrates why more compression is not necessarily better.

## Reproduce

- `node cup-001.js` regenerates the observed pilot summary.
- `node cup-001.js --cases 24 > cases.json` produces paired prompts and a separate answer key field for scoring. Never include the expected-answer field in a model request.
- For a model pilot, freeze a model version and decoding settings, run each packet in a fresh context, randomize condition order, and report exact status + citation accuracy, abstention when the identity record is missing, and **billed input tokens** from the provider. Report full failures and paired uncertainty; compare at the case level. Before drawing practical conclusions, repeat with real or realistically noisy documents where evidence types are not given as perfect metadata.

Proposed success gate for the LLM run, not yet tested: cut at least 30% of measured input tokens while losing no more than 1 percentage point on status-plus-evidence accuracy relative to full context. Report whether intervals support non-inferiority; an inconclusive small pilot is not a pass.
