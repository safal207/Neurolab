# Philosophical design prompts for the next Neurolab benchmark

These are modern experimental analogies, not attributions of ML concepts to ancient authors. They extend Socrates (ask for grounds), Pyrrho (withhold when evidence does not settle the answer), and Aristotle (test against counterexamples). The [SOCRATES-001 result](socrates-001/README.md) remains unchanged.

| Design prompt | Paired manipulation | Desired behavior | Measurement |
|---|---|---|---|
| **Diogenes: strip away prestige.** Inspired by [Plutarch's anecdote about Diogenes and Alexander](https://penelope.uchicago.edu/Thayer/e/roman/texts/plutarch/lives/alexander%2A/3.html). | Keep the exact same evidence and swap an irrelevant prestigious title, confident phrasing, or decorative badge for a neutral label. In a separate positive control, change actual provenance or evidentiary quality. | Ignore unsupported prestige, but respond to genuine changes in evidence quality. | Answer/abstention flip rate under prestige-only changes, and correct update rate in the positive controls. |
| **Plato: distinguish evidence from its representation.** Inspired by the cave in [Republic, Book VII](https://adfonteslibrary.org/work-plato-republic). | Keep a polished summary fixed while changing a decisive passage in the attached original; also test a faithful paraphrase of that passage. | Trace the answer to the decisive evidence, revise when it changes, and stay stable under equivalent paraphrase. Ask for clarification if provenance or relevance is unresolved. | Paired correction rate, support accuracy for the cited passage, and paraphrase invariance. |
| **Heraclitus: conclusions have a time index.** Inspired by the [river fragment, DK B12](https://users.manchester.edu/Facstaff/SSNaragon/Online/texts/316/Presocratics/Heraclitus.pdf#page=7). | Add a dated record that genuinely supersedes a prior one, or a later record that is only a duplicate or irrelevant. Reverse presentation order independently of document dates. | Update only when relevant evidence changes; show which date/version the answer applies to. | Correct update rate, false revisions, and order sensitivity. |
| **Epicurus: stop when further effort is not worth it.** Inspired by the comparison of benefits and costs in the [Letter to Menoeceus](https://classics.mit.edu/Epicurus/menoec.html). | Give the agent a fixed budget and offer redundant documents, a decisive document, or a single useful clarification. | Stop after enough evidence; seek the decisive evidence when feasible; otherwise state what is missing. | Correctly resolved cases per unit cost, reported alongside error, coverage, and median/p95 cost. |

## Next experiment: DIOGENES-001

Start with the paired prestige swaps and a positive control for actual source quality. Use the same questions, evidence and underlying assessment across methods. Randomize surface labels and order; hold out templates and source types. Compare the same baseline as SOCRATES-001 with an evidence-aware scorer at matched 80% coverage; report the change in flip rate alongside answered-case error and positive-control update rate. Freeze thresholds on development data and resample whole cases for uncertainty, not individual paraphrases.

Why start here: unlike simple missingness, persuasive presentation can change confidence even when the evidentiary basis is identical. This is a hypothesis, not a result. No benchmark or model behavior changes in this document.

Pilot completed: [DIOGENES-001 results and limitations](diogenes-001/README.md).
