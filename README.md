# ai

Brigid Bernier and Claude (Anthropic), December 2026. Brigid's AI research files, kept apart from the geology repositories.

## Scope

- Open-weight GPT-2-family models only. Every record carries `src: internal`.
- No hosted model's weights are reconstructed.
- No Claude API data is in this repository. Nothing here is attributed to, or compared with, a Claude model.
- Full report: `weight-provenance/records/analysis/REPORT.md`. Audit board: `weight-provenance/audit/LEDGER.md`.

## Result in one paragraph

We asked whether a model's answers alone (black-box) can show which model it was trained from. On 169 GPT-2-family
models, no clock tested does. All four clocks move with the amount of training, not with ancestry.
**Negative result first, and it is the headline.** An audit in December 2026 (four further tests) changed no
headline conclusion.

## For AI-safety and interpretability researchers

**What was measured.** Four black-box "clocks": answers to number lists (A), rare-token preambles (B), unprompted
distributions (C), long-position probes (D). Each model's answers are compared with GPT-2's, as an angle in degrees.
Weights are compared on a separate ruler, also in degrees (0 is identical, about 90 is unrelated). The question: does
answer distance track family (ancestry) or only weight distance (dose)?

**What held up.**

| Finding | Number (REPORT.md) |
|---|---|
| Clocks are precise | signal 25 to 195 times the noise |
| Answers move steadily with weights | 60 to 250 degrees of answer per degree of weight on a controlled fine-tune; after 100 steps (0.30° of weights) GPT-2's answers moved 19° to 33° |
| Weight ruler reproduces | 0.3017° (runner, reference) against 0.3013° (Mac); torch version and machine both differ |
| Clocks hold some neighbour information | hold-out balanced accuracy 0.57 to 0.82, permutation p = 0.001 each |
| Fisher-Rao prediction of lab degrees per degree (B6) | measured / predicted 1.046 (1.017 to 1.084) in the registered small-edit regime |
| Clocks agree on ranking GPT-2 small descendants (B5) | Kendall's W 0.885 (0.839 to 0.921); 0.733 (0.658 to 0.788) with weight dose removed |

**What did not hold up.**

| Finding | Number (REPORT.md) |
|---|---|
| No high-closure clock | every clock's family score is 0.47 to 0.53; all intervals include 0.5 |
| Rare tokens do not help | rare and common preambles score 0.472 and 0.477 at 8 tokens |
| Clocks are not independent | B and D rank model pairs like A (Spearman 0.89 to 1.00) |
| Combining clocks | A with the best other clock does not beat A (McNemar p = 1.0) |
| Closure dose w50 (weight angle at which half the above-chance neighbour signal is gone) | 0.38° (A bounce) to 10.3° (C); intervals span a factor of 6 to 29, so do not rank overlapping readouts |
| Neighbour hit rate at high dose | 20° to 90° bin (16 models): every readout within about 0.15 of chance 0.59 |
| Partial Mantel (B3) | partial r +0.12 (C) to +0.31, wrong sign for ancestry; the control is almost the family label (-0.76), so the test is weak |
| MSWD-style consistency | dropped as not interpretable (readouts share no scale) |
| Conversation Cloud methods | gap-rule signature collapses to a fair die for 137 of 169 models; batch unmixing ARI 0.84 against 0.11 by tree |
| Not read | GPT-2 XL family (10 models, out of memory); five large or medium models |

All four audit tests pass Benjamini-Hochberg at q = 0.05 (B5, B6, B3, B4; adjusted p 0.0010 to 0.0105).

**Two different "degrees per degree".** The lab number (B6, stories260K, stories15M) is **teacher-forced** on small lab
models. The hub clocks' numbers (60 to 250, above) are angles between the answer distributions of hub models,
measured from their own sampled answers. They are not comparable, and B6 does not touch the hub clocks. B6 also found that the tied embedding leaves the band from about
0.1° predicted; transformer matrices stay inside [0.9, 1.1] to roughly 1° and break at several degrees.

**Rerun.** From `weight-provenance/`. `score_clocks.py`, `groups.py`, `followup.py` and the B3 to B5 scripts need
`numpy` and `scipy` only; `cloud_checks.py` also needs `torch` and `scikit-learn`. No network is needed beyond the
GPT-2 file below.

```
python3 score_clocks.py && python3 groups.py && python3 cloud_checks.py --gpt2 <gpt2 safetensors> && python3 report.py
python3 followup.py                              # step 0 on the full sample
python3 audit/analysis/b3_partial_mantel.py      # also b4_w50_bootstrap.py, b5_kendall_w.py
python3 audit/analysis/b6_fisher_rao.py          # needs torch; about 2 minutes
python3 tests/test_pipeline.py                   # offline checks; tests/test_clocks.py needs torch
```

`cloud_checks.py` needs GPT-2's safetensors file (anonymous hub read). `report.py` redraws the figures; with
another matplotlib version the PNGs differ by pixels while the JSON does not. `replies.py`, `finetune.py`, `impacts.py` and
`lab/lab_model.py` need torch. Each audit test has its pre-registration in `weight-provenance/audit/tests/B3.md` to
`B6.md` and its result in `weight-provenance/records/audit/`. Committed JSON reproduces byte for byte on a rerun
(ledger B1, B7).

**Limits of the evidence.** 121 of the 169 models are GPT-2 small; its fine-tunes dominate. The report half of the
split has 24 models and intervals of about 0.5 to 0.9. Settings were tuned on GPT-2 small. Prompts are number lists
only. Hub fine-tunes' training texts are not published, so dose is exact only for our own licence fine-tune.

## For government and policy readers

**Limits first.**

- Today, the black-box clocks tested here cannot show that one model was trained from another. Their family scores are
  at chance.
- What they do show is how much a model has changed from a reference: answers move steadily with training. That is a
  measure of change, not of descent.
- Heavily trained descendants cannot be told from unrelated models: at 20° of weights and above, nearest-neighbour
  matching is at chance.
- Every number comes from 169 open-weight GPT-2-family models. Nothing is established for any other architecture,
  any hosted model, or any model whose weights are not public.
- The sample is mostly one family (GPT-2 small, 121 models). A different sample could behave differently.
- The partial-Mantel test (B3) that tried to hold training amount fixed is weak, so it does not show ancestry absent.

**What can be said.** Lightly modified copies sit close to their parent on every clock, and precisely so. A change of
0.30° in weights (100 steps of fine-tuning) already moves GPT-2's answers 19° to 33°. If a model's weights can be read,
the weight-side method in `weight-provenance/weightprov.py` reads lineage and the kind of change directly. This
repository does not claim that black-box provenance is possible; it reports that these four routes did not work.

## For everyone else

An AI language model is a very large table of numbers (its weights). Training changes the numbers. If you nudge the
numbers a little, the model's answers change a little. In our tests the answers changed by many times as many degrees
as the weights did: a tiny nudge to the weights is a big shift in what the model says.

Geologists cut a rock into a slice thin enough for light to pass through and look at it under polarised light. The
colours show what the rock is made of and what has happened to it. Weight Petrography does the same for a model: it
shows the weights as a thin section. In a lab on small models, you can pick part of a model, change it, and watch the
model retell its story.

We hoped answers would work like a fingerprint of a model's family. They did not. Answers show how much a model has
been changed, not what it came from. Two models can look equally far from a parent for different reasons.

## What this repository can do

| Capability | File |
|---|---|
| Read a model's weight file by byte range and find its lineage and kind of change | `weight-provenance/weightprov.py` |
| Standard training test (versions 1 and 3) | `weight-provenance/impacts.py`, `weight-provenance/records/impacts.csv` |
| Collect the four answer clocks and both weight rulers | `weight-provenance/replies.py`, `weight-provenance/replies_frame.json` |
| Fine-tune GPT-2 small for 1, 10 and 100 steps and read both rulers | `weight-provenance/finetune.py` |
| Score clocks against families, with intervals | `weight-provenance/score_clocks.py`, `weight-provenance/records/analysis/clock_scores.json` |
| Nondimensional groups and response surface | `weight-provenance/groups.py`, `weight-provenance/records/analysis/groups.json` |
| Closure dose and error correlations | `weight-provenance/followup.py`, `weight-provenance/records/analysis/followup.json` |
| Four audit tests (partial Mantel, w50 bootstrap, Kendall's W, Fisher-Rao) | `weight-provenance/audit/analysis/`, `weight-provenance/records/audit/` |
| Weight-tweak lab: select cells by a rule, edit, measure answer and weight angles | `weight-provenance/lab/sweep.py`, `weight-provenance/lab/lab_model.py` |
| Conversation Cloud methods on open-weight records (no API data) | `weight-provenance/cloud/`, `weight-provenance/cloud_checks.py` |
| Weight Petrography page source (`python3 weight-petrography/build.py` writes `site/index.html`) | `weight-petrography/` |
| Worked example: find weights by colour, edit them, tune the dose (page screenshots, script, results) | `weight-petrography/EXAMPLE.md` |
| Offline checks | `weight-provenance/tests/` |

Use cases: audit an open-weight fine-tune's distance from its stated parent; test a proposed provenance signal against
a known dose before trusting it; teach how weight change shows up in answers.

## Not done

Deferred by Brigid on 10 December 2026, not rejected: logit lens, activation patching, CKA/SVCCA, weight spectra,
Aitchison/PERMANOVA, partial fine-tunes (E1), fire-text dose (E2), and other follow-ups. The next list is
`weight-provenance/QUEUE.md`.

## Rules

`CLAUDE.md` binds every session: open-weight models only, no secrets read, no spending, branch `audit-2026-12`.
Excluded on purpose: reconstructing a hosted model's weights from its API, log-probability geometry of hosted models,
timing side channels.

Brigid Bernier and Claude (Anthropic).
