# Provenance from black-box clocks: plan for a Claude Code session

Brigid Bernier and Claude (Anthropic), December 2026. Revised after a logical review of the candidate signals.

## The question

For a hosted model, everything we can observe is produced by its weights, tokenizer and serving. "Independent" can
therefore only mean what it means for two dating systems read from the same crystal: **the signals reset under
different processes**. Here the process that resets a signal is training. We want:

1. **A high-closure clock** that survives fine-tuning and so records ancestry (like U-Pb).
2. **A low-closure clock** that resets with the recipe and so records the last training (like (U-Th)/He).
3. **Different confusions**: the models one clock mixes up must not be the models the other mixes up.

The open-weight models are the **reference standards**: their weights give the true families, so every black-box
clock is scored against them, the way an unknown age is checked against Fish Canyon zircon.

## The clocks to test

| Clock | Expected closure | Why |
|---|---|---|
| A. Number-list answers (bounce angle, position in the simplex, angle to GPT-2) | Low | Measured: 64.7° of change from SFT alone. Answers follow the recipe. |
| B. Rare-token answers | High | Rows of the token table for tokens absent from fine-tune data get no gradient. Plate IV shows the same for positions: rows outside the 64-token windows did not change by a single bit after 100 steps. |
| C. Unprompted text | Medium, untested | Reflects the pretraining-data prior. Cheap to collect. |
| D. Long-position answers | High for absolute-position models | Position-table rows beyond a fine-tune's window are not trained. Only for GPT-2-style models; weak for rotary-position models. |

**Bounce angle and position in the simplex are one clock (A), not two.** Both are read off the same answer
distributions, so their agreement proves nothing. Treat them as two readouts of clock A.

Clocks B, C and D keep the same answer space as A (the next number from 1 to 100, or the full GPT-2 vocabulary for C).
Distances therefore stay comparable: the Bhattacharyya angle, arccos Σ√(p q), between distributions.

## Excluded

- **The geometry of returned log-probability vectors.** This can recover a hosted model's output layer and hidden
  size: model extraction. It is out even though it would sort ancestry best.
- **Timing and latency.** These measure the serving stack and are side channels.
- **Style, refusals and self-reported identity.** These follow the recipe or the system prompt. Self-reported identity
  and model cards are kept as labels to check, never as measurements: the sweep caught wrong declared parents.
- **Calibration and entropy as a separate clock.** They are confounded with the server's temperature. Entropy is still
  recorded within clock A.

## What we already know (records in this repo)

- `records/replies/*.npz`: 27 models. 17 have usable answers; belgpt2, TinyStoriesProject and the implicit-CoT
  multiplication model put under 3% of their probability on the numbers.
- Weights sort families perfectly (score 1.00, stretches and scale). Clock A does not (0.32 exact, 0.38 sampled).
  Answers against stretches give a rank correlation of −0.03 to −0.08 (Mantel p 0.52 to 0.71).
- The five Stanford seeds have unrelated weights but answer most alike.
- `records/analysis/angles_v1.json`: the current bounce angles, angles to GPT-2 and the PCA of √p (two components
  hold 52% of the variance, 17 models × 10 places).
- `records/parts/*.csv`: the sweep read 3,252 of 4,153 models. `deg_blocks_med` is the median angle over blocks
  against the model's root.

## Constraints (do not break these)

- Open-weight models only. Every record is tagged `src: internal`. Nothing is compared with or attributed to Claude
  API models, and no API calls are made.
- Heavy work runs on GitHub Actions in `bernierb-43/ai`, through request files in `weight-provenance/requests/`. Never
  push anything from this project to `bernierb-43/Sandbox`.
- Weight files are read anonymously; no Hugging Face token goes to any job. Pickles go only through the restricted
  unpickler in `weightprov.py`; legacy pickles are skipped.
- No paid compute. If anything would cost money, stop and ask.
- Ask before each push. Commit messages end with the Co-Authored-By line used in this repo.
- Probe texts are built from token ids and public-domain or generated material only; no copyrighted text is fed in or
  collected.

## Tools

- `gh` (GitHub CLI): push request files, then `gh run watch` and `gh run list` to follow the jobs.
- Locally: Python 3 with numpy, scipy, scikit-learn and matplotlib in a virtual environment
  (`python3 -m venv .venv && .venv/bin/pip install numpy scipy scikit-learn matplotlib`). Runners install torch
  themselves for `replies` and `impacts` requests.

## Steps

### 1. One ruler for weight angles

The sweep measures the median angle over blocks. Our fine-tune was measured as the angle of the whole model (0.3017°
after 100 steps). Add one function that returns both for any pair of models, and use only matching measures on any
axis that mixes them. Recompute both:

- for the 27 models against their roots, and against `openai-community/gpt2`;
- for GPT-2 fine-tuned for 1, 10 and 100 steps with the existing `impacts` settings (AdamW, learning rate 3e-5, batches
  of 8 windows of 64 tokens, seed 5).

### 2. Probe sets for the new clocks (extend `replies.py` and `replies_frame.json`)

- **B, rare tokens.** Choose 50 tokens of GPT-2's vocabulary with the shortest token-table rows (undertrained), plus 50
  common tokens matched in character length as a control. Each probe puts 8 tokens from one set in a short preamble
  before the usual two example lists, and then reads the next-number distribution over 1 to 100. Use 200 probes per
  set, fixed and shared across models. The common-token control is what makes this a test: the claim is that rare
  preambles sort families better than common ones.
- **C, unprompted.** The distribution over the full GPT-2 vocabulary after the start token alone, and after each of 20
  one-token starts. Only for models with GPT-2's vocabulary.
- **D, long position.** The usual number-list probe placed after 600 tokens of fixed filler, so it is read at positions
  600 to 650. Compare with the same probe at its usual position. Only for models with a position table of 1,024 rows
  or more.
- **Noise floor.** Add a `--seed` option and run a second seed on 20 models for every clock.
- **Mass check.** Record the probability on the expected answer space for each probe. A clock that drives a model off
  the numbers is measuring that failure, not provenance; keep those models but flag them.

### 3. A wider sample

From the sweep records, make a seeded draw of about 200 models, stratified:

- every read descendant of `openai-community/gpt2` that keeps GPT-2's vocabulary;
- up to 10 descendants of each other root;
- the roots themselves.

Queue `replies` requests (all four clocks) and `specimens` requests of at most 8 models each.

### 4a. Nondimensional groups and tuning (before scoring)

Each clock's angle is already in degrees, but the clocks are only comparable once they are divided by their natural
scales. Define, for clock c, model m and reference r (its root, or GPT-2):

| Group | Definition | Meaning |
|---|---|---|
| Π_noise | θ_c(m, r) / θ_c,twin(m) | signal in units of the clock's own noise floor (twin: same weights, new seed; else a bootstrap over probes) |
| Π_closure | θ_c(m, r) / θ_w(m, r) | degrees of answer per degree of weight change, on one ruler (high closure ⇒ small) |
| Π_dose | Δt · η · ‖g‖ / ‖W‖ ≈ ‖ΔW‖ / ‖W‖ | training dose as a relative weight change (no units) |
| Π_budget | n_probes · I_probe / I_needed | probe information against what separating two families needs (as in the earlier "ideal lists" count) |
| Π_mass | P(answer space) | share of probability left on the answers the clock reads; a validity check, not a signal |
| Π_window | probe position / fine-tune window length | clock D can only work when this is above 1 |
| Π_exposure | f_finetune(token) / f_pretrain(token) | clock B can only work when this is near 0 for its tokens |
| T | sampling temperature | a serving confound; held at 1 here |

Scaling and combining:

- Every clock enters the analysis as Π_noise, in units of its own noise, the way ages are weighted by their analytical
  uncertainty.
- Clocks are combined with inverse-variance weights only if their errors test as independent (the Mantel and Jaccard
  checks in step 4). Otherwise use the full covariance (generalised least squares) and report the reduced chi-square of
  the fit, the analogue of an MSWD.

Capture first, optimise after (the order is deliberate):

- **Capture.** Run every clock over a grid of probe settings in one pass and keep everything: rare tokens per probe
  (2, 4, 8, 16), filler length for clock D (0, 300, 600, 900 tokens), probes per clock (all 200 kept, so smaller budgets
  can be subsampled later), and two seeds for the 20 twin models. Store the raw distributions, not only the angles, so
  any later group can be computed without sampling again. The runners cost nothing; time is the only limit.
- **Optimise after, like an engineer.** With all the data in hand, choose the settings that maximise family separation
  per probe, measured in Π_noise, and trace the full response surface (separation against each setting), not just the
  best point.
- **Hold out to keep it honest.** Optimise on one half of the reference standards and report on the other half, split
  by family with a fixed seed. Optimising and reporting on the same models would report the optimisation, not the
  clock. Both halves are captured in the same pass, so nothing is run twice.
- **Check the groups.** The chosen settings must sit where Π_window > 1, Π_exposure ≈ 0 and Π_mass is high. A setting
  that "works" with these out of range is working for some other reason and must be explained before it is kept.

### 4. Scoring each clock against the standards

For each clock, on the models whose families are known from their weights:

1. **Family sorting.** Family score (the chance a same-family pair is closer than a pair from different families) with
   a bootstrap 95% interval.
2. **Whole models held out.** Leave one model out entirely and predict its family from that clock alone. Report
   balanced accuracy, a permutation p-value and a bootstrap interval. Never hold out only some of a model's probes for
   this: a model's own answers always match it.
3. **Closure.** For the GPT-2 fine-tune at 1, 10 and 100 steps and for the MiniLLM init → SFT → MiniLLM sequence,
   measure how far each clock moves per degree of weight change. High closure means a small move.
4. **Independence of confusions.** The Mantel test of each clock's distance matrix against clock A (10,000
   permutations), and the overlap of their misassigned pairs (Jaccard index).
5. **Combination.** Leave-one-model-out family prediction from clock A alone, from the best high-closure clock alone,
   and from both together. Use a McNemar test for joint against each single clock.

A clock earns its place only if it sorts families **and** disagrees with clock A about which models it confuses.

### 5. Plots

- **The plane.** Each model's weight angle from GPT-2 across (log scale, same ruler) and its clock-A answer angle up.
  The fine-tune and MiniLLM sequences are drawn as paths, with guide lines for fixed degrees of answer per degree of
  weight. One panel per clock, on the same weight axis.
- **The closure chart.** Each clock's move per degree of weight change, like a closure-temperature table.
- **The concordia analogue.** Clock A against the best high-closure clock, for every model. Families should line up
  along the high-closure axis and spread along clock A.

### 6. Outputs

- `records/analysis/`: the JSON behind every number, and `REPORT.md` with the figures. Every number traces to a file.
- `records/analysis/angles.json`: in the format of Weight Petrography's `d/angles.json` (a `models` key with the same
  fields, plus one block per clock), so the app can load it.
- A short list of what did not work and why.
