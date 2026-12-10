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
| A. Number-list answers: level (answer angle, simplex position) and bounce | Low | Measured: 64.7° of change from SFT alone. Answers follow the recipe. |
| B. Rare-token answers | High | Rows of the token table for tokens absent from fine-tune data get no gradient. Plate IV shows the same for positions: rows outside the 64-token windows did not change by a single bit after 100 steps. |
| C. Unprompted text | Medium, untested | Reflects the pretraining-data prior. Cheap to collect. |
| D. Long-position answers | High for absolute-position models | Position-table rows beyond a fine-tune's window are not trained. Only for GPT-2-style models; weak for rotary-position models. |

**Clock A has two readouts, not three.** Step 0 on the 17 models (`records/analysis/first_order.json`) showed:
- answer angle and position in the simplex are one readout: errors correlate at 0.71 and their pair distances rank
  alike (Spearman 0.96, Mantel p 0.0005);
- the bounce profile is partly separate: errors correlate at only 0.24 and 0.17 with the other two, and its distances
  rank only weakly with them (0.29, p 0.10; 0.19, p 0.29). It measures how answers change along a list, not where they
  sit;
- none of the three sorts families: 0.32 (95% 0.14 to 0.50), 0.30 (0.13 to 0.49) and 0.45 (0.25 to 0.69), against
  1.00 for the weights. Bounce is the least bad, and its interval still includes chance (0.5).
Keep two readouts of clock A: its level (answer angle) and its bounce.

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
- `cloud/`: the Conversation Cloud's methods (no API data); see step 4b.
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

### 0. First-order checks: the standard first step of every run

Before any tuning, optimisation or new clock, run `first_order.py` on whatever data exist and read its output
(`records/analysis/first_order.json`). It reports, for every readout:

1. the noise floor: a bootstrap over the shared probe lists, paired across models. The probabilities are exact, so this
   is the noise from which probes were chosen, not sampling noise; the twins (second seed) add sampling noise;
2. the signal in its own noise, Π_noise = distance / standard error;
3. the **error correlation** between readouts: correlated errors mean they are not independent measurements;
4. the signal correlation between readouts and with the weights: Spearman plus a Mantel permutation test;
5. an **MSWD-style consistency test**: the generalised least-squares mean of the readouts with the bootstrap
   covariance, and chi-square / (k − 1). Read it with care: the readouts are put on a common scale by their own spread,
   which is a choice, not a physical unit, and when the noise is very small (Π_noise 38 to 165 on the first run) any
   two different measures give MSWD far above 1 (median 1,068 on the first run). Error correlation and the Mantel test
   are the informative checks; MSWD becomes informative once the clocks are put on one physical scale (step 4a);
6. the family score with a bootstrap interval.

Any later combination of clocks uses inverse-variance weights only if step 3 shows uncorrelated errors; otherwise
the full covariance. Rerun step 0 whenever new clocks or models arrive.

### 1. One ruler for weight angles

The sweep measures the median angle over blocks. Our fine-tune was measured as the angle of the whole model (0.3017°
after 100 steps). Add one function that returns both for any pair of models, and use only matching measures on any
axis that mixes them. Recompute both:

- for the 27 models against their roots, and against `openai-community/gpt2`;
- for GPT-2 fine-tuned for 1, 10 and 100 steps, exactly as in the run that gave 0.3017°: AdamW, learning rate 3e-5,
  no weight decay, batches of 8 windows of 64 tokens, seed 5, trained on **14 licence texts** (58,206 tokens) from
  `/usr/share/common-licenses` on Debian/Ubuntu: Apache-2.0, Artistic, BSD, CC0-1.0, GFDL-1.2, GFDL-1.3, GPL-1,
  GPL-2, GPL-3, LGPL-2, LGPL-2.1, LGPL-3, MPL-1.1, MPL-2.0. The token ids are in `finetune_text_tokens.json`. This is
  not the generated text in `loads_text_v3.json`, which belongs to the `impacts` training tests. Check first that the
  rerun reproduces 0.3017° at step 100 (whole model); if it does not, stop and report the difference.

### 2. Probe sets for the new clocks (extend `replies.py` and `replies_frame.json`)

- **B, rare tokens.** Choose 50 tokens of GPT-2's vocabulary with the shortest token-table rows (undertrained), plus 50
  common tokens matched in character length as a control. Each probe puts 8 tokens from one set in a short preamble
  before the usual two example lists, and then reads the next-number distribution over 1 to 100. Use 200 probes per
  set, fixed and shared across models. The common-token control is what makes this a test: the claim is that rare
  preambles sort families better than common ones.
- **C, unprompted.** The distribution over the full GPT-2 vocabulary after the start token alone, and after each of 20
  one-token starts. Only for models with GPT-2's vocabulary. Storage (about 2.1 MB per model in float16 if kept whole):
  - on the runner, compute the **exact full-vocabulary angle to GPT-2** for every context, in float64, before anything
    is reduced (GPT-2's own full distributions are stored once in the repo, about 2.1 MB);
  - keep, per model, float16 √p for a fixed token subset (the union of GPT-2's top tokens covering 99% of its mass at
    each context) **plus one "rest" bin**, so each stored vector is still a distribution;
  - a reduced distribution can only shrink an angle (merging outcomes never increases the Bhattacharyya angle), so
    angles between stored vectors are lower bounds. On the canary, report the full-vocabulary angle against the
    stored-vector angle and the float16 rounding error, and only then queue the sample.
  This does not touch Weight Petrography's colours: those come from the weight rasters and from the angles in
  `angles.json`, whose fields stay the same.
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

### 4b. Integration with the Conversation Cloud (methods shared, data kept apart)

The cloud work and this work use the same number-list frame (frame E). Its methods are in `cloud/`:

- **Readout A3, the gap-rule settings.** Fit `gap_rule.py` to each model's sampled lists: six settings and beta form a
  compact signature of clock A. Run it through step 0 with the other readouts; like the bounce, it depends on the last
  answer, so test whether it is a separate readout or a copy of the bounce.
- **The serving-temperature confound.** Before calling two batches different sources, run `setting_or_source`: it
  separates "the same model at another temperature-like setting" from "another source", samples only.
- **Unmixing pooled samples.** The stated goal is a classifier that splits each model out of pooled ranges after
  large-n sampling, as detrital ages are unmixed into sources. Build pooled test bags from the open-weight standards
  (known mixtures of 2 to 5 models, known proportions) and score `group_batches` and the tree split (`find_clouds`)
  on recovering the members and their shares. Note the distinction made in `cloud_split.py`: splitting one bag by its
  tree separates lineages (shared openings), while comparing whole batches separates sources.
- **The open-weight test of the cloud's maths.** Part 3 of the cloud kit (cone count, Zⁿ and the hard-bound claims,
  checked with exact probabilities) was written but never run. It is in `cloud/part3/` and `cloud/cloud_open.py`,
  unchanged apart from the API backend being switched off. Run it as written on GPT-2 family models; do not rewrite it,
  so that the result is a test of the cloud's own maths.
- **The cloud's concept and maths carry over; its data do not.** What is shared: the bounds set by the prompt, the
  cone count and Zⁿ, the hard bound, the gap-rule potential V(u) and its force F = −dV/du, the deviation from an
  unperturbed equilibrium in nondimensional terms, and the tree split into clouds. All of it is computed here on
  open-weight samples only.
- **Credit:** inverting a model to its checkpoint (100 lists picked the right checkpoint 98 to 100% of the time) came
  from the cloud's `cloud_open.py` (`locate`), carried into this work.
- **Never**: no Claude API replies enter this repo, and no provenance or lineage label is assigned to a Claude model.
  The cloud's goal for Claude models is prediction, not lineage.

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

## Next experiments (added 10 December 2026, after the first full run)

The first run found no high-closure clock: every black-box readout passes through the trained layers. The clocks do
carry family information at low dose, fading as the weights move. `followup.py` reruns step 0 on the full sample and
fits each clock's **closure dose** w50 from P(hit | w) = c + (1 − c) / (1 + (w / w50)^k).

### E1. Partial fine-tunes (the last place a high-closure clock could live)

GPT-2 small, trained on the licence text with matched loss reduction, five ways: full; LoRA rank 8 on attention
(q, v); LoRA rank 8 on the MLP; last 2 blocks only; everything but the token and position tables. Measure clocks
A to D and the weight angle at 1, 10, 100 and 300 steps. Prediction, stated before the run: every black-box readout
still passes through trained layers in all five, so none becomes high-closure; what may differ is degrees of answer
per degree of weight, which would make the training method itself readable. Add any hub LoRA adapters for GPT-2
small that load without custom code as a check.

### E2. Domain dose (forest-fire text, prompt held constant)

- Model: GPT-2 small. Prompts held constant: "Report on the fire near <place>:" for a place that is in the training
  text, a place that is not, and a generic "Report on the fire:".
- Text: public-domain US federal fire records only (for example InciWeb incident updates, NIFC situation reports,
  NWCG publications). Log the source of every document. Nothing copyrighted, nothing personal beyond public
  officials' titles.
- Two factors, crossed, because they are different things:
  - specificity: general fire science; regional situation reports; one incident's narrative; that incident's
    day-by-day updates (acres, containment, crews);
  - quantity: 10^3, 10^4, 10^5 and 10^6 tokens.
- Dose control: run each cell twice, once for one pass over its text and once at a fixed step budget (the same
  number of steps for every cell), so "more data" and "more training" are not the same variable.
- Readouts: (a) full-vocabulary next-token distributions along a fixed reference report, teacher-forced, as
  Bhattacharyya angles from the base model; (b) 50 sampled reports per prompt, scored for facts from the training
  text (places, acres, dates); (c) clock A as the off-target control. The **on/off ratio** (angle on the fire prompt
  over angle on number lists) measures how specific the change is.
- Weight angle at every checkpoint on the same ruler, so every result also has degrees of answer per degree of weight.

### E3. Weight-tweak lab (interactive, in Weight Petrography)

A small open-weight model run in the browser, whose weights the viewer selects by colour and changes by hand, with
the answers updated live. See the reply of 10 December for the design; it needs a model small enough to ship with
the page (TinyStories-1M or -8M class) and its licence checked first.
