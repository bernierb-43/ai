# Provenance from two chronometers: plan for a Claude Code session

Brigid Bernier and Claude (Anthropic), December 2026.

## The question

Weights alone do not pick out one model's answers, and answers alone do not pick out its weights. In detrital zircon
provenance, one age often fits several sources, so a second chronometer is added (U-Pb with (U-Th)/He). Here the two
chronometers are:

1. **Weights**: the optics of each weight matrix (w99, rms, the top 32 stretches) and the angle between a model's
   weights and its root's.
2. **Answers**: the answer distributions on the shared number-list probe. From these come the *bounce angle* (how far
   the answer turns from one place in the list to the next) and the *position in the simplex* (√p coordinates, where
   straight-line distance is the chord of the Bhattacharyya angle).

The question is whether the two together tell models and families apart better than either does alone, judged on
held-out data with a stated noise floor.

## What we already know (records in this repo)

- `records/replies/*.npz`: 27 models, read on 2026-12-08. 17 have usable answers; belgpt2, TinyStoriesProject and the
  implicit-CoT multiplication model put under 3% of their probability on the numbers.
- Weights sort families perfectly: score 1.00 with stretches and with scale. Answers do not: 0.32 exact, 0.38 sampled.
  Answers against stretches give a rank correlation of −0.03 to −0.08 (Mantel p 0.52 to 0.71).
- The five Stanford seeds have unrelated weights but answer most alike. Answers track the recipe; weights track the
  ancestry.
- Answer change per degree of weight change varies 136-fold across training tests, so answers cannot be turned back
  into weights.
- `records/parts/*.csv`: the sweep read 3,252 of 4,153 models. `deg_blocks_med` is the median angle over blocks against
  the model's root.

## Constraints (do not break these)

- Open-weight models only. Every record is tagged `src: internal`. Nothing here is compared with or attributed to
  Claude API models, and no API calls are made.
- Heavy work runs on GitHub Actions in `bernierb-43/ai`, through request files in `weight-provenance/requests/`. This
  costs nothing. Never push anything from this project to `bernierb-43/Sandbox`.
- Weight files are read anonymously. No Hugging Face token goes to any job. Pickles go only through the restricted
  unpickler in `weightprov.py`, and legacy pickles are skipped.
- No paid compute. If anything would cost money, stop and ask.
- Ask before each push. Commit messages end with the Co-Authored-By line used in this repo.

## Tools

- `gh` (GitHub CLI): push request files, then `gh run watch` and `gh run list` to follow the jobs.
- Locally: Python 3 with numpy, scipy, scikit-learn and matplotlib, in a virtual environment
  (`python3 -m venv .venv && .venv/bin/pip install numpy scipy scikit-learn matplotlib`). Runners install torch
  themselves for `replies` and `impacts` requests.

## Steps

### 1. One ruler for weight angles

The sweep measures the median angle over blocks. Our fine-tune was measured as the angle of the whole model (0.3017°
after 100 steps). Add one function that returns both, for any pair of models, and use only matching measures on any
axis that mixes them. Recompute both:

- for the 27 models against their roots, and against `openai-community/gpt2`;
- for GPT-2 fine-tuned for 1, 10 and 100 steps with the existing `impacts` training settings (AdamW, learning rate
  3e-5, batches of 8 windows of 64 tokens, seed 5).

### 2. A wider sample

From the sweep records, choose about 200 models with a seeded draw, stratified as follows:

- every read descendant of `openai-community/gpt2` that keeps GPT-2's vocabulary (their answers can be compared);
- up to 10 descendants of each other root;
- the roots themselves.

Queue `replies` and `specimens` requests of at most 8 models each. Add a `--seed` option to `replies.py`, and run a
second seed on 20 of the models. Those twins set the noise floor: the same weights with new draws.

### 3. Features for each model

- Weights: w99, rms and the top 8 stretches of each matrix; the angle to the root and to GPT-2, by both rulers.
- Answers:
  - the bounce angles between places 1 and 10 (9 values);
  - the angle to GPT-2's answers at each place (10 values);
  - the simplex position: PCA of √p, fitted on all models and places, keeping enough components for 90% of the
    variance;
  - the mass on the numbers, and the entropy.

### 4. Analyses

1. **Cross-correlation.** Distance matrices for each chronometer and each feature group. Spearman correlation plus a
   Mantel test with 10,000 permutations. Also a heatmap of feature against feature.
2. **Distinguishability.** Every measure must be on held-out data.
   - Identity from answers: split the 200 probe lists into 5 folds and classify the model on the held-out lists.
     Compare with the twins, which give chance-level confusion between identical weights.
   - Family from answers, the hosted-model case: leave one model out entirely and predict its family. This is the test
     that matters. Weights are only available for open models.
   - Joint against single: does adding answers improve family calls, and does adding weights improve recipe calls?
     Report balanced accuracy, a permutation p-value and a bootstrap 95% interval. Use a McNemar test for joint against
     single.
3. **The plane.** One plot with each model's weight angle from GPT-2 across (log scale, same ruler) and its answer angle
   from GPT-2 up. The fine-tune and the MiniLLM init → SFT → MiniLLM sequence are drawn as paths, with guide lines for
   fixed degrees of answer per degree of weight.

### 5. Outputs

- `records/analysis/`: the JSON behind every number, and `REPORT.md` with figures. Every number in the report traces to
  a file.
- `records/analysis/angles.json`: in the format of Weight Petrography's `d/angles.json` (a `models` key with the same
  fields, plus the new ones), so the app can load the wider sample.
- A short list of what did not work and why.
