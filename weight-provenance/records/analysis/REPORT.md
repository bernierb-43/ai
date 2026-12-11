# Provenance from black-box clocks: report

8 December 2026. Open-weight models only; every record is tagged `src: internal`. No API calls were made, nothing here
is compared with or attributed to a Claude model, and no Hugging Face token went to any job.

## Answer

**No clock tested here is a high-closure clock.** On 169 GPT-2-family models, all four clocks (number-list answers,
rare-token preambles, unprompted distributions, long-position probes) move with the amount of training, not with
ancestry:

- Every clock's family score is at chance (0.47 to 0.53; all intervals include 0.5).
- Every clock moves 60 to 250 degrees of answer per degree of weight along a controlled fine-tune. After 100 steps
  (0.30° of weights) GPT-2's answers have moved 19° to 33°.
- Clocks B and D rank model pairs the same way clock A does (Spearman 0.89 to 1.00). They are not independent clocks.
- Rare-token preambles sort families no better than common-token preambles; slightly worse at every length.
- Combining clock A with the best other clock does not beat clock A (McNemar p = 1.0).

The clocks do carry some family information through nearest neighbours (hold-out balanced accuracy 0.57 to 0.82,
permutation p = 0.001 each), and they are precise (signal 25 to 195 times the noise). They are dosimeters of training,
not markers of descent.

## What was run

| | Count | Source |
|---|---|---|
| Models in the sample | 208 | `manifests/sample_v1.json` |
| Read by the runners | 193 | `records/parts/clocks-*.csv` |
| With answers on all four clocks | 166, plus the 3 licence fine-tune checkpoints = 169 | `records/clocks/` (197 files: these 169, the 27 optics-only, and `clock_c_gpt2_full.npz`) |
| Optics only (other vocabulary or layout) | 27 | same |
| Twins (second seed) | 20 | `records/clocks_twin/` |
| Not read | 15 | see "What did not work" |

Families among the 169: GPT-2 small 121, DialoGPT 11, DistilGPT-2 11, GPT-2 medium 8, GPT-2 large 7, and 11 families
of one model. 39 models put under half their probability on the numbers (46 on clock D); they are flagged in
`clock_scores.json` and kept in.

## One ruler for the weights (step 1)

The whole-model ruler pools all 148 tensors in float64; the second ruler is the median over the 48 block matrices.
GPT-2 small trained on the 58,206 licence-text tokens (`finetune.py`, `finetune_angles.json`,
`finetune_angles_runner.json`):

| Steps | Whole model | Notes |
|---|---|---|
| 1 | 0.0121° | runner |
| 10 | 0.0634° | runner |
| 100 | 0.3017° | runner; blocks median 0.2003°. The original run gave 0.3017° (ONNX start file) |
| 100 | 0.3013° | platform check on the Mac (hub safetensors start file) |

The runner is the reference ruler (0.3017°, GitHub runner, Linux x86-64, torch 2.15.0+cpu); the Mac value is a platform
check (macOS arm64, torch 2.11.0). The two start files are bit-identical and the runner reproduces the original 0.3017°
from the hub file, so the 0.0004° gap comes from the machine or the torch version (both differ; the records cannot
separate them), not from the weights or the definition.

## Scores (step 4)

From `clock_scores.json` (10,000 permutations for Mantel; 158 models in families of two or more are scored in the
hold-out, over 5 families).

| Readout | Family score, all (95%) | Report half (24 models) | Hold-out accuracy (95%) | Spearman with A | Twin noise | Median signal / noise |
|---|---|---|---|---|---|---|
| A level | 0.475 (0.41–0.55) | 0.67 (0.48–0.92) | 0.82 (0.59–0.88) | — | 0.18° | 192 |
| A bounce | 0.528 (0.48–0.57) | 0.76 (0.53–0.94) | 0.57 (0.32–0.67) | 0.52 | 1.35 | 25 |
| B, 8 rare | 0.472 (0.41–0.54) | 0.66 (0.47–0.90) | 0.81 (0.59–0.87) | 0.99 | 0.20° | 191 |
| B, 8 common | 0.477 (0.42–0.56) | 0.67 (0.47–0.86) | 0.76 (0.58–0.82) | 1.00 | 0.19° | 175 |
| C | 0.524 (0.47–0.59) | 0.53 (0.41–0.70) | 0.77 (0.52–0.80) | 0.48 | none (no draw) | 49 |
| D, 300 filler | 0.488 (0.43–0.55) | 0.77 (0.58–0.93) | 0.67 (0.47–0.72) | 0.92 | 1.29° | 38 |
| D, 600 filler | 0.478 (0.41–0.54) | 0.74 (0.54–0.89) | 0.66 (0.50–0.77) | 0.94 | 0.72° | 70 |
| D, 900 filler | 0.495 (0.43–0.56) | 0.78 (0.59–0.96) | 0.73 (0.44–0.77) | 0.89 | 1.99° | 25 |

- **Family score at chance.** The GPT-2 small family dominates: its fine-tunes are as far from each other in their
  answers as from unrelated models.
- **The report half looks better but is small.** Splitting by family puts GPT-2 small on the tuning side: 145 models
  to tune on, 24 to report on (two families of more than one model). Its intervals run from about 0.5 to 0.9.
- **Independence.** Mantel p = 0.0001 for every clock against A (10,000 permutations). The misassigned models overlap
  with A's by Jaccard 0.32 (bounce), 0.34 (C), 0.27 / 0.38 / 0.27 (D at 300 / 600 / 900 filler), 0.53 (B rare 8), 0.68
  (B common 8; 0.40 at the chosen 4 tokens). Only B at 8 tokens overlaps A's errors strongly; the bounce, C and D are
  partly separate in their errors, though D ranks pairs like A (Spearman 0.89 to 0.94).
- **Clock B's claim.** Family score, rare against common: 0.468 / 0.480 (2 tokens), 0.467 / 0.480 (4), 0.472 / 0.477
  (8), 0.468 / 0.478 (16).
- **Combination.** A level 0.820, best other (C, chosen on the tuning half) 0.766, both 0.787. McNemar both against A:
  10 against 10, p = 1.0.

## Closure (figures 1 and 2)

![plane](fig_plane.png)

![closure](fig_closure.png)

Along the licence fine-tune, in degrees of answer per degree of weight (`clock_scores.json`, `closure`):

| Steps | Weights | A level | B rare 8 | B common 8 | C | D 600 |
|---|---|---|---|---|---|---|
| 1 | 0.012° | 1.6° | 1.5° | 1.2° | 2.1° | 0.8° |
| 10 | 0.063° | 7.8° | 8.9° | 7.6° | 6.5° | 5.4° |
| 100 | 0.302° | 27.4° | 31.3° | 27.0° | 32.4° | 26.5° |

Across the 109 GPT-2 small descendants with a weight angle above zero (quartiles 0.22°, 2.5°, 10.6°), each clock's
angle from GPT-2 rises with the weight angle: Spearman 0.64 to 0.73 for A, B and D, 0.56 for C. The median is 16 to 25
degrees of answer per degree of weight for every clock.

The MiniLLM sequence (init → SFT, init → MiniLLM) moves 53° to 65° and 14° to 28° on A, B and D; its weight angles
were not available on one ruler, so it has no per-degree value.

![concordia](fig_concordia.png)

Clock A against clock C: the two agree near the origin (little training) and scatter widely beyond 20°. There is no
single curve that models of one family stay on.

## Step 0 on the full sample (A3)

From `followup.json` (169 models, 14,196 pairs, 200 bootstrap lists) and `records/audit/B4.json`. Step 0 was rerun on
the new sample; the first run (`first_order.json`) had 17 models.

**Closure dose w50**: the weight angle from the root at which half the above-chance nearest-neighbour family signal is
gone (155 models in a family of two or more with a finite root angle). Point values are `followup.json`; intervals are
B4's (2,000 resamples of models, 95%).

| Readout | w50 | 95% interval | Upper / lower |
|---|---|---|---|
| A bounce | 0.38° | 0.14 to 1.17 | 8.4 |
| D 600 | 1.74° | 0.71 to 4.79 | 6.7 |
| B rare 8 | 3.61° | 1.23 to 8.79 | 7.1 |
| B common 8 | 3.67° | 1.48 to 8.96 | 6.1 |
| A simplex | 3.72° | 1.29 to 13.0 | 10.1 |
| A level | 6.18° | 2.21 to 22.2 | 10.0 |
| C | 10.3° | 2.73 to 78.2 | 28.7 |

Every interval spans a factor of 6 to 29, so w50 is an order-of-magnitude statement. **Do not rank readouts whose
intervals overlap**: A level, A simplex, B rare, B common, D 600 and C cannot be told apart by w50 (D 600's interval
overlaps A level's and C's; B4's note that D 600 sits clearly below them does not hold). Only A bounce's interval is
disjoint from A level, A simplex, B and C; A bounce against C differs (log ratio 3.36, 95% 1.86 to 5.19, p = 0.0105 after the
x 21 selection correction). The intervals keep each model's nearest-neighbour hit fixed, so they are somewhat narrow.
All w50 values are below 100°.

**Error correlation** (shared probe lists, pooled over pairs): A level with B common 0.92, B rare 0.87, A simplex
0.74, D 600 0.61, A bounce 0.13. A bounce with the others 0.09 to 0.11 (A simplex -0.01). C is bootstrapped over its own
contexts, so it has none. A, B and D make correlated errors; the bounce is the only readout whose errors are nearly
independent of A.

**Mantel** (distance matrices against A level; Spearman, p = 0.001 for every pair, the floor of this run's
permutations; `clock_scores.json` uses 10,000 permutations and gives p = 0.0001): A simplex 0.97, B rare 0.99,
B common 1.00, D 600 0.94, A bounce 0.52, C 0.49; A bounce against C 0.27.

**Nearest-neighbour family hit rate by weight angle** (`followup.json`, `dose`; 155 models). A model "hits" when its
nearest neighbour in answer distance is in its own family. Chance is the mean probability that a random neighbour is
in the family, per bin.

| Weight angle from root | Models | Chance | A level | A bounce | B rare 8 | D 600 | C |
|---|---|---|---|---|---|---|---|
| 0 to 0.1° | 36 | 0.59 | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 |
| 0.1 to 1° | 40 | 0.52 | 0.95 | 0.75 | 0.98 | 0.90 | 0.93 |
| 1 to 5° | 31 | 0.55 | 0.87 | 0.61 | 0.81 | 0.74 | 0.90 |
| 5 to 20° | 32 | 0.63 | 0.72 | 0.62 | 0.59 | 0.59 | 0.78 |
| 20 to 90° | 16 | 0.59 | 0.69 | 0.56 | 0.44 | 0.69 | 0.69 |
| All | 155 | 0.57 | 0.87 | 0.73 | 0.81 | 0.81 | 0.88 |

Overall A level hits 0.87 against chance 0.57 (`hit_all`, `chance_all`); the other readouts hit 0.73 to 0.88. The rate
falls with dose to chance. **The last bin (20° and more) is at chance**: with 16 models every readout is within about 0.15
of 0.59 (0.44 to 0.69), on both sides of it. The 5 to 20° bin is already near chance for A bounce, B rare 8 and D 600. The overall
figure is carried by lightly trained models, which are near-copies of their root (the first bin is 1.00 by
construction); it is not evidence that the clocks track descent at high dose. The other readouts (A simplex, B common 8)
are in `followup.json`.

**MSWD-style consistency: not interpretable, not used.** The first run (`first_order.json`, 17 models, 136 pairs,
three answer readouts) gave a median of 1,068 (quartiles 402 to 1,753; 0.99 of pairs above 2). That statistic asks
whether several readouts agree as measurements of one quantity. They do not measure one quantity: A bounce shares almost
no signal or error with A level (above), and each readout is divided by its own spread across pairs, so the values have
no common physical scale. Putting every clock in degrees of Bhattacharyya angle would not fix this, because the
quantities would still differ (level, bounce, other probe sets); a value far above 1 would be expected even for
noise-free readouts. No conclusion in this report rests on it; error correlation and Mantel (above) are the
independence evidence.

## Nondimensional groups and tuning (step 4a)

From `groups.json`.

| Group | Value | Reading |
|---|---|---|
| Π_noise | 25 to 195 (median, by readout) | precision is not the limit |
| Π_closure | median 16 to 25; lower quartile 3 to 6, upper quartile 58 to 99 | far from small for every clock |
| Π_dose | quartiles 0.004, 0.044, 0.18; licence fine-tune 0.0002, 0.0011, 0.0053 | relative weight change |
| Π_budget | 40 or more (A, B, D); 4 (C) | 5 probes already give 95% of the full-budget hold-out accuracy |
| Π_mass | median 0.81 to 0.83; 39 models under 0.5 (46 on D) | valid for most, flagged for the rest |
| Π_window | 0.8, 5.5, 10.2, 14.8 for filler 0, 300, 600, 900 | above 1 for filler of 300 or more; 0.8 with none |
| Π_exposure | 0 for the rare tokens (none of the 50 occurs in the training text); the common tokens are 15.6% of it | known for the licence fine-tune only |

**Response surface.** Settings were chosen on the tuning half by family score: 8 rare tokens, 4 common tokens, 900
filler tokens. The surface is flat: the spread over settings on the tuning half is 0.009 (rare), 0.003 (common) and
0.021 (filler). On the report half the chosen settings give family scores 0.66, 0.68 and 0.78.

**The groups are in range and the clocks still fail.** For the licence fine-tune Π_window is 5 to 15 and Π_exposure
is exactly 0 for the rare tokens, the conditions under which clocks D and B were supposed to work. Both still moved
as much as clock A. The cause is not a setting out of range.

## Conversation Cloud methods (step 4b)

From `cloud_checks.json` and `cloud_part3/`.

- **Gap-rule signature (A3).** 137 of 169 models collapse to the fair die (6.644 bits). Family score 0.51
  (0.46–0.56). It is scored for completeness; its scores are scores of noise.
- **Setting or source.** Twins called "same" 20 of 20. Other models called "source" 22 of 30; 8 were called a
  setting. GPT-2 at four other temperatures called "setting" 1 of 4; 3 were called "same".
- **Unmixing pooled bags** (20 bags). By batches: mean adjusted Rand index 0.84, right number of sources in 10. By the
  tree: 0.11, right in 2, mean share error 0.41.
- **Part 3, run as written** on `microsoft/DialoGPT-small` (119 prompt cells; 2,376 scored and 1,190 raw draws, `cloud_part3/summary.json`): predicted pass share 0.330 against 0.331
  observed; per-cell correlation 0.375 at 10 draws a cell; the hard count was at least the typical count in 119 of
  119 cells.

## Audit tests (December 2026)

Four tests, pre-registered in `audit/tests/B3.md` to `B6.md`, results in `records/audit/B3.json` to `B6.json`. None
changes a headline conclusion.

- **B3, partial Mantel (family against answer distance, holding weight angle).** 155 models. Partial Spearman r is
  +0.29 to +0.31 for A level, A bounce, B rare 8, B common 8 and D 600 (intervals about 0.17 to 0.45, p = 0.0002) and
  +0.12 for C (0.02 to 0.23, p = 0.076). The sign is positive: at matched weight distance same-family pairs are
  farther apart in answers, the opposite of ancestry. Caveat: pairwise weight angles between non-root models do not
  exist, so the control is a proxy that is almost the family label (correlation -0.76). The test cannot find ancestry at
  matched dose; it does not show it absent. Without GPT-2 small (34 models) the intervals include 0.
- **B4, bootstrap on w50.** Intervals span a factor of 6 to 29; they are in the Step 0 section. w50 is an
  order-of-magnitude statement and overlapping readouts are not ranked.
- **B5, Kendall's W across six clocks** (120 GPT-2 small descendants). W = 0.885 (0.839 to 0.921), p = 0.0005; 0.733
  (0.658 to 0.788) after removing weight dose (109 models). Without C it rises to 0.949, so C is the least concordant.
  A, B and D are near-copies, so there are about three effective raters, not six.
- **B6, Fisher-Rao prediction of the lab's degrees per degree** (stories260K, 336 records). In the registered
  small-edit regime (predicted 0.01 to 1°) measured / predicted = 1.046 (1.017 to 1.084). Per tensor family the ratio
  is within 0.6% of 1 for wq, wk, wv, wo, w1, w2, w3 and 1.41 for the tied embedding, which leaves the band from about
  0.1° predicted. The transformer matrices stay inside [0.9, 1.1] to roughly 1° and break at several degrees
  (super-linear above). stories15M (reduced grid, 48 records) agrees in pattern only.
  **This lab number is teacher-forced, on lab models; it is not comparable to the hub clocks' degrees of answer per
  degree of weight** (free-running answer distributions on hub models), and nothing in B6 touches those clocks.

Benjamini-Hochberg over the four tests (q = 0.05; `audit/tests/B6.md`):

| Test | p | Rank | BH-adjusted p | Passes |
|---|---|---|---|---|
| B5 | 0.0005 | 1 | 0.0010 | yes |
| B6 | 0.0005 | 2 | 0.0010 | yes |
| B3 | 0.0012 | 3 | 0.0016 | yes |
| B4 | 0.0105 | 4 | 0.0105 | yes |

B3's p is the smallest of six readout p-values times 6; B4's is the A bounce against C pair times 21; B6's is at the
bootstrap floor (a test of an identity that is exact to first order, so the interval carries the result). B6's records
are not independent, so its intervals are narrow.

## Partial fine-tunes (E1) and pairwise weight angles (B11)

**E1** (`records/e1/e1_summary.json`; figures `records/audit/figs/E1_*.png`). GPT-2 small on the licence text, five
ways, clocks read at 1, 10, 100 and 300 steps; one run per cell, so there are no intervals. Losses were recorded, not
matched; the LoRA runs (learning rate 1e-3) end with a higher batch loss at 300 steps than at 100. The full method
reproduces the original licence closure row (step 100: A 27.53° against 27.44°).

| Method | Weights at 100 steps | A level | C | D 600 | C / A | D / A |
|---|---|---|---|---|---|---|
| full | 0.301° | 27.5° | 32.4° | 26.6° | 1.18 | 0.97 |
| LoRA, attention q, v | 0.397° | 16.1° | 25.6° | 5.4° | 1.59 | 0.33 |
| LoRA, MLP | 0.535° | 12.7° | 40.0° | 9.5° | 3.15 | 0.75 |
| last 2 blocks | 0.134° | 3.0° | 14.4° | 2.4° | 4.85 | 0.81 |
| all but the token and position tables | 0.155° | 13.5° | 31.0° | 7.7° | 2.30 | 0.57 |

- Every clock moved under every method, so none became high-closure, as the plan predicted.
- The methods differ in which clock moves most per degree of weight: the full fine-tune moves A, C and D about
  equally; training only the last two blocks moves C about five times as much as A. The ratio of clocks may make the
  training method readable. That is a hypothesis from one run per cell, without a noise floor (no twin seed was
  read) and with unmatched losses, not a result.

**B11** (`audit/tests/B11.md`, `records/audit/B11.json`). Pairwise weight angles from the three stored specimen
matrices track the whole-model angle to GPT-2 (Spearman 0.969, 95% 0.940 to 0.987, 138 models). With them as the
control in place of the B3 proxy, partial r runs from +0.02 (C) to +0.23 (A bounce) over 128 twelve-layer models: no
readout shows an ancestry signal. At matched pairwise weight angle, same-family pairs are not closer in their answers
(every interval includes 0). The "different family" arm is DialoGPT, which was itself trained from GPT-2's weights, so
this compares siblings with cousins, not related with unrelated models. BH over five tests (B3, B4, B5, B6, B11):
all pass, adjusted p 0.0013 to 0.0105.

## What did not work

1. **No high-closure clock.** None of A, B, C, D separates families beyond chance by family score.
2. **Rare tokens by shortest table rows.** In GPT-2 the shortest rows are the commonest words. Rare tokens were
   instead chosen by direction: rows pointing the way the 13 never-used byte tokens do (`make_probes.py`).
3. **Clock C's 99% subset saves nothing.** It keeps 49,242 of 50,257 tokens. Full and stored angles agree to 0.003° at the
   median, but 9 of 190 models differ by more than 0.1° (at most 1.08°); float16 rounding is 0.013° at the median,
   0.018° at most (`records/parts/clocks-*.csv`).
4. **Gap-rule signature.** These models are drawn towards their last answer, which the rule cannot express, so the
   fit switches every push off.
5. **Part 3 on plain GPT-2.** It has no chat template and the failure is silent (zero replies saved). It needs
   transformers 4.x.
6. **GPT-2 XL family.** Jobs died within five minutes with no log, almost certainly out of memory. 10 descendants
   left out.
7. **Five large and medium models not read.** `ainize/gpt2-simpsons-script-large` killed its job twice;
   `ma921/gpt2-large_dpo_imdb_noise20_epoch5` queued behind it; three medium models were left when time ran out
   (`GabbyDaBUNBUN/DialoGPT-medium-PinkiePie`, `Vaneanea/DialoGPT-medium-stewie-p-test-1`,
   `sohammandal01/gpt2-aligned-dpo-full-assignment`).
8. **Π_exposure and Π_window for hub fine-tunes.** Their training text and window lengths are not published, so both
   groups are measured on the licence fine-tune only.
9. **An even tune/report split.** Splitting by family leaves 24 models on the report side.
10. **Mac against runner.** The same code and start weights give 0.3013° on the Mac and 0.3017° on the runner (machine and torch version both differ). The runner is the reference.

## Files

| File | Holds |
|---|---|
| `followup.json` | step 0 rerun on the full 169-model sample: closure doses, error correlations, Mantel (`followup.py`) |
| `first_order.json`, `standards.json` | step 0, first run on 17 models (136 pairs); kept for reference |
| `../audit/B3.json` to `B6.json` | December 2026 audit tests |
| `clock_scores.json` | scores, noise, split, closure, dose, combination |
| `groups.json` | nondimensional groups, response surface, probe budget |
| `cloud_checks.json`, `cloud_part3/` | cloud methods |
| `angles.json` | every model's angles, in the `angles_v1.json` layout plus a block per clock |
| `finetune_angles.json`, `finetune_angles_runner.json` | the weight ruler on the licence fine-tune |
| `fig_plane.png`, `fig_closure.png`, `fig_concordia.png` | the three figures |

Rebuild: `python score_clocks.py && python groups.py && python cloud_checks.py --gpt2 <gpt2 safetensors> && python report.py`.

## Changelog

| Date | Change | Why | Ledger |
|---|---|---|---|
| 10 Dec 2026 | Files table: `followup.json` added, `first_order.json` described as the 17-model first run. New section "Step 0 on the full sample" with closure doses, B4 intervals, error correlations, Mantel | The report said step 0 was not rerun; `followup.py` reran it | A3 |
| 10 Dec 2026 | Nearest-neighbour family hit rate by weight-angle bin, with per-bin chance; last bin at chance | Missing from the report. The ledger quoted chance as 0.56; `followup.json` has `chance_all` 0.569, so 0.57 | A4 |
| 10 Dec 2026 | MSWD-style value (median 1,068) declared not interpretable and left out of every conclusion; not re-expressed on a common scale | Readouts share no physical scale and measure different quantities, so the value is large by construction | A5 |
| 10 Dec 2026 | Runner named as the reference ruler (0.3017°), Mac 0.3013° as a platform check; gap attributed to machine or torch version (2.11.0 against 2.15.0+cpu, both in `finetune_angles*.json`) | The report blamed the Mac's platform only | A9 |
| 10 Dec 2026 | Spearman range for B and D 0.90 to 1.00 to 0.89 to 1.00 | D 900 is 0.89 (`clock_scores.json`) | B2-2 |
| 10 Dec 2026 | Jaccard line quotes D at all three filler settings and B common at 8 and at the chosen 4 tokens; "only C and the bounce are partly separate" replaced | The chosen D is 900 (0.27), not 600; B common chosen is 4 tokens (0.40) (`groups.json` `chosen`); D at 300 and 900 is as separate as the bounce | B2-3 |
| 10 Dec 2026 | MiniLLM ranges 54° to 65° and 14° to 23° to 53° to 65° and 14° to 28° | D 900 init to SFT is 53.4; B rare k4 init to MiniLLM is 27.9 (`clock_scores.json`, `closure`) | B2-4 |
| 10 Dec 2026 | Π_closure quartiles "about 4 to 70" to 3 to 6 and 58 to 99 | `groups.json` `pi_closure` quartiles per readout | B2-5 |
| 10 Dec 2026 | D 900 report-half score 0.79 to 0.78 | 0.7845 in `clock_scores.json`; the prose already said 0.78 | B2-6 |
| 10 Dec 2026 | Π_window "above 1 for every filler setting used" qualified (none: 0.8) | The row's own value for filler 0 is 0.78 | B2-7 |
| 10 Dec 2026 | Clause "more than some unrelated seeds sit from it" removed | No file the report cites holds an unrelated-seed distance | B2-8 |
| 10 Dec 2026 | "3,570 draws" replaced by 2,376 scored and 1,190 raw draws in 119 cells | Sums of `n` and `n_raw` in `cloud_part3/summary.json` (3,566 in all; 3,570 is 119 x 30, not in any file) | B2-9 |
| 10 Dec 2026 | Counts in "What was run" confirmed (208, 193, 166, 27, 15, 20 twins); the 197 files in `records/clocks` explained | Checked against `manifests/sample_v1.json` and `records/parts/clocks-*.csv`; 197 = 169 + 27 + `clock_c_gpt2_full.npz` | B2 |
| 10 Dec 2026 | Section "Audit tests (December 2026)": B3 to B6 with uncertainty, BH table, B6 teacher-forced caveat | Summarise the audit tests; no headline changed | B3-B6 |
| 10 Dec 2026 | Clock C: "agree to 0.018°" replaced by the full-vs-stored spread (median 0.003°, 9 of 190 above 0.1°, max 1.08°) | 0.018° was the largest float16 error (`c_f16_max`), not the full-vs-stored gap | B9 |
| 10 Dec 2026 | Section "Partial fine-tunes (E1) and pairwise weight angles (B11)" | E1 run on the Mac (five methods, 20 checkpoints); B11 replaces the B3 proxy with specimen angles; no headline changed | A10, B11 |
