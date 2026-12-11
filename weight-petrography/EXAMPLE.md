# Worked example: find weights by colour, edit them, tune the dose

Brigid Bernier and Claude (Anthropic), December 2026. Model: `stories260K` (karpathy/tinyllamas, MIT), run inside the
Weight Petrography page and, for the numbers, by `weight-provenance/lab/sweep.py`. Everything here is `src: internal`.

The question: if we pick out one band of colours on the stage and change only those weights, how far do the model's
answers move per degree of weight change, and does that depend on where in the model the band sits?

## 1. Set the light so the cells you want have a colour of their own

Open the model menu, choose **Weight lab → stories260K**, and open `layers.0.feed_forward.w2.weight` (64 × 172).
Set **Crossed polarisers** and **thickness ×1**. At thickness 1 the retardation of a cell is

Γ = 1,100 nm × |w| / w₉₉

so every weight below the 99th-percentile size w₉₉ falls in orders I and II (0 to 1,100 nm: grey, white, yellow,
red, then blue and green), and the largest 1% land in order III and above. Those are the cells to pick.

![w2 under crossed polarisers, thickness 1](docs/ex1_colour.png)

## 2. Select by colour

In **Stage settings → Edit weights**: *Select by* **colour band**, *From* **1.00**, *to* **6.00** (in units of |w|/w₉₉,
so 1,100 to 6,600 nm), *either sign*, and tick **The same tensor in every layer**. The page veils everything else and
reports **560 of 55,040 cells (1.02%), across 5 layers**.

![the selection, unselected cells veiled](docs/ex2_select.png)

## 3. Edit and read the answers back

*Then* **set to zero**, **Apply**. The page re-tells the story with the edited weights:

| Readout | Value |
|---|---|
| cells changed | 560 of 260,032 |
| weight angle, edited from original | 6.37° |
| answer angle, next token after the prompt | 4.47° |
| answer angle, mean along the story | 8.37° |
| degrees of answer per degree of weight | 1.31 |
| stories part at token | 17 |

Original: *"…there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red
ball…"* Edited: *"…She loved to play with her toys and her parents. One day, she went to the park with her mommy.
They saw a big boat and a small boat…"*

![after the edit](docs/ex3_after.png) ![the lab panel](docs/ex4_panel.png)

## 4. Tune the dose, outside the page

The page is for looking; dose curves are run by script, so that the same cells are edited every time (the locked,
Lagrangian frame) and both kinds of answer change are recorded:

```
python3 weight-provenance/lab/sweep.py --grid weight-provenance/lab/grids/example_colour_band.json
```

The grid scales the same band (|w| ≥ w₉₉, all five layers) by a = 1.5, 0.75, 0.5, 0.25 and 0, in the attention query
matrices (`wq`) and in the feed-forward output matrices (`w2`). Results: `weight-provenance/records/lab/sweeps/example_colour_band.jsonl`.

| Tensor | a | Cells | Weight angle | Answer angle, first token | Answer angle, mean | Degrees per degree | Stories part at | KL, nats per token (± se) |
|---|---|---|---|---|---|---|---|---|
| wq | 0.75 | 205 | 2.225° | 0.84° | 1.26° | 0.568 | 58 | 0.0007 ± 0.0042 |
| wq | 1.5 | 205 | 4.362° | 0.42° | 2.38° | 0.547 | 17 | 0.0252 ± 0.0078 |
| wq | 0.5 | 205 | 4.470° | 2.05° | 2.68° | 0.599 | 32 | 0.0065 ± 0.0101 |
| wq | 0.25 | 205 | 6.729° | 2.88° | 4.12° | 0.613 | 32 | 0.0227 ± 0.0134 |
| wq | 0 | 205 | 8.996° | 3.22° | 5.54° | 0.615 | 32 | 0.0483 ± 0.0153 |
| w2 | 0.75 | 555 | 1.579° | 1.27° | 1.97° | 1.249 | 17 | 0.0100 ± 0.0055 |
| w2 | 1.5 | 555 | 3.128° | 2.92° | 4.29° | 1.370 | 36 | 0.0266 ± 0.0109 |
| w2 | 0.5 | 555 | 3.166° | 2.45° | 3.92° | 1.238 | 17 | 0.0363 ± 0.0110 |
| w2 | 0.25 | 555 | 4.758° | 3.50° | 5.97° | 1.255 | 17 | 0.0821 ± 0.0173 |
| w2 | 0 | 555 | 6.352° | 4.37° | 8.40° | 1.323 | 17 | 0.1575 ± 0.0251 |

What it shows, and what it does not:

- **Where matters more than how much.** Within a family, degrees of answer per degree of weight stays within about
  12% across a four-fold range of dose (wq 0.55 to 0.62; w2 1.24 to 1.37). Between the two families it differs by a
  factor of about 2. One model, one rule, one prompt: a pattern to test on more, not a law.
- **Two answer measures, kept apart.** The answer angle is teacher-forced (both models read the original story). The
  KL per token is free-running (estimated from 8 sampled stories, the same 8 for every row). They rank the doses alike
  except up-scaling (a = 1.5) against a = 0.5, where they swap; there the KL difference is about 1.4 standard errors
  in wq and under one in w2, so the swap is not established.
- **The parting token is not a dose scale.** It is not monotone in the dose (wq: 58, 17, 32, 32, 32): it depends on
  where the original story has a close second choice.
- **Page and script agree up to the 99th percentile.** The page selects 560 cells, the script 555, and the page reads
  6.37° / 8.37° against the script's 6.352° / 8.40°, with the same edited story and the same parting token. The
  page's w₉₉ is estimated from a sample of each tensor; the script's is exact. The lab's greedy tokens match the
  reference implementation exactly (`weight-provenance/lab/lab.json`).

## Caveats that apply to every lab edit

- Re-selecting on the current weights after an edit (what the page does) and keeping the first selection (what the
  script does with `--select locked`) differ when an edit is repeated; use the script for any dose series.
- On the λ plate, w and −w − w_ref show the same colour, so sign is read reliably only for |w| < w_ref / 2.
