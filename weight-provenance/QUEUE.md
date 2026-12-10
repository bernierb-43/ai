# Queue

Brigid Bernier and Claude (Anthropic). Everything not yet done, in the order we plan to take it. Open-weight models
only (`src: internal`); no API data in this repo. Move an item to "Done" with the commit that closes it.

## In progress

- Nothing. Next up is E1.

## Next

0. **E3 follow-ups.** Use the lab for a first dose curve by hand: one tensor family, one rule, increasing share, and
   record degrees of answer per degree of weight. Then decide whether to script it (same forward pass in
   `lab/lab_model.py`). A "most moved" copy from a fire-text fine-tune once E2 has one.
1. **E1, partial fine-tunes** (plan section E1). Headline readouts: clock C and the bounce, the two clocks with the
   most different closure doses.
2. **E2, fire-text dose** (plan section E2). Federal records only; two factors crossed (specificity × quantity), each
   cell at one pass and at a fixed step budget. Headline readouts as E1, plus fact recall and the on/off ratio.
3. **Closure-dose figure** from `records/analysis/followup.json`: hit rate against weight angle per clock, with the
   fitted curves and per-bin chance.

## Left over from earlier runs

- GPT-2 XL family (10 descendants): jobs died within five minutes, almost certainly out of memory. Try one model per
  job, or read the three specimen matrices by range only.
- Five large and medium models not read (`ainize/gpt2-simpsons-script-large`,
  `ma921/gpt2-large_dpo_imdb_noise20_epoch5`, `GabbyDaBUNBUN/DialoGPT-medium-PinkiePie`,
  `Vaneanea/DialoGPT-medium-stewie-p-test-1`, `sohammandal01/gpt2-aligned-dpo-full-assignment`).
- MiniLLM init → SFT → MiniLLM weight angles on the one ruler (so the sequence gets degrees per degree).
- Cloud Part 3 on plain GPT-2: needs transformers 4.x (no chat template; it fails silently with zero replies).
- Π_exposure and Π_window for hub fine-tunes: their texts and windows are not published; only measurable on our own
  fine-tunes (E1, E2 will add more).
- More prompt families for the answer clocks (text, binary strings), so the clocks are not number-lists only.
- Sweep follow-ups: the push-map reading in `impacts.py`; roots by clustering the sketches (1,027 random-draw models
  sit 80° or more from every root); the all-layer recheck; comparing position tables across roots; a "pruned" kind
  label; more seeds.
- Weight Petrography: the cloud tree view in Response angles (open-weight samples only); the cut-off "127" label on
  the Models "All 4,153" histogram; the end-to-end cloud estimator notebook.

## On Brigid's side

- Delete the leftover `weight-provenance` branch name in the Sandbox repository (nothing from this project belongs
  there).

## Done

- **E3, weight-tweak lab** in Weight Petrography (artifact version 1796946295-cf20). stories260K and stories15M
  (MIT) run in the page. Six selection rules: colour band, strongest rows, strongest columns, principal pattern,
  smallest, most moved by a 100-step fine-tune on the licence texts. Four edits: scale, zero, flip, noise. The page
  shows the answer angle per token, the weight angle and degrees per degree. Reference and fine-tune:
  `lab/lab_model.py`, `lab/lab.json`. The page's JavaScript reproduces the Python greedy tokens exactly for both
  models and both copies. Fine-tune angles: 4.16° (260K), 3.94° (15M).

- Step 0 on the full sample and the closure dose per clock: `followup.py`, `records/analysis/followup.json`
  (commit 0a9851a).
- Full run of clocks A to D on 169 models: `records/analysis/REPORT.md` (commit ba68718).
