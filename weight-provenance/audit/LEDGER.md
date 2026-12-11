# Audit ledger

The director's task board. One row per item. Columns: id · item · source · importance (1 high to 3 low) ·
difficulty (H = Haiku can do it, S = Sonnet, O = needs the director or Brigid) · owner · status
(open, assigned, found, fixed, rejected, needs-brigid) · result (commit or findings file).

Seeded 10 December 2026 by Brigid Bernier and Claude (Anthropic) from the queue, the report and the conversation.

## A. Carried over (open before this audit)

| id | item | source | imp | diff | owner | status | result |
|---|---|---|---|---|---|---|---|
| A1 | Lab page: add a free-running measure beside the teacher-forced angle (split token already shown; add KL per token from sampled stories, as `lab/sweep.py`) | lab, 10 Dec | 1 | S | | open | |
| A2 | Lab page: add a "lock selection to the original weights" switch (Lagrangian frame), default on for experiments; label the current behaviour "re-select on current weights" | lab, 10 Dec | 1 | S | | open | |
| A3 | REPORT.md says Step 0 was not rerun on the new sample; `followup.py` did rerun it (commit 0a9851a). Fold `records/analysis/followup.json` (closure doses, error correlations, Mantel) into the report | report | 1 | S | sonnet-scientist | fixed | 2ba8e6a |
| A4 | Nearest-neighbour family hit rate by weight-angle bin (0.87 overall against chance 0.56; last bin at chance) is not in the report; check, add with per-bin chance | conversation | 2 | S | sonnet-scientist | fixed | c55e517 (chance is 0.57, not 0.56) |
| A5 | MSWD-style consistency value (median 1,068) is uninformative while the readouts share no physical scale; find a common scale (e.g. Fisher-Rao / Bhattacharyya angle units for every clock) or drop the statistic | conversation | 1 | S | sonnet-scientist | fixed | 19ca832: dropped as not interpretable |
| A6 | Batch unmixing of pooled samples ARI 0.84 against tree split 0.11: explain the gap (method, sample, or leakage) | report | 2 | S | | open | |
| A7 | Gap-rule signature collapsed for 137 of 169 models because the rule cannot express "drawn to the last answer"; extend the rule or record it as a leftover strategy | report | 2 | S | director | rejected | recorded as a strategy that does not fit these models (REPORT "What did not work" 4): the rule cannot express "drawn to the last answer"; extending it is new modelling, not a fix |
| A8 | Tune/report split by family leaves 24 models on the report side; decide on a better split or report its power | report | 2 | S | | open | |
| A9 | Mac 0.3013° against runner 0.3017° for the same weights: name the runner as the reference ruler in the report and README | report | 3 | H | sonnet-scientist | fixed | efe0702 (torch also differs: 2.11.0 vs 2.15.0+cpu) |
| A10 | E1 partial fine-tunes (plan E1); headline readouts clock C and the bounce | queue | 1 | S | sonnet-engineer | found | c2e806b, dff235a: all clocks move under all five methods; clock ratios differ by method (C/A 1.18 full to 4.85 last 2 blocks at 100 steps); one run per cell, no noise floor, losses unmatched |
| A11 | E2 fire-text dose (plan E2): US federal public-domain records only, every source logged; two crossed factors | queue | 2 | S | | open | |
| A12 | Closure-dose figure from `followup.json`: hit rate against weight angle per clock, fitted curves, per-bin chance | queue | 2 | S | | open | |
| A13 | GPT-2 XL family (10 models) died out of memory: one model per job, or read the three specimen matrices by range | queue | 3 | S | | open | |
| A14 | Five large and medium models not read (names in QUEUE.md) | queue | 3 | H | | open | |
| A15 | MiniLLM init → SFT → MiniLLM weight angles on the one ruler (degrees per degree for that sequence) | queue | 2 | S | | open | |
| A16 | Cloud Part 3 on plain GPT-2 needs transformers 4.x (fails silently with zero replies) | queue | 3 | S | | open | |
| A17 | More prompt families for the answer clocks (text, binary strings) | queue | 2 | S | | open | |
| A18 | Sweep follow-ups: push-map reading in `impacts.py`; roots by clustering the sketches; all-layer recheck; position tables across roots; a "pruned" kind label; more seeds | queue | 3 | S | | open | |
| A19 | Page: cloud tree view in Response angles (open-weight samples only); cut-off "127" label on the Models histogram | queue | 3 | S | | open | |
| A20 | End-to-end cloud estimator notebook (given a prompt and model info, list the unknowns to assume or calibrate) | queue | 2 | S | | open | |
| A21 | Delete the leftover `weight-provenance` branch name in Sandbox | queue | 3 | O | Brigid | needs-brigid | |

## B. New this audit (filled by the director)

| id | item | source | imp | diff | owner | status | result |
|---|---|---|---|---|---|---|---|
| B1 | Rebuild check: `followup.py`, `score_clocks.py`, `groups.py` rerun with torch 2.11 / numpy 2.5.5; outputs byte-identical to the committed JSON | director | 1 | O | director | fixed | no diff |
| B2 | REPORT.md text against the JSON it cites: every number | deliverable 2 | 1 | H | haiku-auditor → sonnet-scientist | fixed | findings/B2.md: core tables match; moderate: A3 Files line, Jaccard quotes D600 not chosen D900, MiniLLM 14–23 should be 14–28, Π_closure upper quartile to 99 not 70, 3,570 draws unsourced; minor rounding. Counts in "What was run" unchecked | Sonnet verified all 9; fixed in 2ba8e6a, 5d09e61
| B3 | New test: partial Mantel, clock distance against family, controlling for weight angle | deliverable 1 | 1 | S | sonnet-scientist | fixed | 9fcb53c: partial r +0.12 to +0.31 (positive: no ancestry signal); family and dose proxy collinear (r −0.76), so weak test; no pairwise non-root weight angles exist |
| B4 | New test: bootstrap intervals on every closure dose w50 in `followup.json` | deliverable 1 | 1 | S | sonnet-scientist | fixed | 2c5ebe8: w50 intervals span ×6 to ×29 (A level 6.18°, 2.21–22.2; C 10.3°, 2.73–78.2); only A bounce vs C separable (p 0.011 corrected) |
| B5 | New test: Kendall's W across clocks | deliverable 1 | 2 | S | sonnet-scientist | fixed | 43113bc: W 0.885 (0.839–0.921), 0.733 after removing dose; C least concordant. Rerun by director reproduces |
| B6 | New test: Fisher-Rao prediction of degrees per degree on the lab models | deliverable 1 | 1 | S | sonnet-scientist | fixed | f32ada6: ratio measured/predicted 1.046 (1.017–1.084) in the registered small regime; transformer matrices within 1% to ~1° predicted, super-linear beyond; tied embedding fails from ~0.1°. 260K part reruns identically; 15M block merged by hand |
| B7 | `cloud_checks.py` rerun (needs GPT-2 safetensors, anonymous hub read) | deliverable 2 | 2 | S | director | fixed | cloud_checks.py rerun (GPT-2 safetensors sha256 248dfc39…, anonymous hub read): cloud_checks.json byte-identical |
| B8 | Root README for three readers | deliverable 4 | 2 | S | sonnet-scientist | fixed | eb2ebd4, 1b967b7 (director corrections: B3 range, hub wording, deps) |
| B9 | Clock C "full and stored agree to 0.018°" was the float16 maximum; full vs stored reaches 1.08° | director, from report pass | 3 | O | director | fixed | see REPORT changelog |
| B11 | Pairwise weight angles from the stored specimens (three matrices); validate against whole-model angle; rerun B3 with them; result figures | director | 1 | S | sonnet-scientist | found | bec4c08, 2200713: specimen ruler validates (Spearman 0.969, 0.940–0.987, n 138); partial r with real pairwise angle +0.02 (C) to +0.23, no ancestry signal; matched dose: all CIs include 0. Director caveat: the "different family" arm is DialoGPT, itself trained from GPT-2 weights (pairs sit near 13°, not 90°), so this arm compares siblings with cousins, not related with unrelated |
| B10 | Unsourced numbers in "What did not work": 49,242 tokens, 13 byte tokens, "10 descendants" | report pass | 3 | H | | open | |

Scope cut by Brigid, 10 Dec 2026: logit lens, activation patching, CKA/SVCCA, weight spectra, Aitchison/PERMANOVA,
A10, A11 and A13 to A20 are deferred (not rejected) to keep the audit to two waves.

## Progress
- Wave 1 (10 Dec): B1 rebuild reproduces byte for byte; B2 report audit found 5 moderate text errors, no wrong headline; B3–B5 run, none changes a headline (BH over B3–B5 passes; B6 pending).
- Plan: report corrections (B2 items, A3, A4, A5, A9, B4 intervals) wait for B6 so the BH family is final.
- Next: wave 2 = B6 Fisher-Rao (scientist), B7 cloud rerun (director); then report edits, then README.
- Wave 2 (10 Dec): B6 Fisher-Rao holds to first order for transformer matrices, breaks early for the tied embedding; BH over B3–B6 all pass. B7: every committed analysis JSON now reproduces byte for byte.
- Plan unchanged; no finding changes a headline conclusion.
- Next: report corrections (B2 items, A3, A4, A5, A9, B4 intervals, B3–B6 summary), then README (B8).
- Wave 3 (10 Dec): report corrected (A3, A4, A5, A9, all 9 B2 items, audit-tests section, B6 reproducible); director checked hit rates and fixed clock C's 0.018° line (B9).
- Plan: no headline conclusion changed; B10 left open as minor.
- Next: README for three readers (B8), then ask Brigid before push and PR.
- Wave 4 (10 Dec): README rewritten for three readers (B8); director ran every command it gives (B3–B5 reproduce, report.py runs; figures differ by pixels under another matplotlib).
- Plan: all four deliverables done within the cut scope; B10 and deferred items stay open.
- Next: ask Brigid before pushing `audit-2026-12` and opening the pull request.
- Wave 5 (10 Dec, after the PR draft): Brigid asked for the next steps. A10 (E1) assigned with director decisions (marks not matched loss; LoRA lr 1e-3; hub adapters skipped); B11 pairwise specimen angles and result figures assigned; A7 closed as a recorded strategy.
- Plan: B11 replaces B3's proxy if the specimen ruler validates against whole-model angles.
- Next: review E1 and B11, rerun figures, report section.
- Wave 5 done: E1 run (about 3 h wall, memory stalls); B11 validates and finds no ancestry signal at real pairwise angles; figures for B3-B6, B11, E1 checked by eye; director fixed the E1 figure code, a legend and the w50 label.
- Plan: the method-readable clock ratio from E1 is a hypothesis; it needs twin seeds and matched loss before any claim.
- Next: ask Brigid before pushing the new commits.
