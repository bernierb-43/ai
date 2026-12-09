# Weight provenance records

Brigid Bernier and Claude (Anthropic), December 2026. Open-weight models only (`src: internal`).

Readings of public model weight files on the Hugging Face hub, taken by byte range, with no code from
the files ever run. Each model is measured against the parent its card declares and against a set of
independently trained roots.

## Files

| File | What it holds |
|---|---|
| `records/records.csv` | One row per model: the quick lineage reading (merged from `records/parts/`) |
| `records/impacts.csv` | One row per model and impact: the standard training test |
| `records/parts/curated.jsonl` | Full readings for the curated pairs, including restoration and known copies |
| `records/roots_matrix.csv` | Median angle between every pair of roots |
| `records/sketches/*.npz` | A short fingerprint per model, for grouping models without re-reading them |
| `records/logs/` | The last lines each run printed |
| `weightprov.py` | Reader and readings |
| `impacts.py` | The standard training test |
| `make_loads.py`, `loads_text_v3.json` | The generated text loads of test version 3, and how they are made |
| `tune_v3.py` | How the settings of version 3 were chosen, on GPT-2 small only |
| `replies.py`, `replies_frame.json` | Answers on the number-list frame; with `--clocks`, the four black-box clocks over the capture grid and both weight rulers (`records/clocks/`, twins in `records/clocks_twin/`) |
| `make_probes.py` | How the probe material of clocks B, C and D in `replies_frame.json` was made, on GPT-2 small |
| `finetune.py`, `finetune_text_tokens.json` | GPT-2 small trained 1, 10 and 100 steps on the licence texts, read on both rulers |
| `make_sample.py`, `manifests/sample_v1.json` | The seeded, stratified sample of about 200 models and its request files |
| `standards.py`, `first_order.py` | The reference standards (families by weights) and the first-order checks |
| `score_clocks.py`, `groups.py`, `cloud_checks.py`, `report.py` | Scores of the clocks, the nondimensional groups and response surface, the cloud methods on these records, and the figures; results in `records/analysis/REPORT.md` |
| `cloud/` | Conversation Cloud methods (no API data) |
| `run_request.py`, `merge_records.py` | Runs one request; merges the part files |
| `tests/` | Offline checks: `test_pipeline.py`, `test_clocks.py`, `test_sweep.py` (with `hubstub.py`, a local stand-in for the hub) |
| `roots.json`, `manifests/`, `requests/` | What was asked for |

## Running more

On github.com: Actions > weight provenance > Run workflow, and type the name of a request file from
`requests/`. To ask for something new, copy a request file, change it, and commit it; a run starts by
itself. Runs use GitHub's hosted runners and read the hub without an account.

Three rules keep a job from failing half way. Each answers a fault of the first night's runs (7 December 2026):

1. **A job runs from a copy of the code taken when it starts.** A later push cannot change the code under it.
   Every row carries the commit it was written by, in the `code` column.
2. **A job stops in time.** It starts nothing new 58 minutes in, saves, and ends normally, well inside its
   75-minute limit. Work that is left is named in the log; pushing the same request again continues it.
3. **Rows are written by column name.** When the columns change, the file is rewritten under the union of
   old and new columns first. A file that already holds a misaligned row is refused, not appended to.

Keep a training-test request to about three models; a request that selects no known impact is an error.

## The training test, by version

`records/impacts.csv` has a `test` column and a `use` column.

| Version | Impacts | Status |
|---|---|---|
| v1 | `all`, `tokens`, `positions`, `attention`, `mlp`, `norms`, `adapter`, `last2`, `load:pairs`, `load:repeat`, `load:place` | In use. Equal steps and rate, which is not equal effort. |
| v2 | `text:*`, `match:*` | Retired. The prose loads were about 240 tokens and the rate was too high, so they measured disturbance, not learning. The stop rule overshot its target. Rows are kept and labelled. |
| v3 | `text3:time`, `text3:space`, `text3:persona`, `text3:numbers`, `text3:control`; `match3:all`, `match3:tokens`, `match3:positions`, `match3:attention`, `match3:mlp`, `match3:norms`, `match3:last2` | In use. |

Version 3 text loads are generated sentences (about 4,200 training tokens and 1,300 held-out tokens per
theme), written for this project; the held-out sentences use different sentence frames. `control` is plain
facts with none of the three themes. They are a probe of time, space and a first-person character, and are
separate from any conversation transcript. Text loads run only on models with the GPT-2 vocabulary.

Version 3 matched effort trains each part until the pairs and place rules improve by exactly 1 bit on
average, then compares the angle and the shift of ordinary text at that equal gain (`gain`, `reached`,
and a fractional `steps`).

The settings of version 3 were chosen on GPT-2 small alone and then frozen. They may suit GPT-2's own
descendants better than unrelated models; read differences between lineages with that in mind.

## Main columns of records.csv

`deg_*` are angles in degrees between the model and its reference: 0 is identical, about 90 is unrelated.
`ref_is` says whether the reference is the parent the card declares or the nearest root.
`same` is the share of weights that are bit-identical. `rank_med` is the stable rank of the change
(training gives a low rank; noise gives a rank near `noise_rank_med`). `tz13` is the share of weights
whose last 13 bits are zero (1 means the weights passed through 16-bit floats).
`best_root`, `best_root_deg`, `next_root_deg`: the nearest root, its angle, and the next root's angle.
