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
| `roots.json`, `manifests/`, `requests/` | What was asked for |

## Running more

On github.com: Actions > weight provenance > Run workflow, and type the name of a request file from
`requests/`. To ask for something new, copy a request file, change it, and commit it; a run starts by
itself. Runs use GitHub's hosted runners and read the hub without an account.

## Main columns of records.csv

`deg_*` are angles in degrees between the model and its reference: 0 is identical, about 90 is unrelated.
`ref_is` says whether the reference is the parent the card declares or the nearest root.
`same` is the share of weights that are bit-identical. `rank_med` is the stable rank of the change
(training gives a low rank; noise gives a rank near `noise_rank_med`). `tz13` is the share of weights
whose last 13 bits are zero (1 means the weights passed through 16-bit floats).
`best_root`, `best_root_deg`, `next_root_deg`: the nearest root, its angle, and the next root's angle.
