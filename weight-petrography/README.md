# Weight Petrography: source

Brigid Bernier and Claude (Anthropic), December 2026.

The source of the Weight Petrography page: a model's weights shown as thin sections under polarised light, plus the
weight lab (E3), where cells of a small open-weight model are chosen by a rule, edited, and the model re-tells its
story at once. The live page is a claude.ai artifact that Brigid publishes; this folder is what it is built from.

- `src/index.template.html`: markup and styles. `src/js/*.js`: the code, concatenated in file-name order.
- `python3 weight-petrography/build.py` writes `site/index.html` (ignored by git). The data packs the page fetches
  (`site/d/...`) are large and live with the published page; the lab's model files are in
  `weight-provenance/records/lab/`, and the page carries each one as a lossless 8-bit grey PNG of its bytes.
- `src/js/11_lab.js` must give the same greedy tokens as `weight-provenance/lab/lab_model.py`; the reference outputs
  are in `weight-provenance/lab/lab.json`.
