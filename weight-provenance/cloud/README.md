# Conversation Cloud methods, for the provenance work

Methods only, copied from the Conversation Cloud workspace (Brigid Bernier and Claude (Anthropic), December 2026).
No replies sampled through any API are in this repository, and none may be added: the cloud's Claude API data
(pilot runs, binary extension) stay in their own workspace. Here these files run on open-weight samples only
(`src: internal`).

- `cloud_split.py`: splits a pool of reply paths into clouds; batch tests that separate sources
  (`compare_batches`, `group_batches`, `classify_batch`), the test that tells a sampling setting from another source
  (`setting_or_source`, `split_null`), and the surprisal test.
- `gap_rule.py`: the gap rule with walls, an exact probability for the next answer in a list; six settings
  (gamma, kappa, kappa_s, d, kappa_w, d_w) and a temperature-like exponent beta, fitted per batch.

The number-list frame is the same in both projects (frame E, the prompt in `../replies_frame.json`), so samples from
the provenance runs can be fed to these functions as they are.

Also here (methods only):

- `cloud_open.py`: what open weights add to the cloud protocol: exact probabilities (temperature or weights?), the
  budget of change during a short fine-tune (`track_training`), and checkpoint inversion (`locate`). GPT-2 small,
  `src: internal`. Needs torch, onnx and tiktoken; fetches the ONNX model file once.
- `part3/`: Part 3 of the cloud kit, the open-weight test of the cloud's maths (cone count |K|, entropy H, kept mass Z,
  and the Zⁿ pass-share and hard-bound claims): `cloud_runs.py`, `analyze.py`, `prompts.py`, `report.py`, `toy.py`,
  unchanged except that the `claude:` backend is switched off in this copy. Use `--backend hf:<model>` or `toy`.
