# Rules for every Claude Code session and agent in this repository

Brigid Bernier and Claude (Anthropic). These rules bind the director and every subagent. If a task seems to need
breaking one, stop and ask Brigid; do not work around it.

## Data and scope
- Open-weight models only. Every record carries `src: internal`. Nothing is compared with, attributed to, or labelled
  as a Claude model, and no Anthropic API call is made from this repository (sampling code refuses API requests unless
  `"allow_api": True`; never set it).
- Conversation Cloud: only its methods and maths live here (`weight-provenance/cloud/`). No Claude API replies enter
  this repo, the records or any viewer panel. The cloud's aim for Claude models is prediction only, never lineage.
- pyvene and other model-internals work stays in its own namespace (`internals/` folder, own symbols), never imported
  by the black-box code, tagged `src: internal`, open-weight models only.
- Excluded on purpose: reconstructing any hosted model's weights from its API (model extraction), log-probability
  geometry of hosted models, timing side channels.

## Secrets and accounts
- Never open, print or grep any `key*.txt`, `.env` or credential file. API keys live only in the `ANTHROPIC_API_KEY`
  variable of Brigid's Terminal and are never written to a file. Tokens and codes are typed only by Brigid.
- Hugging Face: read weights anonymously; never pass a token to a job; total spending cap $20, and this audit spends
  $0. No paid compute of any kind. If anything would cost money, stop and ask.
- Weight files: safetensors by byte range, or pickles only through the restricted unpickler in `weightprov.py`;
  legacy pickles are skipped; `trust_remote_code` is never set; no code from a model repository is ever run.

## Repositories
- Only `bernierb-43/ai`. Nothing from this project goes to `bernierb-43/Sandbox` (geology only).
- Work on the branch `audit-2026-12`. Never push to `main`, never force-push, never merge a pull request. Brigid merges.
- Commit messages end with a `Co-Authored-By:` line naming the Claude model that wrote the commit.
- Joint work is credited "Brigid Bernier and Claude (Anthropic)".

## Scientific practice
- Quote only numbers a run in this repository printed or wrote, with the file they came from.
- Bullet-test every idea before implementing it: give each objection a severity (major, moderate, minor), say plainly
  when an idea survives, and change a position only for evidence or a better argument.
- First-order checks (error correlation, MSWD-style consistency) come before any new score. Capture all data first;
  tune afterwards, on half the standards, and report on the other half.
- Teacher-forced and free-running answer measures are different quantities (see `weight-provenance/lab/sweep.py`).
  Never put them on one axis or compare a lab degrees-per-degree with a hub-model clock without saying which is which.
- Probe and training texts: token ids, public-domain or generated material, US federal public-domain records for the
  fire-text experiment (source of every document logged). No copyrighted text.
