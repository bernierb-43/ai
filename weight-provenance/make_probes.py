#!/usr/bin/env python3
"""make_probes: the fixed probe material of clocks B, C and D, added to replies_frame.json. src: internal.

Run once, locally, on GPT-2 small (openai-community/gpt2); the runners only read the token ids it writes.
Everything is built from token ids and from text generated for this project; no text is collected.

  B  rare_ids     50 undertrained tokens of GPT-2's vocabulary. The plan's rule, the shortest token-table rows, does not find
                  them in GPT-2: its shortest rows are its commonest words (' at', ' in', ' on', ...; 48 of the 50 occur in this
                  project's texts). Undertrained rows are instead the ones that never left where every unused row sits. The
                  13 byte tokens that cannot occur in UTF-8 text (0xC0, 0xC1, 0xF5-0xFF) mark that place; a token is
                  undertrained when its row, measured from the mean row, points the same way as theirs (cosine). 56 tokens
                  sit at 0.993 or above and the next is at 0.97, then 0.92, 0.87: control bytes and the known stray tokens
                  ('rawdownload', ' TheNitrome', ' RandomRedditor', ...). The 50 nearest are kept, leaving out the numbers,
                  the comma, the newline, the end-of-text token, every token of the prompt, and any token that occurs in
                  this project's texts (so exposure during our own fine-tune is exactly zero).
     short_ids    the plan's first rule, kept for the record: the 50 shortest rows (not used as a probe set).
     common_ids   50 common tokens, each matched in byte length to one rare token. "Common" is the count in the texts this
                  project already holds as token ids (the generated loads of test version 3 and the fine-tune text).
     B_K          rare or common tokens per probe (the capture grid); which tokens each probe gets is drawn in replies.py
                  from the seed, so a second seed gives a second set.
  C  c_contexts   the start token, and 20 one-token starts (the tokens GPT-2 itself finds likeliest after the start token);
     c_level      for every token, the smallest share of GPT-2's mass at which it enters the kept subset: the mass of the
                  tokens ranked above it, at the context where that is least. The subset for a share m is every token with
                  level < m (the union over contexts of GPT-2's top tokens covering m). c_mass is the share replies.py uses;
                  it stores sqrt(p) on that subset plus one "rest" bin.
  D  filler       1,800 tokens of the generated control text (plain facts): tokens 0-899 for the first seed, 900-1,799
                  for the second. D_FILL: filler lengths of the capture grid.
  probe_seed1     a second set of 200 probe lists made as the first was (100 lists GPT-2 small writes, 100 uniform), for
                  the twin runs.

  python make_probes.py <gpt2.safetensors> <gpt2.tiktoken>
"""
import base64, collections, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weightprov as wp          # noqa: E402
import impacts as imp            # noqa: E402
import replies as rp             # noqa: E402

N_SET, C_STARTS, C_MASS, SEED1 = 50, 20, 0.99, 20261208


def main(weights, vocab):
    frame_path = os.path.join(HERE, 'replies_frame.json')
    F = json.load(open(frame_path))
    tok = {}
    for ln in open(vocab).read().splitlines():
        if ln:
            a, b = ln.split()
            tok[int(b)] = base64.b64decode(a)
    mdl, info, hubcfg = wp.open_model({'path': weights}, mode='file')
    L0 = wp.Loaded(mdl, 'openai-community/gpt2', hubcfg, info)
    lay = wp.gpt2_layout(L0.t, hubcfg)
    cfg = dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=1e-5, scale_by_layer=False, act='tanh')
    P = imp.to_torch(L0)
    wte = P['wte.weight'].double()
    # ---- B
    barred = set(F['num_ids']) | set(F['prompt_ids']) | {F['comma_id'], 198, 50256}
    length = wte.norm(dim=1).numpy()
    short = [int(i) for i in np.argsort(length, kind='stable') if int(i) not in barred][:N_SET]
    texts = json.load(open(os.path.join(HERE, 'loads_text_v3.json')))
    count = collections.Counter(json.load(open(os.path.join(HERE, 'finetune_text_tokens.json')))['ids'])
    for th in ('time', 'space', 'persona', 'control', 'numbers'):
        for part in ('train', 'eval'):
            count.update(texts[th][part])
    unused = sorted(t for t, b in tok.items() if len(b) == 1 and (b[0] in (0xC0, 0xC1) or b[0] >= 0xF5))
    Wc = (wte - wte.mean(0)).numpy()
    r = Wc[unused].mean(0)
    cos = (Wc @ r) / (np.linalg.norm(Wc, axis=1) * np.linalg.norm(r))
    rare = [int(i) for i in np.argsort(-cos, kind='stable') if int(i) not in barred and count.get(int(i), 0) == 0][:N_SET]
    by_len = collections.defaultdict(list)
    for t, c in sorted(count.items(), key=lambda kv: (-kv[1], kv[0])):
        if t not in barred and t not in rare and not tok[t].strip().isdigit():      # no digits: they would lead the number answers
            by_len[len(tok[t])].append(t)
    common, used = [], set()
    for r in rare:
        want = len(tok[r])
        for d in sorted(by_len, key=lambda n: (abs(n - want), n)):
            pick = next((t for t in by_len[d] if t not in used), None)
            if pick is not None:
                common.append(pick); used.add(pick)
                break
    # ---- C
    def full(ctx):
        h, _ = rp.step(P, cfg, torch.tensor([ctx]))
        return (h[0, -1].double() @ wte.T).softmax(-1)
    p0 = full([50256])
    starts = [int(i) for i in torch.argsort(p0, descending=True).tolist() if int(i) != 50256][:C_STARTS]
    contexts = [[50256]] + [[s] for s in starts]
    Pc = torch.stack([full(c) for c in contexts])
    level = np.ones(Pc.shape[1])
    for p in Pc:
        srt = torch.argsort(p, descending=True)
        above = torch.cat([torch.zeros(1, dtype=p.dtype), p[srt].cumsum(0)[:-1]]).numpy()
        level[srt.numpy()] = np.minimum(level[srt.numpy()], above)
    sizes = {m: int((level < m).sum()) for m in (0.5, 0.8, 0.9, 0.95, 0.99)}
    # ---- D
    filler = texts['control']['train'][:1800]
    assert len(filler) == 1800
    # ---- second probe set, made as the first was
    g = torch.Generator().manual_seed(SEED1)
    paths, _, _, _ = rp.answers(P, cfg, seed=SEED1, n_lists=100, probe=F['probe'][:2])
    rng = np.random.default_rng(SEED1)
    probe1 = paths.astype(int).tolist() + rng.integers(1, 101, (100, 10)).tolist()
    F.update(version=2,
             note2='clocks B, C, D (make_probes.py, on openai-community/gpt2 %s): rare_ids = undertrained tokens (rows that point the way the never-used byte tokens do); common_ids = '
                   'matched in byte length; c_contexts = start token and 20 one-token starts; c_level = the mass share at which each token enters the kept subset; filler = generated control text' % (info.get('sha') or 'local file'),
             rare_ids=rare, common_ids=common, short_ids=short, unused_ids=unused, rare_cos=[round(float(cos[t]), 4) for t in rare], rare_bytes=[len(tok[t]) for t in rare], common_bytes=[len(tok[t]) for t in common],
             rare_row_length=[round(float(length[t]), 4) for t in rare], common_row_length=[round(float(length[t]), 4) for t in common],
             common_count=[count[t] for t in common], rare_count=[count.get(t, 0) for t in rare],
             B_K=[2, 4, 8, 16], B_MAIN=8, D_FILL=[0, 300, 600, 900], D_MAIN=600, GRID_PLACES=2,
             c_contexts=contexts, c_mass=C_MASS, c_level=[round(float(x), 5) for x in level], c_sizes={str(k): v for k, v in sizes.items()}, filler=filler, probe_seed1=probe1)
    json.dump(F, open(frame_path, 'w'))
    print('rare:', [tok[t] for t in rare[:12]], 'row lengths %.3f to %.3f (median of all %.3f)' % (length[rare[0]], length[rare[-1]], np.median(length)))
    print('common:', [tok[t] for t in common[:12]], 'counts', [count[t] for t in common[:12]])
    print('byte lengths rare', sorted(collections.Counter(len(tok[t]) for t in rare).items()), 'common', sorted(collections.Counter(len(tok[t]) for t in common).items()))
    print('rare tokens seen in the project texts:', sum(count.get(t, 0) > 0 for t in rare))
    print('C starts:', [tok[s] for s in starts])
    print('rare cosines %.4f to %.4f' % (cos[rare[0]], cos[rare[-1]]), '· all rare:', [tok[t] for t in rare])
    print('C subset sizes by mass share:', sizes)
    return Pc.numpy()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
