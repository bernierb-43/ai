"""replies: what a model's answers and its weights' optical summary look like, for the reply-fingerprint test.

src: internal · open-weight models only. Brigid Bernier and Claude (Anthropic), December 2026.

For each model, two records:
  answers   (GPT-2 vocabulary only) 400 lists of ten numbers 1..100 sampled at temperature 1 from frame E, with the
            exact probability of every number at every step; and the model's exact probabilities on 200 shared probe
            lists (the same contexts for every model), for distances between models that need no sampling noise.
  optics    order-free, per weight matrix: w99 (the tool's thickness reference), rms, and the top 32 singular values
            (stretches). Unchanged by renumbering units or rotating heads, so a disguise cannot move it.
Writes records/replies/<repo with / as __>.npz and one summary row per model.
"""
import os
import re
import sys
import json
import time
import math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weightprov as wp          # noqa: E402
import impacts as imp            # noqa: E402  (the same GPT-2 forward pass the training test uses)

FRAME = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'replies_frame.json')))
N_LISTS, K, SEED = 400, 10, 20261207
COLS = ['repo', 'sha', 'answers', 'n_layer', 'width', 'vocab_rows', 'mass_on_numbers', 'bits_per_answer', 'matrices', 'seconds', 'when', 'note', 'src', 'code']


def optics(T):
    """w99, rms and top-32 stretches of every 2-D weight matrix, under its canonical name."""
    out = {}
    for name, a in T.items():
        if a.ndim != 2 or min(a.shape) < 8:
            continue
        x = np.asarray(a, dtype=np.float32)
        ab = np.abs(x.ravel())
        if ab.size > 120000:
            ab = ab[np.linspace(0, ab.size - 1, 120000).astype(np.int64)]
        ab.sort()
        t = torch.from_numpy(np.array(x, dtype=np.float64))
        g = t.T @ t if t.shape[0] >= t.shape[1] else t @ t.T               # stretches from the small Gram matrix: sqrt of its eigenvalues
        s = np.sqrt(np.clip(torch.linalg.eigvalsh(g).numpy()[::-1], 0, None))
        out[name] = dict(w99=float(ab[int(0.99 * (len(ab) - 1))]), rms=float(np.sqrt((x.astype(np.float64) ** 2).mean())), sv=s[:32].astype(np.float32), shape=x.shape)
    return out


@torch.no_grad()
def step(P, cfg, idx, past=None):
    """GPT-2 forward over new tokens `idx` (B, T) given cached keys and values; the same arithmetic as impacts.forward.
    Returns (final hidden states of the new tokens, new cache)."""
    B, Tn = idx.shape
    d, H, L = cfg['width'], cfg['n_head'], cfg['n_layer']
    t0 = 0 if past is None else past[0][0].shape[2]
    x = P['wte.weight'][idx] + P['wpe.weight'][t0:t0 + Tn]
    mask = torch.tril(torch.ones(t0 + Tn, t0 + Tn, dtype=torch.bool))[t0:]
    act = torch.nn.functional.gelu if cfg.get('act') == 'gelu' else imp.gelu_tanh
    ln = torch.nn.functional.layer_norm
    new = []
    for i in range(L):
        p = 'h.%d.' % i
        h = ln(x, (d,), P[p + 'ln_1.weight'], P[p + 'ln_1.bias'], cfg['eps'])
        q, k, v = (h @ P[p + 'attn.c_attn.weight'] + P[p + 'attn.c_attn.bias']).split(d, dim=2)
        q, k, v = [z.view(B, Tn, H, d // H).transpose(1, 2) for z in (q, k, v)]
        if past is not None:
            k = torch.cat([past[i][0].expand(B, -1, -1, -1), k], 2)
            v = torch.cat([past[i][1].expand(B, -1, -1, -1), v], 2)
        new.append((k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // H)
        if cfg.get('scale_by_layer'):
            att = att / float(i + 1)
        att = att.masked_fill(~mask, float('-inf')).softmax(-1)
        x = x + (att @ v).transpose(1, 2).reshape(B, Tn, d) @ P[p + 'attn.c_proj.weight'] + P[p + 'attn.c_proj.bias']
        h = ln(x, (d,), P[p + 'ln_2.weight'], P[p + 'ln_2.bias'], cfg['eps'])
        x = x + act(h @ P[p + 'mlp.c_fc.weight'] + P[p + 'mlp.c_fc.bias']) @ P[p + 'mlp.c_proj.weight'] + P[p + 'mlp.c_proj.bias']
    return ln(x, (d,), P['ln_f.weight'], P['ln_f.bias'], cfg['eps']), new


@torch.no_grad()
def answers(P, cfg):
    num = torch.tensor(FRAME['num_ids']); comma = FRAME['comma_id']; prompt = FRAME['prompt_ids']; head = P.get('lm_head.weight', P['wte.weight'])
    g = torch.Generator().manual_seed(SEED)
    _, past0 = step(P, cfg, torch.tensor([prompt[:-1]]))                   # the shared prompt, once
    paths = torch.zeros(N_LISTS, K, dtype=torch.long); probs = torch.zeros(N_LISTS, K, 100); mass = torch.zeros(N_LISTS, K)
    for s in range(0, N_LISTS, 100):
        past, feed = past0, torch.full((100, 1), prompt[-1])
        for k in range(K):
            h, past = step(P, cfg, feed, past)
            z = (h[:, -1] @ head.T).double()
            mass[s:s + 100, k] = z.log_softmax(-1)[:, num].exp().sum(-1).float()
            p = z[:, num].softmax(-1)
            pick = torch.multinomial(p, 1, generator=g).squeeze(1)
            paths[s:s + 100, k] = pick + 1; probs[s:s + 100, k] = p.float()
            feed = torch.stack([num[pick], torch.full((100,), comma)], 1)
    probe = torch.tensor(FRAME['probe']); B = len(probe)
    toks = torch.empty(B, 2 * K - 1, dtype=torch.long); toks[:, 0] = prompt[-1]; toks[:, 1::2] = num[probe[:, :-1] - 1]; toks[:, 2::2] = comma
    h, _ = step(P, cfg, toks, past0)
    pprobe = (h[:, 0::2] @ head[num].T).double().softmax(-1).float()
    return paths.numpy().astype(np.int8), probs.numpy().astype(np.float16), mass.numpy(), pprobe.numpy().astype(np.float16)


def run_model(spec, out_dir, log=print):
    t0 = time.time()
    mdl, info, hubcfg = wp.open_model(spec, mode='file', cache='/tmp/wp_replies', log=log)
    turned = wp.stored_turned(mdl.shapes())
    L0 = wp.Loaded(mdl, spec.get('repo') or spec.get('path'), hubcfg, info)
    mdl.src.close()
    if getattr(mdl.src, 'path', None) and 'path' not in spec:
        try:
            os.remove(mdl.src.path)
        except OSError:
            pass
    repo = spec.get('repo') or os.path.basename(spec.get('path', ''))
    row = dict(repo=repo, sha=info.get('sha') or '', src='internal', code=os.environ.get('WP_CODE', ''))
    T = L0.t
    if turned:
        T = {k: (a.T if a.ndim == 2 else a) for k, a in T.items()}
    opt = optics(T)
    save = dict(matrices=np.array(sorted(opt)), w99=np.array([opt[k]['w99'] for k in sorted(opt)]), rms=np.array([opt[k]['rms'] for k in sorted(opt)]),
                sv=np.stack([np.pad(opt[k]['sv'], (0, 32 - len(opt[k]['sv']))) for k in sorted(opt)]), shapes=np.array([opt[k]['shape'] for k in sorted(opt)]))
    row.update(matrices=len(opt))
    lay = wp.gpt2_layout(T, hubcfg)
    vocab = T['wte.weight'].shape[0] if 'wte.weight' in T else 0
    row.update(vocab_rows=vocab)
    need = len(FRAME['prompt_ids']) + 2 * K
    if turned:
        row.update(answers='no', note='matrices stored turned: optics only')
    elif lay is None or 'wpe.weight' not in T or T['wpe.weight'].shape[0] < need:
        row.update(answers='no', note='not a GPT-2 layout the sampler runs on: optics only')
    elif vocab not in (50257, 50258, 50259) or max(FRAME['num_ids']) >= vocab:
        row.update(answers='no', note='vocabulary is not GPT-2\'s, so the numbers are different tokens: optics only')
    else:
        cfg = dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=float(hubcfg.get('layer_norm_epsilon') or 1e-5),
                   scale_by_layer=bool(hubcfg.get('scale_attn_by_inverse_layer_idx')), act='gelu' if hubcfg.get('activation_function') == 'gelu' else 'tanh')
        P = imp.to_torch(L0)
        paths, probs, mass, pprobe = answers(P, cfg)
        q = probs.astype(np.float64)
        save.update(paths=paths, probs=probs, mass=mass, probe_probs=pprobe)
        row.update(answers='yes', n_layer=cfg['n_layer'], width=cfg['width'], mass_on_numbers=round(float(mass.mean()), 4),
                   bits_per_answer=round(float(-(q * np.log2(np.clip(q, 1e-30, 1))).sum(-1).mean()), 4))
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, re.sub(r'[^A-Za-z0-9._-]', '_', repo.replace('/', '__')) + '.npz'), **save)
    row.update(seconds=round(time.time() - t0, 1), when=time.strftime('%Y-%m-%d %H:%M:%S'))
    log('%s: answers %s, %d matrices, %.0f s' % (repo, row['answers'], row['matrices'], row['seconds']))
    return row


def main(argv):
    opt = lambda k, d=None: (argv[argv.index(k) + 1] if k in argv else d)
    log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    torch.set_num_threads(int(opt('--threads', '4')))
    out, out_dir = opt('--out', 'records/parts/replies.csv'), opt('--dir', 'records/replies')
    done = set(r['repo'] for r in wp.read_rows(out)) if hasattr(wp, 'read_rows') and os.path.exists(out) else set()
    if not done and os.path.exists(out):
        import csv
        done = set(r['repo'] for r in csv.DictReader(open(out, newline='')))
    ids = [x for x in (opt('--ids') or '').split(',') if x]
    if not ids:
        log('the request names no model'); return 2
    t0, deadline, took, left = time.time(), float(opt('--deadline', '0')) or None, [float(opt('--est', '180'))], []
    for rid in ids:
        if (os.path.basename(rid) if os.path.exists(rid) else rid) in done:
            continue
        if deadline and time.time() + 1.25 * max(took) > deadline:
            left.append(rid); continue
        t1 = time.time()
        try:
            row = run_model({'path': rid} if os.path.exists(rid) else {'repo': rid}, out_dir, log=log)
        except Exception as ex:
            row = dict(repo=rid, answers='no', note=('%s: %s' % (type(ex).__name__, ex))[:200], src='internal', code=os.environ.get('WP_CODE', ''))
            log('%s failed: %s' % (rid, row['note']))
        took.append(time.time() - t1)
        wp.append_rows(out, COLS, [row])
    if left:
        log('left for the next round: %d (%s)' % (len(left), ', '.join(left)))
    return 3 if left else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
