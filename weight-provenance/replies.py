"""replies: what a model's answers and its weights' optical summary look like, for the reply-fingerprint test.

src: internal · open-weight models only. Brigid Bernier and Claude (Anthropic), December 2026.

For each model, two records:
  answers   (GPT-2 vocabulary only) 400 lists of ten numbers 1..100 sampled at temperature 1 from frame E, with the
            exact probability of every number at every step; and the model's exact probabilities on 200 shared probe
            lists (the same contexts for every model), for distances between models that need no sampling noise.
  optics    order-free, per weight matrix: w99 (the tool's thickness reference), rms, and the top 32 singular values
            (stretches). Unchanged by renumbering units or rotating heads, so a disguise cannot move it.
Writes records/replies/<repo with / as __>.npz and one summary row per model.

With --clocks (PROVENANCE_PLAN.md, step 2) the same file also holds, over the whole capture grid:
  clock A   as above, plus the mass on the numbers at every probe place (probe_mass);
  clock B   the number-list probe after a preamble of K rare tokens, and of K common tokens as the control
            (b_rare_k<K>, b_common_k<K>, and *_mass): K in frame B_K; the main K at all ten places, the others at the
            first GRID_PLACES places. The tokens of each probe are drawn from the seed (b_rare_tok, b_common_tok);
            a smaller K uses the first K of the same draw;
  clock C   sqrt(p) over the fixed token subset plus one "rest" bin, float16, for the start token and 20 one-token
            starts (c_sqrt); and, computed before anything is reduced, the exact full-vocabulary angle to GPT-2 in
            float64 (c_deg_full), next to the same angle after reduction (c_deg_reduced) and after reduction and
            float16 rounding (c_deg_stored);
  clock D   the number-list probe after F tokens of fixed filler (d_f<F>, d_f<F>_mass), F in frame D_FILL; only for
            models whose position table has the rows;
  rulers    the two weight angles (whole model, median over blocks) against GPT-2 and against the model's root.
--seed 1 is the twin: the second probe set, the second filler, new token draws and new sampled lists.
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
CLOCK_COLS = ['seed', 'ctx_rows', 'clocks', 'mass_probe', 'mass_b_rare', 'mass_b_common', 'mass_d', 'c_deg_full_med', 'c_deg_stored_med', 'c_reduction_max', 'c_f16_max',
              'deg_all_gpt2', 'deg_blocks_med_gpt2', 'root', 'deg_all_root', 'deg_blocks_med_root', 'npz_kb']
GPT2 = 'openai-community/gpt2'
V0 = 50257                          # GPT-2's vocabulary; tokens a model adds beyond it are counted in the rest bin
CHUNK = 25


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
def step(P, cfg, idx, past=None, keep=True):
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
        if keep:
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
def answers(P, cfg, seed=SEED, n_lists=N_LISTS, probe=None):
    num = torch.tensor(FRAME['num_ids']); comma = FRAME['comma_id']; prompt = FRAME['prompt_ids']; head = P.get('lm_head.weight', P['wte.weight'])
    g = torch.Generator().manual_seed(seed)
    _, past0 = step(P, cfg, torch.tensor([prompt[:-1]]))                   # the shared prompt, once
    paths = torch.zeros(n_lists, K, dtype=torch.long); probs = torch.zeros(n_lists, K, 100); mass = torch.zeros(n_lists, K)
    for s in range(0, n_lists, 100):
        past, feed = past0, torch.full((100, 1), prompt[-1])
        for k in range(K):
            h, past = step(P, cfg, feed, past)
            z = (h[:, -1] @ head.T).double()
            mass[s:s + 100, k] = z.log_softmax(-1)[:, num].exp().sum(-1).float()
            p = z[:, num].softmax(-1)
            pick = torch.multinomial(p, 1, generator=g).squeeze(1)
            paths[s:s + 100, k] = pick + 1; probs[s:s + 100, k] = p.float()
            feed = torch.stack([num[pick], torch.full((100,), comma)], 1)
    probe = torch.tensor(FRAME['probe'] if probe is None else probe); B = len(probe)
    toks = torch.empty(B, 2 * K - 1, dtype=torch.long); toks[:, 0] = prompt[-1]; toks[:, 1::2] = num[probe[:, :-1] - 1]; toks[:, 2::2] = comma
    h, _ = step(P, cfg, toks, past0)
    pprobe = (h[:, 0::2] @ head[num].T).double().softmax(-1).float()
    return paths.numpy().astype(np.int8), probs.numpy().astype(np.float16), mass.numpy(), pprobe.numpy().astype(np.float16)


# ---------------------------------------------------------------- clocks B, C, D (PROVENANCE_PLAN.md, step 2)
def list_tokens(probe, places):
    """The tokens of the probe lists up to the place that is read last: prompt end, number, comma, number, ..."""
    num = torch.tensor(FRAME['num_ids']); probe = torch.as_tensor(probe)
    toks = torch.empty(len(probe), 2 * K - 1, dtype=torch.long)
    toks[:, 0] = FRAME['prompt_ids'][-1]; toks[:, 1::2] = num[probe[:, :-1] - 1]; toks[:, 2::2] = FRAME['comma_id']
    return toks[:, :2 * places - 1]


def on_numbers(h, head):
    """Final states (B, places, d) -> the distribution over the numbers 1..100 and the mass the model leaves on them."""
    num = torch.tensor(FRAME['num_ids'])
    z = (h @ head.T).double()
    zn = z[..., num]
    return zn.softmax(-1).float(), (zn.logsumexp(-1) - z.logsumexp(-1)).exp().float()


@torch.no_grad()
def read_after(P, cfg, before, probe, places):
    """The probe lists read after a context shared by every probe (`before`, token ids, then the prompt)."""
    head = P.get('lm_head.weight', P['wte.weight'])
    _, past0 = step(P, cfg, torch.tensor([list(before) + FRAME['prompt_ids'][:-1]]))
    toks, out, mass = list_tokens(probe, places), [], []
    for s in range(0, len(toks), CHUNK):
        h, _ = step(P, cfg, toks[s:s + CHUNK], past0, keep=False)
        p, m = on_numbers(h[:, 0::2], head)
        out.append(p); mass.append(m)
    return torch.cat(out).numpy().astype(np.float16), torch.cat(mass).numpy().astype(np.float16)


@torch.no_grad()
def read_preamble(P, cfg, pre, probe, places):
    """The probe lists read after a preamble that differs from probe to probe: pre (B, k) tokens, a newline, the prompt."""
    head = P.get('lm_head.weight', P['wte.weight'])
    B = len(pre)
    lead = torch.cat([torch.as_tensor(pre), torch.full((B, 1), 198), torch.tensor(FRAME['prompt_ids'][:-1]).expand(B, -1)], 1)
    toks, out, mass = torch.cat([lead, list_tokens(probe, places)], 1), [], []
    for s in range(0, B, CHUNK):
        h, _ = step(P, cfg, toks[s:s + CHUNK])
        p, m = on_numbers(h[:, lead.shape[1]::2], head)
        out.append(p); mass.append(m)
    return torch.cat(out).numpy().astype(np.float16), torch.cat(mass).numpy().astype(np.float16)


def draws(seed, n):
    """Which tokens each probe's preamble holds: for every probe, max(B_K) different tokens of the set, in a drawn order.
    numpy's Generator gives the same draw on every machine."""
    rng = np.random.default_rng([20261208, seed])
    kmax = max(FRAME['B_K'])
    pick = lambda ids: np.stack([rng.permutation(np.array(ids))[:kmax] for _ in range(n)])
    return pick(FRAME['rare_ids']), pick(FRAME['common_ids'])


def clock_b(P, cfg, probe, seed):
    rare, common = draws(seed, len(probe))
    out = dict(b_rare_tok=rare.astype(np.int32), b_common_tok=common.astype(np.int32))
    for name, tok in (('rare', rare), ('common', common)):
        for k in FRAME['B_K']:
            p, m = read_preamble(P, cfg, tok[:, :k], probe, K if k == FRAME['B_MAIN'] else FRAME['GRID_PLACES'])
            out['b_%s_k%d' % (name, k)] = p; out['b_%s_k%d_mass' % (name, k)] = m
    return out


def clock_d(P, cfg, probe, seed, rows):
    """Skips a filler length the position table has no rows for. F = 0 is clock A's probe reading (probe_probs)."""
    out, off = {}, 900 * (seed % 2)
    for f in FRAME['D_FILL']:
        if f == 0 or f + len(FRAME['prompt_ids']) + 2 * K > rows:
            continue
        p, m = read_after(P, cfg, FRAME['filler'][off:off + f], probe, K if f == FRAME['D_MAIN'] else FRAME['GRID_PLACES'])
        out['d_f%d' % f] = p; out['d_f%d_mass' % f] = m
    return out


def bh_angle(a, b):
    """Bhattacharyya angle in degrees between rows of sqrt-probabilities. Each row is first brought to unit length (a
    stored float16 row is off by about 1e-4, which arccos near 1 would turn into a false half degree), and the angle is
    taken from the chord between the two, which stays exact when the angle is tiny."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a / np.linalg.norm(a, axis=-1, keepdims=True), b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=-1) / 2, 0, 1)))


def reduce_c(p, share=None):
    """Full distributions (contexts, V0 + 1: the vocabulary and a bin for added tokens) -> the fixed subset plus one rest bin.
    The subset is every token GPT-2 needs to cover `share` of its mass at some context (frame c_level)."""
    sub = np.flatnonzero(np.array(FRAME['c_level']) < float(FRAME['c_mass'] if share is None else share))
    q = p[:, sub]
    return np.concatenate([q, np.clip(1 - q.sum(1, keepdims=True), 0, None)], 1)


@torch.no_grad()
def full_c(P, cfg):
    """Float64 distributions over GPT-2's vocabulary after each context; mass on tokens a model adds goes to a last bin."""
    head = P.get('lm_head.weight', P['wte.weight']).double()
    out = []
    for ctx in FRAME['c_contexts']:
        h, _ = step(P, cfg, torch.tensor([ctx]))
        p = (h[0, -1].double() @ head.T).softmax(-1).numpy()
        out.append(np.concatenate([p[:V0], [p[V0:].sum()]]))
    return np.stack(out)


def clock_c(P, cfg, ref_full):
    """ref_full: GPT-2's own full distributions from this job (float64), or None when they could not be read."""
    p = full_c(P, cfg)
    red = reduce_c(p)
    stored = np.sqrt(red).astype(np.float16)
    out = dict(c_sqrt=stored, c_norm_err=np.abs((stored.astype(np.float64) ** 2).sum(1) - 1), c_rest=red[:, -1],
               c_deg_f16=bh_angle(np.sqrt(red), stored))              # what float16 rounding alone does to this model's vectors
    if ref_full is not None:
        ref_red = reduce_c(ref_full)
        out.update(c_deg_full=bh_angle(np.sqrt(p), np.sqrt(ref_full)), c_deg_reduced=bh_angle(np.sqrt(red), np.sqrt(ref_red)),
                   c_deg_stored=bh_angle(stored, np.sqrt(ref_red).astype(np.float16)),
                   c_shares=np.array(sorted(float(k) for k in FRAME['c_sizes'])),             # the same angle on smaller subsets, for choosing the share
                   c_deg_by_share=np.stack([bh_angle(np.sqrt(reduce_c(p, m)), np.sqrt(reduce_c(ref_full, m))) for m in sorted(float(k) for k in FRAME['c_sizes'])]))
    return out, p


def load_gpt2(log=print):
    """GPT-2 small, once per job: its weights (for the rulers) and its full clock-C distributions (float64)."""
    mdl, info, hubcfg = wp.open_model({'repo': GPT2}, mode='file', cache='/tmp/wp_replies', log=log)
    L = wp.Loaded(mdl, GPT2, hubcfg, info)
    mdl.src.close()
    lay = wp.gpt2_layout(L.t, hubcfg)
    cfg = dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=1e-5, scale_by_layer=False, act='tanh')
    return L, full_c(imp.to_torch(L), cfg)


def run_model(spec, out_dir, log=print, clocks=False, seed=0, ref=None, root=None):
    """ref: (GPT-2's weights, its full clock-C distributions) or None. root: (name, weights) of this model's root, or None."""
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
    repo = spec.get('repo') or spec.get('label') or os.path.basename(spec.get('path', ''))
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
    rows = T['wpe.weight'].shape[0] if 'wpe.weight' in T else 0
    row.update(vocab_rows=vocab)
    if clocks:
        row.update(seed=seed, ctx_rows=rows, clocks='')
        save.update(version=np.array(FRAME.get('version', 1)), seed=np.array(seed))
        if ref is not None:                                           # the rulers: both weight angles, against GPT-2 and against the root
            r = wp.two_rulers(ref[0], L0)
            row.update(deg_all_gpt2=r['deg_all'], deg_blocks_med_gpt2=r['deg_blocks_med'])
        if root is not None:
            r = wp.two_rulers(root[1], L0)
            row.update(root=root[0], deg_all_root=r['deg_all'], deg_blocks_med_root=r['deg_blocks_med'])
    need = len(FRAME['prompt_ids']) + 2 * K
    if turned:
        row.update(answers='no', note='matrices stored turned: optics only')
    elif lay is None or 'wpe.weight' not in T or rows < need:
        row.update(answers='no', note='not a GPT-2 layout the sampler runs on: optics only')
    elif vocab not in (50257, 50258, 50259) or max(FRAME['num_ids']) >= vocab:
        row.update(answers='no', note='vocabulary is not GPT-2\'s, so the numbers are different tokens: optics only')
    else:
        cfg = dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=float(hubcfg.get('layer_norm_epsilon') or 1e-5),
                   scale_by_layer=bool(hubcfg.get('scale_attn_by_inverse_layer_idx')), act='gelu' if hubcfg.get('activation_function') == 'gelu' else 'tanh')
        P = imp.to_torch(L0)
        probe = FRAME['probe'] if seed == 0 else FRAME['probe_seed1']
        paths, probs, mass, pprobe = answers(P, cfg, seed=SEED + seed, probe=probe)
        q = probs.astype(np.float64)
        save.update(paths=paths, probs=probs, mass=mass, probe_probs=pprobe)
        row.update(answers='yes', n_layer=cfg['n_layer'], width=cfg['width'], mass_on_numbers=round(float(mass.mean()), 4),
                   bits_per_answer=round(float(-(q * np.log2(np.clip(q, 1e-30, 1))).sum(-1).mean()), 4))
        if clocks:
            mean = lambda v: round(float(np.mean(np.asarray(v, np.float64))), 4)
            _, pm = read_after(P, cfg, [], probe, K)                  # clock A again, for the mass at every probe place
            save.update(probe_mass=pm)
            b = clock_b(P, cfg, probe, seed)
            save.update(b)
            d = clock_d(P, cfg, probe, seed, rows)
            save.update(d)
            c, pfull = clock_c(P, cfg, ref[1] if ref is not None else None)
            save.update(c)
            main_b, main_d = 'k%d_mass' % FRAME['B_MAIN'], 'd_f%d_mass' % FRAME['D_MAIN']
            row.update(clocks='A,B,C' + (',D' if main_d in d else ''), mass_probe=mean(pm), mass_b_rare=mean(b['b_rare_' + main_b]),
                       mass_b_common=mean(b['b_common_' + main_b]), mass_d=mean(d[main_d]) if main_d in d else None,
                       c_f16_max=float(c['c_deg_f16'].max()))
            if 'c_deg_full' in c:
                row.update(c_deg_full_med=float(np.median(c['c_deg_full'])), c_deg_stored_med=float(np.median(c['c_deg_stored'])),
                           c_reduction_max=float((c['c_deg_full'] - c['c_deg_reduced']).max()))
            if repo == GPT2 and seed == 0:                            # GPT-2's own full distributions, stored once
                full16 = np.sqrt(pfull).astype(np.float16)
                os.makedirs(out_dir, exist_ok=True)
                np.savez_compressed(os.path.join(out_dir, 'clock_c_gpt2_full.npz'), sqrt_p=full16, contexts=np.array(FRAME['c_contexts']),
                                    f16_deg=bh_angle(np.sqrt(pfull), full16), note=np.array('sqrt(p), float16; the last bin is for tokens a model adds (0 for GPT-2)'))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, re.sub(r'[^A-Za-z0-9._-]', '_', repo.replace('/', '__')) + '.npz')
    np.savez_compressed(out, **save)
    row.update(seconds=round(time.time() - t0, 1), when=time.strftime('%Y-%m-%d %H:%M:%S'))
    if clocks:
        row.update(npz_kb=round(os.path.getsize(out) / 1024, 1))
    log('%s: answers %s%s, %d matrices, %.0f s' % (repo, row['answers'], (' clocks ' + row['clocks']) if row.get('clocks') else '', row['matrices'], row['seconds']))
    return row


def name_of(rid):
    """A hub repository keeps its name; a local file (our own fine-tune checkpoints) is filed under internal/<file name>."""
    return 'internal/' + re.sub(r'\.safetensors$', '', os.path.basename(rid)) if os.path.exists(rid) else rid


def load_root(name, log):
    mdl, info, hubcfg = wp.open_model({'repo': name}, mode='file', cache='/tmp/wp_replies', log=log)
    L = wp.Loaded(mdl, name, hubcfg, info)
    mdl.src.close()
    try:
        os.remove(mdl.src.path)
    except (OSError, AttributeError):
        pass
    return L


def main(argv):
    opt = lambda k, d=None: (argv[argv.index(k) + 1] if k in argv else d)
    log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    torch.set_num_threads(int(opt('--threads', '4')))
    clocks, seed = '--clocks' in argv, int(opt('--seed', '0'))
    out = opt('--out', 'records/parts/replies.csv')
    out_dir = opt('--dir', ('records/clocks' if seed == 0 else 'records/clocks_twin') if clocks else 'records/replies')
    cols = COLS + CLOCK_COLS if clocks else COLS
    done = set(r['repo'] for r in wp.read_rows(out)) if hasattr(wp, 'read_rows') and os.path.exists(out) else set()
    if not done and os.path.exists(out):
        import csv
        done = set(r['repo'] for r in csv.DictReader(open(out, newline='')))
    ids = [x for x in (opt('--ids') or '').split(',') if x]
    if not ids:
        log('the request names no model'); return 2
    refs = json.loads(opt('--refs', '{}'))                              # model -> the repository of its root
    ref, root = None, (None, None)
    if clocks:
        try:
            ref = load_gpt2(log)
        except Exception as ex:
            log('GPT-2 could not be read (%s: %s): no rulers and no exact clock-C angle in this round' % (type(ex).__name__, ex))
    t0, deadline, took, left = time.time(), float(opt('--deadline', '0')) or None, [float(opt('--est', '180'))], []
    for rid in ids:
        if name_of(rid) in done:
            continue
        if deadline and time.time() + 1.25 * max(took) > deadline:
            left.append(rid); continue
        t1 = time.time()
        try:
            want = refs.get(rid)
            if clocks and want and want != GPT2 and want != root[0]:
                root = (None, None)                                   # one root in memory at a time
                try:
                    root = (want, load_root(want, log))
                except Exception as ex:
                    log('root %s could not be read (%s)' % (want, type(ex).__name__))
            rt = (GPT2, ref[0]) if want == GPT2 and ref is not None else root if want and root[0] == want else None
            row = run_model({'path': rid, 'label': name_of(rid)} if os.path.exists(rid) else {'repo': rid}, out_dir, log=log, clocks=clocks, seed=seed, ref=ref, root=rt)
        except Exception as ex:
            row = dict(repo=rid, answers='no', note=('%s: %s' % (type(ex).__name__, ex))[:200], src='internal', code=os.environ.get('WP_CODE', ''))
            log('%s failed: %s' % (rid, row['note']))
        took.append(time.time() - t1)
        wp.append_rows(out, cols, [row])
    if left:
        log('left for the next round: %d (%s)' % (len(left), ', '.join(left)))
    return 3 if left else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
