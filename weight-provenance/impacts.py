#!/usr/bin/env python3
# impacts.py - the standard training test: the same short training, applied one part at a time.
# src: internal. Open-weight models only; nothing here touches or describes an API model.
# Brigid Bernier and Claude (Anthropic), December 2026
"""
One standard load, identical for every model, written in token numbers so that no tokenizer is needed.
Each sequence is 64 tokens drawn from 2,048 token numbers (1000 to 3047), with one rule in it:

  pairs    every second token is fixed by the token before it          (an association between tokens)
  repeat   the second half of the sequence repeats the first half      (copying, which needs attention)
  place    every second token is fixed by its position                 (a rule about position)

Eleven impacts, each trained for the same number of steps from the same untouched weights:

  all, tokens, positions, attention, mlp, norms, adapter (rank 4, merged in), last2   on the mixed load
  load:pairs, load:repeat, load:place                                                everything free, one rule

Version 3 adds two families (settings chosen on GPT-2 small alone with tune_v3.py, then frozen for every model):

  text3:time, text3:space, text3:persona, text3:numbers, text3:control
      everything free, trained on generated sentences about one theme (make_loads.py), scored on held-out sentences
      of every theme that use different sentence frames. control is plain facts with none of the three themes.
      Only for models with the GPT-2 vocabulary.
  match3:all, match3:tokens, match3:positions, match3:attention, match3:mlp, match3:norms, match3:last2
      matched effort: each part is trained on the pairs and place rules until they improve by exactly 1 bit on
      average (checked after every step; the last step is cut short so the gain lands on the target), then the
      angle and the shift of ordinary text are compared at that equal gain.

The version-2 names (text:*, match:*) are retired: their prose loads were too short to be learned and their stop
rule overshot. Rows already recorded under those names stay in the records and are flagged by merge_records.py.

For each impact: how well each rule is predicted before and after (bits per predictable token), how far
an ordinary reference text's predictions moved (bits per token), how far each part of the weights turned
(degrees), the rank of the change, and which lineage root the copy sits nearest, before and after.

  python impacts.py --ids repo1,repo2 --out records/parts/impacts-x.csv [--roots roots.json] [--save DIR]
"""
import collections, csv, json, math, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # found next to this file, however Python was started
import weightprov as wp

STEPS, LR, T, N_IDS, LO = 8, 1e-4, 64, 2048, 1000
# 256 token numbers of plain English under the GPT-2 vocabulary (a paragraph about rivers), used only to
# measure how far ordinary predictions move. Under another vocabulary they are simply a fixed sequence.
REF = [464, 7850, 4940, 287, 262, 12269, 290, 8318, 832, 257, 7135, 17177, 878, 340, 12229, 262, 8631, 13, 1318, 340, 33019, 866, 11, 290,
       262, 6450, 290, 34375, 326, 340, 10732, 2121, 284, 262, 4314, 13, 3827, 867, 812, 262, 11685, 1382, 257, 3094, 4336, 286, 33408, 13,
       1649, 262, 6290, 318, 4334, 262, 1660, 16736, 290, 262, 7850, 5667, 663, 6341, 11, 9505, 262, 7032, 351, 3734, 17492, 13, 383, 9818,
       508, 2107, 1474, 262, 1660, 760, 428, 3912, 880, 13, 1119, 4618, 706, 262, 6947, 290, 13222, 878, 262, 1306, 530, 2058, 13, 554,
       262, 5894, 1622, 262, 6518, 2523, 663, 11945, 11, 290, 1402, 20354, 3520, 810, 5916, 4043, 329, 262, 1660, 284, 1441, 13, 27124, 1282,
       284, 4144, 379, 17577, 290, 46166, 13, 383, 2323, 1474, 262, 3331, 318, 2705, 290, 6622, 262, 20842, 286, 511, 3625, 329, 1528, 13,
       317, 1048, 508, 11114, 1863, 262, 5743, 460, 1100, 262, 1621, 286, 262, 1755, 287, 883, 8849, 13, 15894, 262, 4252, 1327, 641, 262,
       2323, 290, 262, 8849, 22100, 13, 383, 7850, 2925, 319, 11, 6225, 3812, 262, 5417, 11, 290, 262, 976, 1660, 326, 3214, 355, 6290,
       319, 262, 14237, 12229, 262, 9151, 379, 938, 13, 1318, 340, 318, 13663, 656, 262, 1633, 757, 416, 262, 4252, 290, 262, 2344, 11,
       290, 262, 890, 7002, 6140, 1752, 517, 13, 2080, 640, 262, 7850, 2458, 663, 1781, 11, 4305, 1468, 44370, 2157, 355, 5897, 24768, 13,
       4380, 1382, 7714, 290, 9619, 284, 1394, 262, 1660, 287, 663, 1295, 11, 475, 262, 7850]

GROUPS = collections.OrderedDict([
    ('tokens', r'^(wte|lm_head)\.weight$'), ('positions', r'^wpe\.weight$'),
    ('attn_qkv', r'^h\.\d+\.attn\.c_attn\.weight$'), ('attn_out', r'^h\.\d+\.attn\.c_proj\.weight$'),
    ('mlp_in', r'^h\.\d+\.mlp\.c_fc\.weight$'), ('mlp_out', r'^h\.\d+\.mlp\.c_proj\.weight$'),
    ('norms', r'(^|\.)ln_(1|2|f)\.(weight|bias)$')])
BLOCKS = ('attn_qkv', 'attn_out', 'mlp_in', 'mlp_out')
IMPACTS = collections.OrderedDict([
    ('all', dict(train='.', loads=('pairs', 'repeat', 'place'))),
    ('tokens', dict(train=GROUPS['tokens'])),
    ('positions', dict(train=GROUPS['positions'])),
    ('attention', dict(train=r'^h\.\d+\.attn\.c_(attn|proj)\.weight$')),
    ('mlp', dict(train=r'^h\.\d+\.mlp\.c_(fc|proj)\.weight$')),
    ('norms', dict(train=GROUPS['norms'])),
    ('adapter', dict(train='adapter', rank=4, lr=1e-3)),
    ('last2', dict(train='last2')),
    ('load:pairs', dict(train='.', loads=('pairs',))),
    ('load:repeat', dict(train='.', loads=('repeat',))),
    ('load:place', dict(train='.', loads=('place',))),
    # version 3: generated sentences on one theme, everything free (GPT-2 vocabulary only)
    ('text3:time', dict(train='.', text='time')), ('text3:space', dict(train='.', text='space')),
    ('text3:persona', dict(train='.', text='persona')), ('text3:numbers', dict(train='.', text='numbers')),
    ('text3:control', dict(train='.', text='control')),
    # version 3: matched effort, each part brought to the same 1-bit gain on the pairs and place rules
    ('match3:all', dict(train='.', match='all')), ('match3:tokens', dict(train=GROUPS['tokens'], match='tokens')),
    ('match3:positions', dict(train=GROUPS['positions'], match='positions')),
    ('match3:attention', dict(train=r'^h\.\d+\.attn\.c_(attn|proj)\.weight$', match='attention')),
    ('match3:mlp', dict(train=r'^h\.\d+\.mlp\.c_(fc|proj)\.weight$', match='mlp')),
    ('match3:norms', dict(train=GROUPS['norms'], match='norms')), ('match3:last2', dict(train='last2', match='last2'))])
# Settings of version 3, chosen on GPT-2 small only (tune_v3.py) and then left alone.
TEXT_LR, TEXT_STEPS, TEXT_BATCH = 1e-5, 12, 8
MATCH_GAIN, MATCH_CAP = 1.0, 48          # GPT-2 small needs 6 to 8 steps; other lineages need more (German GPT-2: up to 21)
MATCH_LR = dict(all=1e-5, tokens=3e-4, positions=1e-2, attention=2.5e-5, mlp=1.5e-5, norms=3e-4, last2=1e-4)   # each reaches 1 bit in 6 to 8 steps on GPT-2 small
THEMES = ('time', 'space', 'persona', 'numbers', 'control')
TEXTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'loads_text_v3.json')))
V3 = ('text3:', 'match3:')
COLS = ['repo', 'sha', 'impact', 'weights_free', 'steps', 'lr', 'pairs_before', 'pairs_after', 'repeat_before', 'repeat_after',
        'place_before', 'place_after', 'ref_shift_bits', 'deg_all', 'deg_blocks', 'deg_tokens', 'deg_positions', 'deg_attn_qkv',
        'deg_attn_out', 'deg_mlp_in', 'deg_mlp_out', 'deg_norms', 'same', 'rank_med', 'bits_med', 'root_before', 'root_before_deg',
        'root_after', 'root_after_deg', 'root_next_deg',
        'time_before', 'time_after', 'space_before', 'space_after', 'persona_before', 'persona_after', 'numbers_before', 'numbers_after',
        'control_before', 'control_after', 'reached', 'gain', 'n_layer', 'width', 'vocab_rows', 'seconds', 'when', 'note', 'src', 'code']


def gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def forward(P, idx, cfg, extra=None):
    """A GPT-2 forward pass from a dictionary of tensors under canonical names. Returns logits."""
    B, Tn = idx.shape
    d, H, L = cfg['width'], cfg['n_head'], cfg['n_layer']
    x = P['wte.weight'][idx] + P['wpe.weight'][:Tn]
    mask = torch.tril(torch.ones(Tn, Tn, dtype=torch.bool))
    act = F.gelu if cfg.get('act') == 'gelu' else gelu_tanh
    for i in range(L):
        p = 'h.%d.' % i
        h = F.layer_norm(x, (d,), P[p + 'ln_1.weight'], P[p + 'ln_1.bias'], cfg['eps'])
        W = P[p + 'attn.c_attn.weight']
        if extra is not None and (p + 'attn.c_attn.weight') in extra:
            a, b = extra[p + 'attn.c_attn.weight']
            W = W + a @ b
        q, k, v = (h @ W + P[p + 'attn.c_attn.bias']).split(d, dim=2)
        q = q.view(B, Tn, H, d // H).transpose(1, 2)
        k = k.view(B, Tn, H, d // H).transpose(1, 2)
        v = v.view(B, Tn, H, d // H).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // H)
        if cfg.get('scale_by_layer'):
            att = att / float(i + 1)
        att = att.masked_fill(~mask, float('-inf')).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, Tn, d)
        x = x + y @ P[p + 'attn.c_proj.weight'] + P[p + 'attn.c_proj.bias']
        h = F.layer_norm(x, (d,), P[p + 'ln_2.weight'], P[p + 'ln_2.bias'], cfg['eps'])
        h = act(h @ P[p + 'mlp.c_fc.weight'] + P[p + 'mlp.c_fc.bias'])
        x = x + h @ P[p + 'mlp.c_proj.weight'] + P[p + 'mlp.c_proj.bias']
    x = F.layer_norm(x, (d,), P['ln_f.weight'], P['ln_f.bias'], cfg['eps'])
    return x @ P.get('lm_head.weight', P['wte.weight']).T


def make_load(seed=2026):
    rng = np.random.default_rng(seed)
    return dict(pi=rng.permutation(N_IDS), place=rng.integers(0, N_IDS, T))


def batch(load, kind, n, rng):
    """n sequences of one rule. Returns (token numbers, mask of the positions whose token the rule fixes)."""
    x = rng.integers(0, N_IDS, (n, T))
    fixed = np.zeros((n, T), bool)
    if kind == 'pairs':
        x[:, 1::2] = load['pi'][x[:, 0::2]]
        fixed[:, 1::2] = True
    elif kind == 'repeat':
        x[:, T // 2:] = x[:, :T // 2]
        fixed[:, T // 2 + 1:] = True
    elif kind == 'place':
        x[:, 2::2] = load['place'][2::2]
        fixed[:, 2::2] = True
    return torch.from_numpy(LO + x), torch.from_numpy(fixed)


def rule_loss(P, cfg, ids, fixed, extra=None):
    """Cross-entropy, in nats, over the positions the rule fixes."""
    logits = forward(P, ids[:, :-1], cfg, extra)
    tgt = ids[:, 1:]
    m = fixed[:, 1:]
    return F.cross_entropy(logits[m], tgt[m])


def text_windows(theme, part, n=None, rng=None):
    """Training: n windows of T tokens at random places of the theme's training text.
    Held-out: every whole window of the theme's held-out text (different sentence frames), end to end."""
    seg = TEXTS[theme][part]
    if part == 'train':
        st = rng.integers(0, len(seg) - T, n)
    else:
        st = list(range(0, len(seg) - T + 1, T))
    return torch.tensor([seg[i:i + T] for i in st])


def match_score(P, cfg, mv):
    """Bits per fixed token on the set a matched run is stopped on, pairs and place averaged."""
    with torch.no_grad():
        return sum(float(rule_loss(P, cfg, *mv[k])) for k in mv) / len(mv) / math.log(2)


def text_loss(P, cfg, ids, extra=None):
    logits = forward(P, ids[:, :-1], cfg, extra)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))


def sigma1(d, iters=30):
    v = torch.randn(d.shape[1], generator=torch.Generator().manual_seed(1))
    v /= v.norm()
    for _ in range(iters):
        v = d.T @ (d @ v)
        v /= v.norm() + 1e-300
    return float((d @ v).norm())


def readings(P0, P1, cfg):
    """How far each part turned, how much is bit-identical, and the rank of the change."""
    by = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    same = total = 0
    ranks, bits = [], []
    pick = sorted(set([0, cfg['n_layer'] // 2, cfg['n_layer'] - 1]))
    for k in P0:
        a, b = P0[k].double(), P1[k].double()
        d = b - a
        s = (float((a * a).sum()), float((b * b).sum()), float((d * d).sum()))
        groups = ['all'] + [g for g, pat in GROUPS.items() if re.search(pat, k)]
        if any(g in BLOCKS for g in groups):
            groups.append('blocks')
        for g in groups:
            for q in range(3):
                by[g][q] += s[q]
        same += int((d == 0).sum())
        total += d.numel()
        m = re.match(r'h\.(\d+)\.', k)
        table = k in ('wte.weight', 'wpe.weight') and by['blocks'][2] == 0
        if s[2] > 0 and (table or ('blocks' in groups and m and int(m.group(1)) in pick)):
            df = d.float()
            ranks.append(s[2] / max(1e-300, sigma1(df) ** 2))
            xa = P0[k].reshape(-1)[::max(1, P0[k].numel() // 100000)].contiguous().view(torch.int32)
            xb = P1[k].reshape(-1)[::max(1, P1[k].numel() // 100000)].contiguous().view(torch.int32)
            x = np.bitwise_xor(xa.numpy().view(np.uint32), xb.numpy().view(np.uint32))
            bits.append(float(np.median(np.frexp(x.astype(np.float64))[1])))
    out = {'deg_' + g: wp.angle_from_sums(*by[g]) for g in ['all', 'blocks'] + list(GROUPS) if g in by}
    out['same'] = same / max(1, total)
    out['rank_med'] = float(np.median(ranks)) if ranks else None
    out['bits_med'] = float(np.median(bits)) if bits else None
    return out


def nearest_root(P, roots):
    """(root id, median angle, next root's angle) over the attention output matrices, layer by layer."""
    res = {}
    for rid, R in roots.items():
        degs, i = [], 0
        while 'h.%d.attn.c_proj.weight' % i in P and 'h.%d.attn.c_proj.weight' % i in R:
            a, b = R['h.%d.attn.c_proj.weight' % i], P['h.%d.attn.c_proj.weight' % i].numpy()
            if a.shape != b.shape:
                break
            degs.append(wp.angle_from_sums(*wp._sums(a, b)))
            i += 1
        if degs:
            res[rid] = float(np.median(degs))
    if not res:
        return None, None, None
    order = sorted(res, key=res.get)
    return order[0], res[order[0]], (res[order[1]] if len(order) > 1 else None)


def load_roots(path, log=print):
    roots = collections.OrderedDict()
    if not path or not os.path.exists(path):
        return roots
    for r in json.load(open(path)):
        try:
            src = wp.HttpSource(wp.hub_url(r['repo'], r.get('file', ''), 'main')) if r.get('file') else None
            if src is None:
                for fn in ('model.safetensors', 'pytorch_model.bin'):
                    try:
                        src = wp.HttpSource(wp.hub_url(r['repo'], fn, 'main'))
                        break
                    except Exception:
                        src = None
            mdl = wp.Model(src, r['repo'])
            names = [n for n in mdl.canon if re.match(r'h\.\d+\.attn\.c_proj\.weight$', n)]
            roots[r['id']] = wp.Loaded(mdl, r['id'], names=names).t
        except Exception as ex:
            log('root %s unreadable: %s: %s' % (r['repo'], type(ex).__name__, str(ex)[:100]))
    return roots


def to_torch(loaded):
    """Tensors for training: copies, with the output table tied to the token table when the file ties them."""
    P = collections.OrderedDict((k, torch.from_numpy(np.array(a, dtype=np.float32, copy=True))) for k, a in loaded.t.items())
    if 'lm_head.weight' in P and P['lm_head.weight'].shape == P['wte.weight'].shape and torch.equal(P['lm_head.weight'], P['wte.weight']):
        del P['lm_head.weight']
    return P


def run_model(spec, roots, save=None, impacts=None, log=print, steps=STEPS):
    """All impacts for one model. spec: {'repo': ..} or {'path': ..}. Returns a list of rows."""
    t0 = time.time()
    mdl, info, hubcfg = wp.open_model(spec, mode='file', cache='/tmp/wp_impacts', log=log)
    turned = wp.stored_turned(mdl.shapes())
    L0 = wp.Loaded(mdl, spec.get('repo') or spec.get('path'), hubcfg, info)
    mdl.src.close()
    if getattr(mdl.src, 'path', None) and 'path' not in spec:
        try:
            os.remove(mdl.src.path)
        except OSError:
            pass
    lay = wp.gpt2_layout(L0.t, hubcfg)
    base = dict(repo=spec.get('repo') or os.path.basename(spec.get('path', '')), sha=info.get('sha') or '', src='internal')
    if turned:
        return [dict(base, impact='', note='matrices stored turned; the training test does not run on this layout')]
    if lay is None or 'wpe.weight' not in L0.t or L0.t['wpe.weight'].shape[0] < T or L0.t['wte.weight'].shape[0] < LO + N_IDS:
        return [dict(base, impact='', note='not a GPT-2 layout this test can run on')]
    cfg = dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=float(hubcfg.get('layer_norm_epsilon') or 1e-5),
               scale_by_layer=bool(hubcfg.get('scale_attn_by_inverse_layer_idx')), act='gelu' if hubcfg.get('activation_function') == 'gelu' else 'tanh')
    base.update(n_layer=cfg['n_layer'], width=cfg['width'], vocab_rows=L0.t['wte.weight'].shape[0])
    P0 = to_torch(L0)
    del L0
    load = make_load()
    ev = {k: batch(load, k, 4, np.random.default_rng(900 + i)) for i, k in enumerate(('pairs', 'repeat', 'place'))}
    ref = torch.tensor([[t % P0['wte.weight'].shape[0] for t in REF]])
    gpt2_vocab = P0['wte.weight'].shape[0] == 50257
    wanted = [n for n in IMPACTS if impacts is None or n in impacts]
    # theme scores are taken for the version-3 impacts only, on models that share GPT-2's vocabulary
    tev = {k: text_windows(k, 'eval') for k in THEMES} if gpt2_vocab and any(n.startswith(V3) for n in wanted) else {}
    # the set a matched run is stopped on; it is not the set whose scores are reported
    mv = {k: batch(load, k, 8, np.random.default_rng(950 + i)) for i, k in enumerate(('pairs', 'place'))}
    mbase = match_score(P0, cfg, mv) if any(IMPACTS[n].get('match') for n in wanted) else None
    with torch.no_grad():
        before = {k: float(rule_loss(P0, cfg, *ev[k])) / math.log(2) for k in ev}
        tbefore = {k: float(text_loss(P0, cfg, tev[k])) / math.log(2) for k in tev}
        ref0 = F.log_softmax(forward(P0, ref, cfg), -1)
    rb = nearest_root(P0, roots)
    rows = []
    for name, imp in IMPACTS.items():
        if impacts is not None and name not in impacts:
            continue
        if imp.get('text') and not gpt2_vocab:
            continue
        t1 = time.time()
        P = collections.OrderedDict((k, v.clone()) for k, v in P0.items())
        extra = None
        if imp.get('text'):
            lr, n_steps = TEXT_LR, TEXT_STEPS
        elif imp.get('match'):
            lr, n_steps = MATCH_LR[imp['match']], MATCH_CAP
        else:
            lr, n_steps = imp.get('lr', LR), steps
        if imp['train'] == 'adapter':
            g = torch.Generator().manual_seed(7)
            extra = {}
            for i in range(cfg['n_layer']):
                k = 'h.%d.attn.c_attn.weight' % i
                extra[k] = [(torch.randn(cfg['width'], imp['rank'], generator=g) / math.sqrt(imp['rank'])).requires_grad_(),
                            torch.zeros(imp['rank'], 3 * cfg['width'], requires_grad=True)]
            free = [t for ab in extra.values() for t in ab]
            nfree = sum(t.numel() for t in free)
        else:
            if imp['train'] == 'last2':
                pat = r'^(h\.(%d|%d)\.|ln_f\.)' % (cfg['n_layer'] - 2, cfg['n_layer'] - 1)
            else:
                pat = imp['train']
            free = [v.requires_grad_() for k, v in P.items() if re.search(pat, k)]
            nfree = sum(t.numel() for t in free)
        opt = torch.optim.Adam(free, lr=lr)
        loads = imp.get('loads', ('pairs', 'repeat', 'place'))
        per = 6 // len(loads)
        done_steps, reached, gain = 0, '', None
        prev = [t.detach().clone() for t in free] if imp.get('match') else None
        for s in range(n_steps):
            rng = np.random.default_rng(100000 + s)
            if imp.get('text'):
                loss = text_loss(P, cfg, text_windows(imp['text'], 'train', TEXT_BATCH, rng), extra=extra)
            elif imp.get('match'):
                loss = sum(rule_loss(P, cfg, *batch(load, k, 3, rng), extra=extra) for k in ('pairs', 'place')) / 2
            else:
                loss = sum(rule_loss(P, cfg, *batch(load, k, per, rng), extra=extra) for k in loads) / len(loads)
            opt.zero_grad()
            loss.backward()
            opt.step()
            done_steps = s + 1
            if imp.get('match'):
                gain = mbase - match_score(P, cfg, mv)
                if gain >= MATCH_GAIN:
                    # the target was crossed during this step: go back along the step to the point where the gain
                    # is the target (six halvings), so that every part is compared at the same gain
                    cur = [t.detach().clone() for t in free]
                    lo, hi = 0.0, 1.0
                    for _ in range(6):
                        mid = (lo + hi) / 2
                        with torch.no_grad():
                            for t, a, b in zip(free, prev, cur):
                                t.copy_(a + mid * (b - a))
                        if mbase - match_score(P, cfg, mv) >= MATCH_GAIN:
                            hi = mid
                        else:
                            lo = mid
                    with torch.no_grad():
                        for t, a, b in zip(free, prev, cur):
                            t.copy_(a + hi * (b - a))
                    gain = mbase - match_score(P, cfg, mv)
                    done_steps, reached = round(s + hi, 3), 'yes'
                    del cur
                    break
                prev = [t.detach().clone() for t in free]
        if imp.get('match') and not reached:
            reached = 'no'
        del prev
        with torch.no_grad():
            if extra is not None:
                for k, (a, b) in extra.items():
                    P[k] = P[k] + a @ b
            P = collections.OrderedDict((k, v.detach()) for k, v in P.items())
            after = {k: float(rule_loss(P, cfg, *ev[k])) / math.log(2) for k in ev}
            tafter = {k: float(text_loss(P, cfg, tev[k])) / math.log(2) for k in tev} if name.startswith(V3) else {}
            ref1 = F.log_softmax(forward(P, ref, cfg), -1)
            shift = float((ref0.exp() * (ref0 - ref1)).sum(-1).mean()) / math.log(2)
            rd = readings(P0, P, cfg)
        ra = nearest_root(P, roots)
        row = dict(base, impact=name, weights_free=nfree, steps=done_steps, lr=lr, reached=reached, gain=gain, ref_shift_bits=shift, seconds=round(time.time() - t1, 1),
                   when=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), root_before=rb[0], root_before_deg=rb[1],
                   root_after=ra[0], root_after_deg=ra[1], root_next_deg=ra[2], **rd)
        for k in ev:
            row[k + '_before'], row[k + '_after'] = before[k], after[k]
        for k in tafter:
            row[k + '_before'], row[k + '_after'] = tbefore[k], tafter[k]
        rows.append(row)
        log('  %-16s free %10d  pairs %.2f>%.2f repeat %.2f>%.2f place %.2f>%.2f  ref %.4f  all %.4f deg  rank %s  %.0f s%s%s' % (
            name, nfree, before['pairs'], after['pairs'], before['repeat'], after['repeat'], before['place'], after['place'],
            shift, rd['deg_all'], None if rd['rank_med'] is None else round(rd['rank_med'], 1), time.time() - t1,
            '' if gain is None else '  steps %s gain %.3f %s' % (done_steps, gain, reached),
            '' if not tafter else '  themes ' + ' '.join('%s %+.2f' % (k[:4], tafter[k] - tbefore[k]) for k in tafter)))
        if save:
            os.makedirs(save, exist_ok=True)
            wp.save_safetensors(os.path.join(save, re.sub(r'[^A-Za-z0-9_-]+', '_', name) + '.safetensors'),
                                {k: v.numpy() for k, v in P.items()}, {'impact': name, 'of': base['repo']})
        del P, free, opt
    log('%s: %d impacts in %.0f s' % (base['repo'], len(rows), time.time() - t0))
    return rows


def write_rows(path, rows):
    for r in rows:
        r.setdefault('code', wp.CODE)
    wp.append_rows(path, COLS, rows)


def main(argv):
    opt = lambda k, d=None: (argv[argv.index(k) + 1] if k in argv else d)
    log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    torch.manual_seed(0)
    out = opt('--out', 'records/parts/impacts.csv')
    done = set()
    if os.path.exists(out):
        done = set(r['repo'] for r in csv.DictReader(open(out, newline='')))
    roots = load_roots(opt('--roots'), log)
    log('roots: %s' % ' '.join(roots))
    t0, budget = time.time(), float(opt('--max-seconds', '0')) or None
    deadline = float(opt('--deadline', '0')) or None        # clock time after which no further model may be started
    took = [float(opt('--est', '0'))]                       # seconds a model is expected to take, then the times measured
    ids = [x for x in (opt('--ids') or '').split(',') if x]
    only = set(opt('--impacts').split(',')) if opt('--impacts') else None
    if opt('--prefix'):
        only = set(k for k in IMPACTS if k.startswith(tuple(opt('--prefix').split(','))))
    if only is not None and (not only or not (only <= set(IMPACTS))):
        # an empty or unknown selection is a mistake in the request; it must never fall back to running everything
        log('the request selects no known impact (%s); known: %s' % (', '.join(sorted(only - set(IMPACTS))) or 'nothing matched', ', '.join(IMPACTS)))
        return 2
    left = []
    for n, rid in enumerate(ids):
        if (os.path.basename(rid) if os.path.exists(rid) else rid) in done:      # rows name a local file by its file name
            continue
        # a model is started only if the slowest model so far, plus a quarter, still fits before the deadline
        if (budget and time.time() - t0 > budget) or (deadline and time.time() + 1.25 * max(took) > deadline):
            left.append(rid)
            continue
        t1 = time.time()
        try:
            rows = run_model({'path': rid} if os.path.exists(rid) else {'repo': rid}, roots, save=opt('--save'), log=log, impacts=only)
        except Exception as ex:
            rows = [dict(repo=rid, impact='', note=('%s: %s' % (type(ex).__name__, ex))[:200], src='internal')]
            log('%s failed: %s' % (rid, rows[0]['note']))
        took.append(time.time() - t1)
        write_rows(out, rows)
    if left:
        log('left for the next round: %d (%s)' % (len(left), ', '.join(left)))
    return 3 if left else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
