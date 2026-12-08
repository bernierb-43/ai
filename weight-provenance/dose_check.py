#!/usr/bin/env python3
# dose_check.py - does a longer run change WHERE the change lands, or only lengthen it? src: internal.
# One model (GPT-2 small, a local file), the frozen version-3 text settings (impacts.TEXT_LR, TEXT_BATCH):
#   A  one theme trained for 48 steps, read at 12, 24 and 48 steps
#   B  the same theme (and one other) for 12 steps with another draw of training windows: the luck of the draw
#   C  every other theme for 12 steps
# For each pair of runs: the cosine between the two changes of the block matrices (1 = the same change,
# 0 = unrelated changes), and the share of the change that falls in each layer.
# A theme is told apart in the weights only if two themes are less alike than two draws of one theme.
#   python dose_check.py <gpt2.safetensors> [theme]
# Brigid Bernier and Claude (Anthropic), December 2026
import collections, math, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weightprov as wp
import impacts as im

BLK = r'^h\.\d+\.(attn\.c_attn|attn\.c_proj|mlp\.c_fc|mlp\.c_proj)\.weight$'
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def load(path):
    mdl, info, hubcfg = wp.open_model({'path': path}, mode='file', cache='/tmp/wp_dose', log=lambda *a: None)
    L0 = wp.Loaded(mdl, path, hubcfg, info)
    lay = wp.gpt2_layout(L0.t, hubcfg)
    cfg = dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=1e-5, scale_by_layer=False, act='tanh')
    return im.to_torch(L0), cfg


def sub(P0, P):
    """The change of every tensor, every 17th weight of the large ones (17 does not divide the matrix sides)."""
    out = {}
    for k in P0:
        d = (P[k].detach() - P0[k]).reshape(-1)
        out[k] = (d[::17] if d.numel() > 100000 else d).clone()
    return out


def cos(a, b, pat=None):
    num = na = nb = 0.0
    for k in a:
        if pat and not re.search(pat, k):
            continue
        x, y = a[k].double(), b[k].double()
        num += float(torch.dot(x, y))
        na += float(torch.dot(x, x))
        nb += float(torch.dot(y, y))
    return num / math.sqrt(na * nb) if na > 0 and nb > 0 else float('nan')


def layer_share(a, L):
    v = np.zeros(L)
    for k in a:
        m = re.match(r'h\.(\d+)\.', k)
        if m and re.search(BLK, k):
            x = a[k].double()
            v[int(m.group(1))] += float(torch.dot(x, x))
    return v / v.sum()


def run(P0, cfg, theme, steps, seed0, snaps, ev, before, ref, ref0):
    P = collections.OrderedDict((k, v.clone().requires_grad_()) for k, v in P0.items())
    opt = torch.optim.Adam(list(P.values()), lr=im.TEXT_LR)
    out = {}
    for s in range(steps):
        rng = np.random.default_rng(seed0 + s)
        loss = im.text_loss(P, cfg, im.text_windows(theme, 'train', im.TEXT_BATCH, rng))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s + 1 in snaps:
            Pd = {k: v.detach() for k, v in P.items()}
            with torch.no_grad():
                now = {k: float(im.text_loss(Pd, cfg, ev[k])) / math.log(2) for k in ev}
                ref1 = F.log_softmax(im.forward(Pd, ref, cfg), -1)
                shift = float((ref0.exp() * (ref0 - ref1)).sum(-1).mean()) / math.log(2)
                rd = im.readings(P0, Pd, cfg)
            out[s + 1] = dict(d=sub(P0, P), gain={k: now[k] - before[k] for k in ev}, shift=shift, deg=rd['deg_all'], rank=rd.get('rank_med'))
    del P, opt
    return out


def main(path, theme='time'):
    torch.manual_seed(0)
    P0, cfg = load(path)
    L = cfg['n_layer']
    ev = {k: im.text_windows(k, 'eval') for k in im.THEMES}
    ref = torch.tensor([im.REF])
    with torch.no_grad():
        before = {k: float(im.text_loss(P0, cfg, ev[k])) / math.log(2) for k in ev}
        ref0 = F.log_softmax(im.forward(P0, ref, cfg), -1)
    args = (ev, before, ref, ref0)
    log('settings: rate %g, %d windows of %d tokens per step; training text %d tokens per theme' % (
        im.TEXT_LR, im.TEXT_BATCH, im.T, len(im.TEXTS[theme]['train'])))

    A = run(P0, cfg, theme, 48, 100000, (12, 24, 48), *args)
    log('A. trained on %s, one run read at three lengths' % theme)
    for n in (12, 24, 48):
        r = A[n]
        log('   %2d steps: own held-out %+.2f | others %s | ordinary text moved %.3f | whole model turned %.4f deg | '
            'same change as at 12 steps: blocks %.2f, everything %.2f | layer profile r %.3f' % (
                n, r['gain'][theme], ' '.join('%s %+.2f' % (k[:5], r['gain'][k]) for k in ev if k != theme), r['shift'], r['deg'],
                cos(A[12]['d'], r['d'], BLK), cos(A[12]['d'], r['d']), np.corrcoef(layer_share(A[12]['d'], L), layer_share(r['d'], L))[0, 1]))
        log('      tokens seen so far: %d (the training text is %d tokens)' % (n * im.TEXT_BATCH * im.T, len(im.TEXTS[theme]['train'])))

    runs = collections.OrderedDict()
    runs[theme] = A[12]
    runs[theme + "'"] = run(P0, cfg, theme, 12, 200000, (12,), *args)[12]
    other = [t for t in im.THEMES if t != theme]
    second = 'persona' if theme != 'persona' else 'time'
    for t in other:
        runs[t] = run(P0, cfg, t, 12, 100000, (12,), *args)[12]
        log('   ran %s: own held-out %+.2f' % (t, runs[t]['gain'][t]))
        if t == second:
            runs[t + "'"] = run(P0, cfg, t, 12, 200000, (12,), *args)[12]
    labs = list(runs)
    log("B and C. cosine between the changes of the block matrices after 12 steps (a mark ' is another draw of windows)")
    log('   %-10s' % '' + ''.join('%10s' % x for x in labs))
    for a in labs:
        log('   %-10s' % a + ''.join('%10.2f' % cos(runs[a]['d'], runs[b]['d'], BLK) for b in labs))
    for name, pat in (('attention matrices', r'^h\.\d+\.attn\.c_(attn|proj)\.weight$'), ('MLP matrices', r'^h\.\d+\.mlp\.c_(fc|proj)\.weight$'),
                      ('position table', r'^wpe\.weight$'), ('token table', r'^wte\.weight$'), ('LayerNorm', im.GROUPS['norms'])):
        within = [cos(runs[t]['d'], runs[t + "'"]['d'], pat) for t in (theme, second)]
        between = [cos(runs[a]['d'], runs[b]['d'], pat) for i, a in enumerate(labs) for b in labs[i + 1:] if a.rstrip("'") != b.rstrip("'")]
        log('   %-18s same theme, two draws: %s | different themes: %.2f to %.2f (median %.2f)' % (
            name, ' and '.join('%.2f' % w for w in within), min(between), max(between), float(np.median(between))))
    log('share of the block change in each layer after 12 steps, percent (layer 0 first)')
    for a in labs:
        log('   %-10s' % a + ' '.join('%3.0f' % (100 * x) for x in layer_share(runs[a]['d'], L)))
    log('   %-10s' % ('%s 48' % theme) + ' '.join('%3.0f' % (100 * x) for x in layer_share(A[48]['d'], L)))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'time')
