#!/usr/bin/env python3
# tune_v3.py - how the settings of the version-3 training test were chosen. src: internal.
# Run on GPT-2 small only. The settings are then frozen and applied unchanged to every other model, so the other
# models are a test of the settings, not a part of choosing them.
#   python tune_v3.py text  <gpt2.safetensors>     which rate and step count make a text load improve its own held-out text
#   python tune_v3.py match <gpt2.safetensors>     which rate brings each part to a 1-bit gain in about 6 to 12 steps
# Brigid Bernier and Claude (Anthropic), December 2026
import collections, json, math, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weightprov as wp
import impacts as im

T = im.T
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def load(path):
    mdl, info, hubcfg = wp.open_model({'path': path}, mode='file', cache='/tmp/wp_tune', log=lambda *a: None)
    L0 = wp.Loaded(mdl, path, hubcfg, info)
    lay = wp.gpt2_layout(L0.t, hubcfg)
    cfg = dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=1e-5, scale_by_layer=False, act='tanh')
    return im.to_torch(L0), cfg


def windows(ids, n=None, rng=None):
    if n is None:
        return torch.tensor([ids[i:i + T] for i in range(0, len(ids) - T + 1, T)])
    st = rng.integers(0, len(ids) - T, n)
    return torch.tensor([ids[i:i + T] for i in st])


def bits(P, cfg, ids):
    with torch.no_grad():
        return float(im.text_loss(P, cfg, ids)) / math.log(2)


def text(path, texts, themes, rates, steps=16, batch=8, every=4):
    P0, cfg = load(path)
    ev = {k: windows(texts[k]['eval']) for k in texts}
    before = {k: bits(P0, cfg, ev[k]) for k in ev}
    log('held-out bits per token before:', {k: round(v, 3) for k, v in before.items()}, '| windows', {k: len(v) for k, v in ev.items()})
    ref = torch.tensor([im.REF])
    with torch.no_grad():
        ref0 = F.log_softmax(im.forward(P0, ref, cfg), -1)
    out = []
    for th in themes:
        for lr in rates:
            P = collections.OrderedDict((k, v.clone().requires_grad_()) for k, v in P0.items())
            opt = torch.optim.Adam(list(P.values()), lr=lr)
            row = dict(theme=th, lr=lr, batch=batch)
            for s in range(steps):
                loss = im.text_loss(P, cfg, windows(texts[th]['train'], batch, np.random.default_rng(100000 + s)))
                opt.zero_grad(); loss.backward(); opt.step()
                if (s + 1) % every == 0:
                    Pd = {k: v.detach() for k, v in P.items()}
                    now = {k: bits(Pd, cfg, ev[k]) for k in ev}
                    with torch.no_grad():
                        ref1 = F.log_softmax(im.forward(Pd, ref, cfg), -1)
                        shift = float((ref0.exp() * (ref0 - ref1)).sum(-1).mean()) / math.log(2)
                    row['step%d' % (s + 1)] = dict(own=round(now[th] - before[th], 3), others={k: round(now[k] - before[k], 3) for k in ev if k != th}, shift=round(shift, 4))
                    log('  %-8s lr %.0e step %2d: own held-out %+.3f | others %s | ordinary text moved %.4f' % (
                        th, lr, s + 1, now[th] - before[th], ' '.join('%s %+.3f' % (k, now[k] - before[k]) for k in ev if k != th), shift))
            out.append(row)
            del P, opt
    return out


def match(path, table, cap=24, target=1.0):
    P0, cfg = load(path)
    load_ = im.make_load()
    mv = {k: im.batch(load_, k, 8, np.random.default_rng(950 + i)) for i, k in enumerate(('pairs', 'place'))}

    def score(P):
        with torch.no_grad():
            return sum(float(im.rule_loss(P, cfg, *mv[k])) for k in mv) / len(mv) / math.log(2)
    base = score(P0)
    log('matching score before (bits, pairs and place averaged): %.3f' % base)
    for name, lr in table:
        pat = im.IMPACTS[name]['train'] if name in im.IMPACTS else name
        if pat == 'last2':
            pat = r'^(h\.(%d|%d)\.|ln_f\.)' % (cfg['n_layer'] - 2, cfg['n_layer'] - 1)
        P = collections.OrderedDict((k, v.clone()) for k, v in P0.items())
        free = [v.requires_grad_() for k, v in P.items() if re.search(pat, k)]
        opt = torch.optim.Adam(free, lr=lr)
        t0, gains = time.time(), []
        for s in range(cap):
            rng = np.random.default_rng(100000 + s)
            loss = sum(im.rule_loss(P, cfg, *im.batch(load_, k, 3, rng)) for k in ('pairs', 'place')) / 2
            opt.zero_grad(); loss.backward(); opt.step()
            gains.append(base - score({k: v.detach() for k, v in P.items()}))
            if gains[-1] >= target:
                break
        log('  %-10s lr %g: gain by step %s%s  (%.0f s)' % (name, lr, ' '.join('%.2f' % g for g in gains), '' if gains[-1] >= target else '  NOT reached', time.time() - t0))
        del P, free, opt


if __name__ == '__main__':
    what, path = sys.argv[1], sys.argv[2]
    torch.manual_seed(0)
    if what == 'text':
        texts = json.load(open(os.path.join(HERE, 'loads_text_v3.json')))
        texts = {k: v for k, v in texts.items() if isinstance(v, dict)}
        themes = sys.argv[3].split(',') if len(sys.argv) > 3 else ['time', 'persona']
        rates = [float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [1e-5, 3e-5, 1e-4]
        text(path, texts, themes, rates)
    else:
        tab = [(k, v) for k, v in im.MATCH_LR.items()]
        if len(sys.argv) > 3:
            tab = [(a.split('=')[0], float(a.split('=')[1])) for a in sys.argv[3].split(',')]
        match(path, tab)
