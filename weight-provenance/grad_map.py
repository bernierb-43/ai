#!/usr/bin/env python3
# grad_map.py - where does each text load push the weights before any optimizer reshapes the push? src: internal.
# One backward pass per theme, no training. For each theme: the share of the squared gradient that falls in each
# part and in each layer, and the cosine between the gradients of two themes (block matrices).
# Why it exists: the training test uses the Adam optimizer, which moves every weight by about the same amount in
# its first steps, whatever the size of its gradient. The CHANGE of the weights after a short Adam run is therefore
# spread almost evenly over the layers and cannot show which areas a load pushes hardest. The raw gradient can.
#   python grad_map.py <gpt2.safetensors>
# Brigid Bernier and Claude (Anthropic), December 2026
import collections, os, re, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import impacts as im
import dose_check as dc

PARTS = [('token table', r'^wte\.weight$'), ('position table', r'^wpe\.weight$'), ('attention', r'^h\.\d+\.attn\.c_(attn|proj)\.weight$'),
         ('MLP', r'^h\.\d+\.mlp\.c_(fc|proj)\.weight$'), ('LayerNorm', im.GROUPS['norms'])]


def grad(P0, cfg, theme, seed0, batches=2):
    """Gradient of the theme's text loss over `batches` draws of 8 training windows. Shares by part and by layer."""
    L = cfg['n_layer']
    P = collections.OrderedDict((k, v.clone().requires_grad_()) for k, v in P0.items())
    loss = sum(im.text_loss(P, cfg, im.text_windows(theme, 'train', im.TEXT_BATCH, np.random.default_rng(seed0 + s))) for s in range(batches)) / batches
    loss.backward()
    g = {k: v.grad.reshape(-1).double() for k, v in P.items()}
    sq = {k: float(torch.dot(x, x)) for k, x in g.items()}
    tot = sum(sq.values())
    part = {n: sum(sq[k] for k in sq if re.search(p, k)) / tot for n, p in PARTS}
    lay = np.zeros(L)
    for k in sq:
        m = re.match(r'h\.(\d+)\.', k)
        if m and re.search(dc.BLK, k):
            lay[int(m.group(1))] += sq[k]
    sub = {k: (x[::17] if x.numel() > 100000 else x).float().clone() for k, x in g.items()}
    return dict(part=part, lay=lay / lay.sum(), sub=sub)


def main(path):
    torch.manual_seed(0)
    P0, cfg = dc.load(path)
    tot_w = sum(v.numel() for v in P0.values())
    nw = {n: sum(v.numel() for k, v in P0.items() if re.search(p, k)) for n, p in PARTS}
    print('share of the weights in each part, percent: ' + ' | '.join('%s %.1f' % (n, 100 * nw[n] / tot_w) for n, _ in PARTS))
    G = collections.OrderedDict()
    t0 = time.time()
    for th in im.THEMES:
        G[th] = grad(P0, cfg, th, 100000)
        if th in ('time', 'persona'):
            G[th + "'"] = grad(P0, cfg, th, 200000)          # another draw of windows: the luck of the draw
    print('gradients done in %.0f s (16 windows of %d tokens each)' % (time.time() - t0, im.T))
    print('\nshare of the squared gradient in each part, percent')
    print('   %-10s' % '' + ''.join('%16s' % n for n, _ in PARTS))
    for th, g in G.items():
        print('   %-10s' % th + ''.join('%16.1f' % (100 * g['part'][n]) for n, _ in PARTS))
    print('\nshare of the squared gradient of the block matrices in each layer, percent (layer 0 first)')
    for th, g in G.items():
        print('   %-10s' % th + ' '.join('%3.0f' % (100 * x) for x in g['lay']))
    labs = list(G)
    print('\ncosine between raw gradients of the block matrices')
    print('   %-10s' % '' + ''.join('%10s' % x for x in labs))
    for a in labs:
        print('   %-10s' % a + ''.join('%10.2f' % dc.cos(G[a]['sub'], G[b]['sub'], dc.BLK) for b in labs))
    prof = np.array([G[t]['lay'] for t in im.THEMES])
    c = np.corrcoef(prof)[np.triu_indices(len(im.THEMES), 1)]
    print('\nlayer profiles of the %d themes: correlation between themes %.3f to %.3f' % (len(im.THEMES), c.min(), c.max()))


if __name__ == '__main__':
    main(sys.argv[1])
