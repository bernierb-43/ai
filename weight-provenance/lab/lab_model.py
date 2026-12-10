#!/usr/bin/env python3
"""Reference implementation of the llama2.c models used by the Weight Petrography lab (E3), and the fine-tuned copy
that gives the lab's "most changed" selection. Brigid Bernier and Claude (Anthropic), Dec 2026. src: internal.

Models: karpathy/tinyllamas stories260K and stories15M (MIT). Format and forward pass follow karpathy/llama2.c run.c.
This file is the ground truth the page's JavaScript is checked against: same weights (rounded as the page stores
them), same prompt, same greedy tokens.
"""
import json, math, os, struct, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, '..', 'records', 'lab')

ORDER = ['tok', 'rms_att', 'wq', 'wk', 'wv', 'wo', 'rms_ffn', 'w1', 'w2', 'w3', 'rms_final']


def read_model(path):
    raw = open(path, 'rb').read()
    dim, hidden, L, H, KV, V, T = struct.unpack('7i', raw[:28])
    shared = V > 0; V = abs(V); hs = dim // H; kvd = KV * hs
    shapes = dict(tok=(V, dim), rms_att=(L, dim), wq=(L, dim, dim), wk=(L, kvd, dim), wv=(L, kvd, dim), wo=(L, dim, dim),
                  rms_ffn=(L, dim), w1=(L, hidden, dim), w2=(L, dim, hidden), w3=(L, hidden, dim), rms_final=(dim,))
    f = np.frombuffer(raw, dtype=np.float32, offset=28); o = 0; W = {}
    for k in ORDER:
        n = int(np.prod(shapes[k])); W[k] = f[o:o + n].reshape(shapes[k]).copy(); o += n
    o += T * hs                                                     # freq_cis_real, freq_cis_imag (unused)
    W['wcls'] = W['tok'] if shared else f[o:o + V * dim].reshape(V, dim).copy()
    cfg = dict(dim=dim, hidden=hidden, layers=L, heads=H, kv_heads=KV, vocab=V, seq_len=T, shared=shared)
    return cfg, W


def read_tokenizer(path, V):
    raw = open(path, 'rb').read(); o = 4; toks, scores = [], []
    for _ in range(V):
        s, n = struct.unpack('fi', raw[o:o + 8]); o += 8; toks.append(raw[o:o + n]); o += n; scores.append(s)
    return toks, scores


def encode(text, toks, scores, bos=True):
    idx = {t: i for i, t in enumerate(toks)}; ids = []
    if text: ids.append(idx[b' '])                                 # llama's dummy prefix
    for ch in text:
        b = ch.encode('utf-8')
        if b in idx: ids.append(idx[b])
        else: ids += [x + 3 for x in b]                           # byte fallback
    while True:
        best, bi = -1e10, -1
        for i in range(len(ids) - 1):
            j = idx.get(toks[ids[i]] + toks[ids[i + 1]])
            if j is not None and scores[j] > best: best, bi = scores[j], i
        if bi < 0: break
        ids[bi:bi + 2] = [idx[toks[ids[bi]] + toks[ids[bi + 1]]]]
    return ([1] if bos else []) + ids


def decode(prev, tok, toks):
    s = toks[tok]
    if prev == 1 and s.startswith(b' '): s = s[1:]
    if s.startswith(b'<0x') and s.endswith(b'>') and len(s) == 6: s = bytes([int(s[3:5], 16)])
    return s


def rmsnorm(x, w):
    return x * w / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)


def forward_seq(cfg, W, ids):
    """Logits for every position of ids (float64), exactly the per-token recurrence of run.c."""
    dim, L, H, KV = cfg['dim'], cfg['layers'], cfg['heads'], cfg['kv_heads']; hs = dim // H; rep = H // KV
    n = len(ids); x = W['tok'][ids].astype(np.float64)
    pos = np.arange(n)[:, None]; i = np.arange(0, hs, 2); fr = 1.0 / (10000.0 ** (i / hs)); ang = pos * fr
    cos, sin = np.cos(ang), np.sin(ang)
    def rope(z, nh):
        z = z.reshape(n, nh, hs).copy(); a, b = z[..., 0::2].copy(), z[..., 1::2].copy()
        z[..., 0::2] = a * cos[:, None] - b * sin[:, None]; z[..., 1::2] = a * sin[:, None] + b * cos[:, None]; return z
    mask = np.triu(np.full((n, n), -np.inf), 1)
    for l in range(L):
        xb = rmsnorm(x, W['rms_att'][l]); q = rope(xb @ W['wq'][l].T, H); k = rope(xb @ W['wk'][l].T, KV); v = (xb @ W['wv'][l].T).reshape(n, KV, hs)
        out = np.zeros((n, H, hs))
        for h in range(H):
            s = q[:, h] @ k[:, h // rep].T / math.sqrt(hs) + mask; s = np.exp(s - s.max(1, keepdims=True)); s /= s.sum(1, keepdims=True)
            out[:, h] = s @ v[:, h // rep]
        x = x + out.reshape(n, dim) @ W['wo'][l].T
        xb = rmsnorm(x, W['rms_ffn'][l]); a = xb @ W['w1'][l].T; g = xb @ W['w3'][l].T
        x = x + ((a / (1 + np.exp(-a))) * g) @ W['w2'][l].T
    return rmsnorm(x, W['rms_final']) @ W['wcls'].T


def greedy(cfg, W, ids, n_new):
    ids = list(ids)
    for _ in range(n_new):
        ids.append(int(forward_seq(cfg, W, ids)[-1].argmax()))
    return ids


def as_page(W, half):
    """Round the weights the way the page stores them."""
    return {k: (v.astype(np.float16).astype(np.float32) if half else v) for k, v in W.items()}


# ---- the fine-tuned copy (torch), for the lab's "most changed" selection -------------------------------------
LICENCES = ['Apache-2.0', 'Artistic', 'BSD', 'CC0-1.0', 'GFDL-1.2', 'GFDL-1.3', 'GPL-1', 'GPL-2', 'GPL-3', 'LGPL-2',
            'LGPL-2.1', 'LGPL-3', 'MPL-1.1', 'MPL-2.0']


def licence_ids(toks, scores, folder='/usr/share/common-licenses'):
    ids = []
    for name in LICENCES:
        for line in open(os.path.join(folder, name), encoding='utf-8', errors='replace').read().split('\n'):
            if line.strip(): ids += encode(line.strip(), toks, scores, bos=False)
    return np.array(ids, np.int64)


def finetune(cfg, W, data, steps=100, lr=1e-4, batch=8, window=64, seed=5):
    import torch
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    P = {k: torch.nn.Parameter(torch.tensor(v, dtype=torch.float32)) for k, v in W.items() if k != 'wcls'}
    dim, L, H, KV = cfg['dim'], cfg['layers'], cfg['heads'], cfg['kv_heads']; hs = dim // H; rep = H // KV
    i = torch.arange(0, hs, 2, dtype=torch.float32); fr = 1.0 / (10000.0 ** (i / hs)); ang = torch.arange(window)[:, None] * fr
    cos, sin = torch.cos(ang), torch.sin(ang)
    def rms(x, w): return x * w / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)
    def rope(z, nh):
        B, n = z.shape[:2]; z = z.view(B, n, nh, hs); a, b = z[..., 0::2], z[..., 1::2]
        c, s = cos[:n, None], sin[:n, None]
        return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
    def fwd(ids):
        B, n = ids.shape; x = P['tok'][ids]
        mask = torch.triu(torch.full((n, n), float('-inf')), 1)
        for l in range(L):
            xb = rms(x, P['rms_att'][l]); q = rope(xb @ P['wq'][l].T, H); k = rope(xb @ P['wk'][l].T, KV); v = (xb @ P['wv'][l].T).view(B, n, KV, hs)
            k = k.repeat_interleave(rep, 2); v = v.repeat_interleave(rep, 2)
            s = torch.einsum('bqhd,bkhd->bhqk', q, k) / math.sqrt(hs) + mask
            o = torch.einsum('bhqk,bkhd->bqhd', s.softmax(-1), v).reshape(B, n, dim)
            x = x + o @ P['wo'][l].T
            xb = rms(x, P['rms_ffn'][l]); x = x + (torch.nn.functional.silu(xb @ P['w1'][l].T) * (xb @ P['w3'][l].T)) @ P['w2'][l].T
        return rms(x, P['rms_final']) @ P['tok'].T
    opt = torch.optim.AdamW(list(P.values()), lr=lr, weight_decay=0.0); data = torch.tensor(data); losses = []
    for step in range(steps):
        st = torch.randint(0, len(data) - window - 1, (batch,), generator=g)
        xb = torch.stack([data[s:s + window] for s in st]); yb = torch.stack([data[s + 1:s + window + 1] for s in st])
        loss = torch.nn.functional.cross_entropy(fwd(xb).flatten(0, 1), yb.flatten())
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
    out = {k: p.detach().numpy().astype(np.float32) for k, p in P.items()}; out['wcls'] = out['tok']
    return out, losses


def angle(A, B, keys=None):
    keys = keys or [k for k in ORDER]
    ab = sum(float((A[k].astype(np.float64) * B[k]).sum()) for k in keys)
    aa = sum(float((A[k].astype(np.float64) ** 2).sum()) for k in keys); bb = sum(float((B[k].astype(np.float64) ** 2).sum()) for k in keys)
    return math.degrees(math.acos(min(1.0, ab / math.sqrt(aa * bb))))


def write_page(W, path, half):
    """One binary file in ORDER, little-endian float16 or float32, plus its index."""
    dt = np.float16 if half else np.float32; idx = []; o = 0
    with open(path, 'wb') as f:
        for k in ORDER:
            a = np.ascontiguousarray(W[k].astype(dt)); f.write(a.tobytes()); idx.append(dict(name=k, shape=list(a.shape), offset=o)); o += a.nbytes
    return dict(file=os.path.basename(path), dtype='f16' if half else 'f32', tensors=idx, bytes=o)
