#!/usr/bin/env python3
"""Weight-edit sweeps for the E3 lab, outside the browser. Brigid Bernier and Claude (Anthropic), Dec 2026. src: internal.

Same models, rules and edits as the Weight Petrography lab (stories260K, stories15M; MIT), with two things the page
does not have yet:

1. A free-running measure beside the teacher-forced one.
   teacher-forced (tf): theta_t = Bhattacharyya angle between p_orig(.|x<t) and p_edit(.|x<t) along the ORIGINAL story x.
   free-running (fr):   each model continues from its own tokens. Reported as the greedy split token, and as a
                        per-token KL estimate from K sampled stories:  KL(o||e) ~ mean_s~o [log p_o(s) - log p_e(s)] / len(s)
2. Two selection frames for repeated edits.
   locked (Lagrangian): the mask is chosen once, on the original weights, and the same cells are edited every repeat.
   live   (Eulerian):   the mask is chosen again on the current weights before each repeat (what the page does now).

Usage (one line per run; writes one JSON line per configuration):
  python3 weight-provenance/lab/sweep.py --model stories260K --tensor wq --layers all --rule rows --share 5 --op zero --repeat 3 --select both
  python3 weight-provenance/lab/sweep.py --grid weight-provenance/lab/grid_example.json
Results go to weight-provenance/records/lab/sweeps/<name>.jsonl
"""
import argparse, json, math, os, sys, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab_model as lm

REC = os.path.join(lm.HERE, '..', 'records', 'lab')
TOK = {'stories260K': 'tok512.bin', 'stories15M': 'tokenizer.bin'}
HALF = {'stories260K': False, 'stories15M': True}


# ---- a key/value-cached step, the same recurrence as run.c and the page (float64 activations)
class Runner:
    def __init__(self, cfg, W):
        self.c, self.W = cfg, W
        d, L, H, KV, T = cfg['dim'], cfg['layers'], cfg['heads'], cfg['kv_heads'], cfg['seq_len']
        self.hs = d // H; self.kvd = KV * self.hs; self.rep = H // KV
        self.kc = np.zeros((L, T, self.kvd)); self.vc = np.zeros((L, T, self.kvd))
        i = np.arange(0, d, 2); hd = i % self.hs; self.fr = 1.0 / (10000.0 ** (hd / self.hs)); self.rotk = i < self.kvd

    def step(self, tok, pos):
        c, W = self.c, self.W; d, L, H = c['dim'], c['layers'], c['heads']; hs = self.hs
        x = W['tok'][tok].astype(np.float64)
        a = pos * self.fr; co, si = np.cos(a), np.sin(a)
        for l in range(L):
            xb = lm.rmsnorm(x, W['rms_att'][l])
            q = W['wq'][l] @ xb; k = W['wk'][l] @ xb; v = W['wv'][l] @ xb
            q0, q1 = q[0::2].copy(), q[1::2].copy(); q[0::2] = q0 * co - q1 * si; q[1::2] = q0 * si + q1 * co
            nk = self.kvd // 2; k0, k1 = k[0::2].copy(), k[1::2].copy(); k[0::2] = k0 * co[:nk] - k1 * si[:nk]; k[1::2] = k0 * si[:nk] + k1 * co[:nk]
            self.kc[l, pos] = k; self.vc[l, pos] = v
            out = np.empty(d)
            for h in range(H):
                ho = (h // self.rep) * hs
                s = self.kc[l, :pos + 1, ho:ho + hs] @ q[h * hs:(h + 1) * hs] / math.sqrt(hs)
                s = np.exp(s - s.max()); s /= s.sum()
                out[h * hs:(h + 1) * hs] = s @ self.vc[l, :pos + 1, ho:ho + hs]
            x = x + W['wo'][l] @ out
            xb = lm.rmsnorm(x, W['rms_ffn'][l]); g = W['w1'][l] @ xb
            x = x + W['w2'][l] @ ((g / (1 + np.exp(-g))) * (W['w3'][l] @ xb))
        return W['wcls'] @ lm.rmsnorm(x, W['rms_final'])


def softmax(lg):
    p = np.exp(lg - lg.max()); return p / p.sum()


def bhat_deg(p, q):                                  # arccos sum sqrt(pq), written so equal inputs give exactly 0
    dd = ((np.sqrt(p) - np.sqrt(q)) ** 2).sum()
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(dd / 4))))


def greedy(cfg, W, ids, n):
    r = Runner(cfg, W); out = list(ids); dists = []
    for p, t in enumerate(ids): lg = r.step(t, p)
    for _ in range(n):
        pr = softmax(lg); dists.append(pr); t = int(pr.argmax()); out.append(t); lg = r.step(t, len(out) - 1)
    return out, dists


def forced(cfg, W, seq, start):
    """Next-token distributions along a fixed sequence, from position start-1 on."""
    r = Runner(cfg, W); dists = []
    for p in range(len(seq) - 1):
        lg = r.step(seq[p], p)
        if p >= start - 1: dists.append(softmax(lg))
    return dists


def sample(cfg, W, ids, n, temp, rng):
    r = Runner(cfg, W); out = list(ids)
    for p, t in enumerate(ids): lg = r.step(t, p)
    for _ in range(n):
        pr = softmax(lg / temp); t = int(rng.choice(len(pr), p=pr)); out.append(t); lg = r.step(t, len(out) - 1)
    return out


def logp(cfg, W, seq, start):                         # log-probability of seq[start:] under W (temperature 1)
    return float(sum(math.log(max(p[seq[start + i]], 1e-300)) for i, p in enumerate(forced(cfg, W, seq, start))))


# ---- selection rules, as in the page (maskFor in 11_lab.js), on one matrix
def mask(rule, a, share, band=(1.0, 6.0), sign='both', ref=None, ft=None, orig=None):
    a2 = a if a.ndim == 2 else a[None, :]; n = a2.size; frac = share / 100.0
    if rule == 'band':
        lo, hi = band[0] * ref, band[1] * ref; m = (np.abs(a2) >= lo) & (np.abs(a2) <= hi)
        if sign == 'pos': m &= a2 > 0
        if sign == 'neg': m &= a2 < 0
    elif rule in ('rows', 'cols'):
        e = (a2.astype(np.float64) ** 2).sum(1 if rule == 'rows' else 0); keep = max(1, round(frac * e.size))
        on = np.zeros(e.size, bool); on[np.argsort(-e, kind='stable')[:keep]] = True
        m = np.broadcast_to(on[:, None] if rule == 'rows' else on[None, :], a2.shape).copy()
    elif rule == 'pc1':
        u, s, vt = np.linalg.svd(a2.astype(np.float64), full_matrices=False); sc = np.abs(s[0] * np.outer(u[:, 0], vt[0]))
        m = sc >= np.quantile(sc, 1 - frac)
    elif rule == 'small':
        sc = -np.abs(a2); m = sc >= np.quantile(sc, 1 - frac)
    elif rule == 'moved':
        sc = np.abs(ft.reshape(a2.shape).astype(np.float64) - orig.reshape(a2.shape)); m = (sc >= np.quantile(sc, 1 - frac)) & (sc > 0)
    else:
        raise ValueError(rule)
    return m.reshape(a.shape)


def edit(a, m, op, amt, rng, half):
    b = a.copy()
    if op == 'scale': b[m] *= amt
    elif op == 'zero': b[m] = 0
    elif op == 'flip': b[m] = -b[m]
    elif op == 'noise': b[m] += amt * math.sqrt(float((a[m].astype(np.float64) ** 2).mean()) if m.any() else 0.0) * rng.standard_normal(int(m.sum()))
    else: raise ValueError(op)
    return b.astype(np.float16).astype(np.float32) if half else b


def load(name):
    cfg, W = lm.read_model(os.path.join(REC, name + '.bin')); toks, sc = lm.read_tokenizer(os.path.join(REC, TOK[name]), cfg['vocab'])
    W = lm.as_page(W, HALF[name]); W['wcls'] = W['tok']
    ft = None; man = json.load(open(os.path.join(lm.HERE, 'lab.json')))['models'][name]['finetuned']; fp = os.path.join(REC, man['file'])
    if os.path.exists(fp):
        raw = open(fp, 'rb').read(); ft = {}
        for t in man['tensors']:
            n = int(np.prod(t['shape'])); dt = np.float16 if man['dtype'] == 'f16' else np.float32
            ft[t['name']] = np.frombuffer(raw, dtype=dt, count=n, offset=t['offset']).astype(np.float32).reshape(t['shape'])
    return cfg, W, toks, sc, ft


def run(cfg, W0, toks, sc, ft, conf, cache):
    rng = np.random.default_rng(conf.get('seed', 5)); half = HALF[conf['model']]
    prompt = conf.get('prompt', 'Once upon a time'); n = conf.get('new', 48); K = conf.get('samples', 8); temp = conf.get('temp', 1.0)
    ids = lm.encode(prompt, toks, sc)
    if prompt not in cache: cache[prompt] = greedy(cfg, W0, ids, n)
    g0, d0 = cache[prompt]
    k = conf['tensor']; layers = range(cfg['layers']) if conf.get('layers', 'all') == 'all' else [int(x) for x in str(conf['layers']).split(',')]
    per = W0[k].ndim == 3 or (W0[k].ndim == 2 and k.startswith('rms_'))
    out = []
    for frame in (['locked', 'live'] if conf.get('select', 'locked') == 'both' else [conf.get('select', 'locked')]):
        W = {kk: v for kk, v in W0.items()}; W[k] = W0[k].copy()
        idx = list(layers) if per else [None]
        def mats(src): return [src[k][l] if l is not None else src[k] for l in idx]
        ref = [float(np.quantile(np.abs(m), 0.99)) for m in mats(W0)]
        locked = [mask(conf['rule'], m, conf.get('share', 5), tuple(conf.get('band', (1.0, 6.0))), conf.get('sign', 'both'), r,
                       None if ft is None else (ft[k][l] if l is not None else ft[k]), m) for l, m, r in zip(idx, mats(W0), ref)]
        for rep in range(1, conf.get('repeat', 1) + 1):
            for j, l in enumerate(idx):
                cur = W[k][l] if l is not None else W[k]
                m = locked[j] if frame == 'locked' else mask(conf['rule'], cur, conf.get('share', 5), tuple(conf.get('band', (1.0, 6.0))), conf.get('sign', 'both'), ref[j],
                                                              None if ft is None else (ft[k][l] if l is not None else ft[k]), (W0[k][l] if l is not None else W0[k]))
                new = edit(cur, m, conf['op'], conf.get('a', 2.0), rng, half)
                if l is not None: W[k][l] = new
                else: W[k] = new
            if k == 'tok': W['wcls'] = W['tok']
            # readouts
            ab = aa = bb = 0.0; ch = 0
            for kk in lm.ORDER:
                x = W0[kk].astype(np.float64); y = W[kk].astype(np.float64); ab += float((x * y).sum()); aa += float((x * x).sum()); bb += float((y * y).sum()); ch += int((W0[kk] != W[kk]).sum())
            wdeg = math.degrees(math.acos(min(1.0, ab / math.sqrt(aa * bb))))
            g1, _ = greedy(cfg, W, ids, n); tf = forced(cfg, W, g0, len(ids)); th = [bhat_deg(p, q) for p, q in zip(d0, tf)]
            split = next((i for i in range(len(ids), len(g0)) if g0[i] != g1[i]), None)
            kl = []; srng = np.random.default_rng(conf.get('seed', 5) + 1000)   # the same sampled stories for every frame and repeat (paired)
            for s in range(K):
                so = sample(cfg, W0, ids, n, temp, srng); kl.append((logp(cfg, W0, so, len(ids)) - logp(cfg, W, so, len(ids))) / n)
            rec = dict(conf, frame=frame, rep=rep, cells_changed=ch, weight_deg=wdeg,
                       tf_first_deg=th[0], tf_mean_deg=float(np.mean(th)), tf_curve_deg=[round(t, 4) for t in th],
                       deg_per_deg=float(np.mean(th)) / wdeg if wdeg > 0 else None,
                       fr_split_token=None if split is None else split - len(ids) + 1,
                       fr_kl_nats_per_token=float(np.mean(kl)), fr_kl_se=float(np.std(kl, ddof=1) / math.sqrt(K)) if K > 1 else None,
                       story_original=lm_text(g0, len(ids), toks), story_edited=lm_text(g1, len(ids), toks), src='internal')
            out.append(rec)
            print(f"{conf['model']} {k} {conf['rule']} {conf.get('share', 5)}% {conf['op']} {frame} rep{rep}: weight {wdeg:.3f} deg, tf {np.mean(th):.2f} deg, "
                  f"split {rec['fr_split_token']}, KL {rec['fr_kl_nats_per_token']:.4f} nats/token", flush=True)
    return out


def lm_text(ids, start, toks):
    return b''.join(lm.decode(a, b, toks) for a, b in zip(ids[start - 1:-1], ids[start:])).decode('utf-8', 'replace')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grid'); ap.add_argument('--model', default='stories260K'); ap.add_argument('--tensor', default='wq')
    ap.add_argument('--layers', default='all'); ap.add_argument('--rule', default='rows'); ap.add_argument('--share', type=float, default=5)
    ap.add_argument('--op', default='zero'); ap.add_argument('--a', type=float, default=2.0); ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--select', default='locked', choices=['locked', 'live', 'both']); ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--new', type=int, default=48); ap.add_argument('--prompt', default='Once upon a time'); ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    confs = json.load(open(a.grid)) if a.grid else [{k: v for k, v in vars(a).items() if k not in ('grid', 'name')}]
    name = a.name or (os.path.splitext(os.path.basename(a.grid))[0] if a.grid else 'cli-' + hashlib.sha1(json.dumps(confs, sort_keys=True).encode()).hexdigest()[:8])
    os.makedirs(os.path.join(REC, 'sweeps'), exist_ok=True); path = os.path.join(REC, 'sweeps', name + '.jsonl')
    models = {}; caches = {}
    with open(path, 'a') as f:
        for conf in confs:
            m = conf['model']
            if m not in models: models[m] = load(m); caches[m] = {}
            cfg, W0, toks, sc, ft = models[m]
            for rec in run(cfg, W0, toks, sc, ft, conf, caches[m]): f.write(json.dumps(rec) + '\n')
    print('wrote', path)


if __name__ == '__main__':
    main()
