"""B6: Fisher-Rao prediction of teacher-forced angle on lab models. See audit/tests/B6.md. src: internal.
usage: python b6_fisher_rao.py [stories260K|stories15M ...]   (no argument: stories260K, then stories15M merged into B6.json)"""
import sys, os, math, time, json
import numpy as np, torch
import common
sys.path.insert(0, os.path.join(common.WP, 'lab'))
import lab_model as lm, sweep as sw
torch.set_default_dtype(torch.float64)
B = 2000; SEED = 20261210; RULE = 'rows'
KEYS = [k for k in lm.ORDER]


def fwd_logp(cfg, P, ids, start):
    """torch float64 re-implementation of the forward pass (tied output = tok); log-probs at positions start..end."""
    d, L, H, KV = cfg['dim'], cfg['layers'], cfg['heads'], cfg['kv_heads']; hs = d // H; rep = H // KV; n = len(ids)
    fr = 1.0 / (10000.0 ** (torch.arange(0, hs, 2) / hs)); ang = torch.arange(n)[:, None] * fr; c, s = ang.cos()[:, None], ang.sin()[:, None]
    def rope(z, nh):
        z = z.view(n, nh, hs); a, b = z[..., 0::2], z[..., 1::2]; return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
    def rms(x, w): return x * w / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)
    mask = torch.triu(torch.full((n, n), float('-inf')), 1); x = P['tok'][ids]
    for l in range(L):
        xb = rms(x, P['rms_att'][l]); q = rope(xb @ P['wq'][l].T, H); k = rope(xb @ P['wk'][l].T, KV).repeat_interleave(rep, 1)
        v = (xb @ P['wv'][l].T).view(n, KV, hs).repeat_interleave(rep, 1)
        o = torch.einsum('qhd,khd->hqk', q, k) / math.sqrt(hs) + mask
        x = x + torch.einsum('hqk,khd->qhd', o.softmax(-1), v).reshape(n, d) @ P['wo'][l].T
        xb = rms(x, P['rms_ffn'][l]); x = x + (torch.nn.functional.silu(xb @ P['w1'][l].T) * (xb @ P['w3'][l].T)) @ P['w2'][l].T
    return (rms(x, P['rms_final']) @ P['tok'].T).log_softmax(-1)[start:]


def predict(cfg, W0, dW, g0, start):
    """per-position q_t = sum_y p(y) (dlogp(y) . dw)^2 by forward-mode JVP; returns q (positions,), and p-check logp."""
    ids = torch.tensor(g0[:-1]); P = {k: torch.tensor(W0[k], dtype=torch.float64) for k in KEYS if k != 'wcls'}
    T = {k: torch.tensor(dW[k], dtype=torch.float64) if k in dW else torch.zeros_like(P[k]) for k in P}
    lp, dlp = torch.func.jvp(lambda Q: fwd_logp(cfg, Q, ids, start - 1), (P,), (T,))
    return (lp.exp() * dlp ** 2).sum(-1).numpy(), lp.exp().numpy()


def fd_q(cfg, W0, dW, g0, start, h=1e-4):
    ids = torch.tensor(g0[:-1]); P = {k: torch.tensor(W0[k], dtype=torch.float64) for k in KEYS if k != 'wcls'}
    def lp(s): return fwd_logp(cfg, {k: P[k] + (s * torch.tensor(dW[k], dtype=torch.float64) if k in dW else 0) for k in P}, ids, start - 1)
    d = (lp(h) - lp(-h)) / (2 * h); return (lp(0).exp() * d ** 2).sum(-1).numpy()


def make_edit(cfg, W0, conf):
    """Same loop as sweep.run, one repeat, locked frame: sweep.mask and sweep.edit unchanged."""
    k = conf['tensor']; rng = np.random.default_rng(conf['seed']); half = sw.HALF[conf['model']]
    W = dict(W0); W[k] = W0[k].copy(); per = W0[k].ndim == 3; idx = list(range(cfg['layers'])) if per else [None]
    for l in idx:
        cur = W0[k][l] if per else W0[k]; r = float(np.quantile(np.abs(cur), 0.99))
        m = sw.mask(RULE, cur, conf['share'], (1.0, 6.0), 'both', r, None, cur)
        new = sw.edit(cur, m, conf['op'], conf['a'], rng, half)
        if per: W[k][l] = new
        else: W[k] = new
    if k == 'tok': W['wcls'] = W['tok']
    return W


def weight_deg(W0, W):
    ab = aa = bb = 0.0
    for kk in lm.ORDER:
        x = W0[kk].astype(np.float64); y = W[kk].astype(np.float64); ab += (x * y).sum(); aa += (x * x).sum(); bb += (y * y).sum()
    return math.degrees(math.acos(min(1.0, ab / math.sqrt(aa * bb))))


def one(cfg, W0, d0, g0, start, conf):
    W = make_edit(cfg, W0, conf); k = conf['tensor']
    dW = {k: W[k].astype(np.float64) - W0[k].astype(np.float64)}
    tf = sw.forced(cfg, W, g0, start); meas = np.array([sw.bhat_deg(p, q) for p, q in zip(d0, tf)])
    q, _ = predict(cfg, W0, dW, g0, start); pred = np.degrees(0.5 * np.sqrt(np.maximum(q, 0)))
    return dict(conf, meas=meas, pred=pred, weight_deg=weight_deg(W0, W), dw_norm=float(np.linalg.norm(dW[k])))


def boot_ratio(recs, rng):
    """pooled ratio of mean angles over records, resampling records then positions within each."""
    r = []
    for _ in range(B):
        sel = rng.integers(0, len(recs), len(recs)); m = p = 0.0
        for i in sel:
            j = rng.integers(0, len(recs[i]['meas']), len(recs[i]['meas'])); m += recs[i]['meas'][j].mean(); p += recs[i]['pred'][j].mean()
        r.append(m / p)
    return [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]


def main(model):
    t0 = time.time()
    cfg, W0, toks, sc, ft = sw.load(model); ids = lm.encode('Once upon a time', toks, sc)
    g0, d0 = sw.greedy(cfg, W0, ids, 48); start = len(ids)
    # ---- self-checks
    big = dict(model=model, tensor='wq', op='noise', a=0.3, share=10, seed=1)
    Wc = make_edit(cfg, W0, big); dWc = {'wq': Wc['wq'].astype(np.float64) - W0['wq']}
    _, p_t = predict(cfg, W0, dWc, g0, start)
    assert max(np.abs(p_t[i] - d0[i]).max() for i in range(len(d0))) < 1e-6, 'torch forward differs from sweep.forced'
    q_j = predict(cfg, W0, dWc, g0, start)[0]; q_f = fd_q(cfg, W0, dWc, g0, start)
    fd_err = float(np.max(np.abs(q_j - q_f) / np.maximum(q_j, 1e-12))); assert fd_err < 1e-4, fd_err
    rec = one(cfg, W0, d0, g0, start, big)                       # edit loop reproduces sweep.run
    r0 = sw.run(cfg, W0, toks, sc, ft, dict(model=model, tensor='wq', rule=RULE, share=10, op='noise', a=0.3, seed=1, samples=2, select='locked', new=48), {})[0]
    assert abs(r0['tf_mean_deg'] - rec['meas'].mean()) < 1e-9 and abs(r0['weight_deg'] - rec['weight_deg']) < 1e-9
    print('self-checks ok: torch forward vs sweep.forced, JVP vs FD max rel err %.2e, edit loop vs sweep.run' % fd_err, flush=True)
    # ---- grid
    full = model == 'stories260K'
    noise = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3] if full else [0.01, 0.1, 1]
    scale = [1.003, 1.01, 1.03, 1.1, 1.3, 2, 4] if full else [1.01, 1.1, 2]
    reps = 3 if full else 1
    recs = []
    for tname in ['tok', 'wq', 'wk', 'wv', 'wo', 'w1', 'w2', 'w3']:
        for op, amts in (('noise', noise), ('scale', scale)):
            for a in amts:
                for r in range(reps):
                    conf = dict(model=model, tensor=tname, op=op, a=a, seed=1 + r, share=10 if op == 'noise' else [5, 15, 40][r] if full else 10)
                    recs.append(one(cfg, W0, d0, g0, start, conf))
        print(tname, 'done', len(recs), 'records, %.0fs' % (time.time() - t0), flush=True)
    # ---- summaries
    rng = np.random.default_rng(SEED); cells = {}
    for r in recs: cells.setdefault((r['tensor'], r['op'], r['a']), []).append(r)
    rows = []
    for (t, op, a), rs in cells.items():
        m = np.mean([x['meas'].mean() for x in rs]); p = np.mean([x['pred'].mean() for x in rs])
        pp = np.concatenate([x['meas'] / x['pred'] for x in rs if True for _ in [0]]) if False else None
        mm = np.concatenate([x['meas'] for x in rs]); pr = np.concatenate([x['pred'] for x in rs]); ok = pr > 1e-6; rr = mm[ok] / pr[ok]
        rows.append(dict(tensor=t, op=op, a=a, n_rec=len(rs), pred_mean_deg=round(float(p), 6), meas_mean_deg=round(float(m), 6), ratio=round(float(m / p), 4), ratio_ci95=boot_ratio(rs, rng),
                         pos_ratio_median=round(float(np.median(rr)), 4) if ok.any() else None, pos_in_band=round(float(((rr > .9) & (rr < 1.1)).mean()), 3) if ok.any() else None,
                         weight_deg_mean=round(float(np.mean([x['weight_deg'] for x in rs])), 4)))
    leave = {}
    for t in sorted({r['tensor'] for r in rows}):
        for op in ('noise', 'scale'):
            rs = sorted([r for r in rows if r['tensor'] == t and r['op'] == op], key=lambda r: abs(math.log(r['a'])) if op == 'scale' else r['a'])
            out = next((r for r in rs if not .9 <= r['ratio'] <= 1.1), None)
            leave[f'{t}/{op}'] = None if out is None else dict(a=out['a'], ratio=out['ratio'], pred_mean_deg=out['pred_mean_deg'], weight_deg=out['weight_deg_mean'])
    # pooled by predicted angle bin
    pm = np.array([x['pred'].mean() for x in recs]); mmn = np.array([x['meas'].mean() for x in recs]); edges = [0, .01, .03, .1, .3, 1, 3, 10, 30, 90]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        rs = [x for x, v in zip(recs, pm) if lo <= v < hi]
        if rs: bins.append(dict(pred_lo=lo, pred_hi=hi, n_rec=len(rs), ratio=round(float(np.mean([x['meas'].mean() for x in rs]) / np.mean([x['pred'].mean() for x in rs])), 4), ratio_ci95=boot_ratio(rs, rng)))
    small = [x for x in recs if 0.01 <= x['pred'].mean() <= 1]
    lr = np.array([math.log(x['meas'].mean() / x['pred'].mean()) for x in small]); bs = np.array([lr[rng.integers(0, len(lr), len(lr))].mean() for _ in range(B)])
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / (B + 1))
    fam = {}
    for t in sorted({r['tensor'] for r in recs}):
        rs = [x for x in small if x['tensor'] == t]
        if rs: fam[t] = dict(n_rec=len(rs), ratio=round(float(np.exp(np.mean([math.log(x['meas'].mean() / x['pred'].mean()) for x in rs]))), 4))
    res = dict(model=model, n_records=len(recs), seed=SEED, boot=B, rule=RULE, self_check=dict(jvp_vs_fd_max_rel_err=fd_err),
               small_regime=dict(n_rec=len(small), geo_mean_ratio=round(float(np.exp(lr.mean())), 5), ci95=[round(float(np.exp(np.percentile(bs, 2.5))), 5), round(float(np.exp(np.percentile(bs, 97.5))), 5)], per_family=fam),
               leaves_band_0p9_1p1=leave, pooled_by_pred_angle=bins, cells=rows, test_p_for_BH=round(float(p), 5), runtime_s=round(time.time() - t0))
    if full:
        common.dump('B6', dict(res, note='B6; stories260K primary; see tests/B6.md')); 
    else:
        old = json.load(open(os.path.join(common.OUTDIR, 'B6.json'))); old['stories15M'] = res; common.dump('B6', {k: v for k, v in old.items() if k != 'src'})
    print(json.dumps(res['small_regime']), p); print(json.dumps(leave, indent=0)); print(json.dumps(bins))


if __name__ == '__main__':
    for m in sys.argv[1:] or ['stories260K', 'stories15M']: main(m)  # 260K first: it writes the file, 15M merges into it
