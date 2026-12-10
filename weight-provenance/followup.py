#!/usr/bin/env python3
"""Follow-up on the full sample (Brigid Bernier and Claude (Anthropic), Dec 2026). src: internal, open-weight only.

1. Step 0 rerun on every model with answers: noise floors, error correlation, Mantel, family score, for clock A
   (level, simplex position, bounce), B (8 rare, 8 common), C and D (600 filler).
2. The dose curve: for each clock, is a model's nearest neighbour in answer space from its own family, against how
   far its weights moved from its root? Fitted as a partial-reset curve
       P(hit | w) = c + (1 - c) / (1 + (w / w50)^k),
   where c is the model's chance of a same-family neighbour drawn at random, w the whole-model weight angle to its
   root (deg) and w50 the angle at which half of the family signal above chance is gone (the clock's "closure dose").

  python followup.py   (reads records/clocks, records/analysis/clock_scores.json and angles.json)
"""
import json, os, glob, math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'records')
OUT = os.path.join(R, 'analysis', 'followup.json')
rng = np.random.default_rng(11)

cs = json.load(open(os.path.join(R, 'analysis', 'clock_scores.json')))
AM = json.load(open(os.path.join(R, 'analysis', 'angles.json')))['models']
names, fam = cs['models'], np.array(cs['families'])
n = len(names)
size = {f: int((fam == f).sum()) for f in set(fam)}


def path(m):
    f = os.path.join(R, 'clocks', m.replace('/', '__', 1) + '.npz')
    return f if os.path.exists(f) else glob.glob(os.path.join(R, 'clocks', m.split('/')[-1] + '*.npz'))[0]


def sqrtp(a):
    a = np.clip(a.astype(np.float64), 0, None)
    return np.sqrt(a / a.sum(-1, keepdims=True))


# ---- per-list pairwise angles for every readout of shape (200 lists, places, 100) -------------------------------
KEYS = {'A_level': 'probe_probs', 'B_rare8': 'b_rare_k8', 'B_common8': 'b_common_k8', 'D_600': 'd_f600'}
per_list, simplex_H, bounce_B = {}, None, None
for r, key in KEYS.items():
    X = np.stack([sqrtp(np.load(path(m))[key]) for m in names])                     # (n, 200, P, 100)
    L, P = X.shape[1], X.shape[2]
    acc = np.zeros((L, n, n))
    for l in range(L):
        for p in range(P):
            S = X[:, l, p, :]
            acc[l] += np.degrees(np.arccos(np.clip(S @ S.T, -1, 1)))
    per_list[r] = acc / P
    if r == 'A_level':
        simplex_H = X                                                               # sqrt p, for the simplex readout
        bounce_B = np.degrees(np.arccos(np.clip((X[:, :, :-1, :] * X[:, :, 1:, :]).sum(-1), -1, 1)))   # (n, 200, 9)
L = per_list['A_level'].shape[0]
iu = np.triu_indices(n, 1)


def readouts(idx):
    out = {r: per_list[r][idx].mean(0) for r in KEYS}
    H = simplex_H[:, idx].mean(1).reshape(n, -1)
    sq = (H * H).sum(1); out['A_simplex'] = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * H @ H.T, 0))
    Bm = bounce_B[:, idx].mean(1); sq = (Bm * Bm).sum(1); out['A_bounce'] = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * Bm @ Bm.T, 0))
    return out


base = readouts(np.arange(L))
# clock C: 21 unprompted contexts, sqrt p over a fixed subset plus a rest bin; its own bootstrap over contexts
C = np.stack([np.load(path(m))['c_sqrt'].astype(np.float32) for m in names])           # (n, 21, K)
C /= np.linalg.norm(C, axis=-1, keepdims=True)
Cctx = np.stack([np.degrees(np.arccos(np.clip(C[:, k] @ C[:, k].T, -1, 1))) for k in range(C.shape[1])])   # (21, n, n)
base['C'] = Cctx.mean(0)

B = 200
boots = {k: [] for k in base}
for _ in range(B):
    idx = rng.integers(0, L, L); r = readouts(idx)
    for k in r: boots[k].append(r[k][iu])
    boots['C'].append(Cctx[rng.integers(0, Cctx.shape[0], Cctx.shape[0])].mean(0)[iu])
Bk = {k: np.array(v) for k, v in boots.items()}
se = {k: Bk[k].std(0, ddof=1) for k in Bk}
pi = {k: base[k][iu] / np.maximum(se[k], 1e-12) for k in base}
dev = {k: Bk[k] - Bk[k].mean(0) for k in Bk}
order = ['A_level', 'A_simplex', 'A_bounce', 'B_rare8', 'B_common8', 'D_600', 'C']
shared = [k for k in order if k != 'C']                                                 # resampled on the same lists
err_corr = {f'{x}|{y}': round(float((dev[x] * dev[y]).sum() / math.sqrt((dev[x] ** 2).sum() * (dev[y] ** 2).sum())), 3)
            for i, x in enumerate(shared) for y in shared[i + 1:]}


def mantel(A, Bm, perms=999):
    ra = rankdata(A[iu]); RB = np.zeros((n, n)); RB[iu] = rankdata(Bm[iu]); RB = RB + RB.T
    ra = (ra - ra.mean()) / ra.std()
    def r_of(M):
        v = M[iu]; v = (v - v.mean()) / v.std(); return float((ra * v).mean())
    r0 = r_of(RB); c = 0
    for _ in range(perms):
        p = rng.permutation(n)
        if abs(r_of(RB[np.ix_(p, p)])) >= abs(r0): c += 1
    return round(r0, 3), round((c + 1) / (perms + 1), 4)


sig = {f'{x}|{y}': mantel(base[x], base[y]) for i, x in enumerate(order) for y in order[i + 1:] if x == 'A_level' or (x, y) in [('A_bounce', 'C'), ('B_rare8', 'B_common8')]}

same = (fam[iu[0]] == fam[iu[1]])


def fscore(v):                                                                           # P(same-family pair closer)
    rk = rankdata(v); ns, nd = same.sum(), (~same).sum()
    return float(1 - (rk[same].sum() - ns * (ns + 1) / 2) / (ns * nd))


fam_score = {k: round(fscore(base[k][iu]), 3) for k in order}

# ---- the dose curve ------------------------------------------------------------------------------------------
w = []
for m in names:
    wt = AM.get(m, {}).get('weights') or {}
    v = wt.get('deg_all_root'); v = wt.get('deg_all_gpt2') if v is None else v
    w.append(np.nan if v is None else float(v))
w = np.array(w)
keep = np.array([size[f] > 1 for f in fam]) & np.isfinite(w)
chance = np.array([(size[f] - 1) / (n - 1) for f in fam])
wpos = np.maximum(w, 1e-3)                                                                 # the roots themselves sit at 0


def fit(hit, c, ww):
    def nll(t):
        lw50, k = float(np.clip(t[0], -7, 4.6)), float(np.clip(t[1], 0.1, 10)); z = np.clip(k * (np.log(ww) - lw50), -50, 50)
        s = 1 / (1 + np.exp(z)); p = np.clip(c + (1 - c) * s, 1e-6, 1 - 1e-6)
        return -(hit * np.log(p) + (1 - hit) * np.log(1 - p)).sum()
    best = min((minimize(nll, [lw, 1.0], method='Nelder-Mead') for lw in (-1, 0, 1, 2, 3)), key=lambda r: r.fun)
    return math.exp(float(np.clip(best.x[0], -7, 4.6))), float(np.clip(best.x[1], 0.1, 10)), best.fun


dose = {}
BINS = [0, 0.1, 1, 5, 20, 90]
for k in order:
    D = base[k].copy(); np.fill_diagonal(D, np.inf); hit = (fam[D.argmin(1)] == fam).astype(float)
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        s = keep & (w >= lo) & (w < hi)
        if s.sum(): rows.append(dict(bin=[lo, hi], n=int(s.sum()), hit=round(float(hit[s].mean()), 3), chance=round(float(chance[s].mean()), 3)))
    w50, kk, _ = fit(hit[keep], chance[keep], wpos[keep])
    bs = []
    idx = np.where(keep)[0]
    for _ in range(200):
        j = rng.choice(idx, len(idx)); bs.append(fit(hit[j], chance[j], wpos[j])[0])
    dose[k] = dict(hit_all=round(float(hit[keep].mean()), 3), chance_all=round(float(chance[keep].mean()), 3), bins=rows,
                   w50_deg=round(w50, 3), w50_ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                   k=round(float(kk), 2), hits=hit.tolist())

out = dict(src='internal', n_models=n, n_pairs=int(len(iu[0])), lists=int(L), boot=B, weight_angle=w.tolist(), chance=chance.tolist(),
           noise={k: dict(median_se=round(float(np.median(se[k])), 4), median_pi_noise=round(float(np.median(pi[k])), 1)) for k in order},
           error_correlation=err_corr, mantel=sig, family_score=fam_score, dose=dose,
           note='Step 0 rerun on the full sample, and the dose curve P(hit|w) = c + (1-c)/(1+(w/w50)^k). C is bootstrapped over its 21 contexts, so it has no error correlation with the others.')
json.dump(out, open(OUT, 'w'), indent=1)
if __name__ == '__main__':
    for k in order:
        d = dose[k]; print(f"{k:10s} pi_noise {out['noise'][k]['median_pi_noise']:7.1f}  family {fam_score[k]:.3f}  NN hit {d['hit_all']:.2f} (chance {d['chance_all']:.2f})  w50 {d['w50_deg']:.2f} deg [{d['w50_ci95'][0]:.2f}, {d['w50_ci95'][1]:.2f}]  k {d['k']}")
    print('error correlation', err_corr); print('mantel', sig)
    for r in dose['A_level']['bins']: print('A level', r)
