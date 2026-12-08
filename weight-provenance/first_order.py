#!/usr/bin/env python3
"""First-order checks, run before any optimisation. src: internal (open-weight models only).

For every readout of the black-box answers (and, for reference, the weights):
  1. noise floor: bootstrap over the shared probe lists (resampled with the same indices for every model, since probes
     are paired), giving a standard error for every pair distance;
  2. signal in its own noise: Pi_noise = distance / standard error;
  3. error correlation between readouts: correlation of the bootstrap deviations of two readouts on the same pair,
     pooled over pairs (correlated errors mean the readouts are not independent measurements);
  4. signal correlation between readouts: Spearman across pairs, with a Mantel permutation test;
  5. consistency, MSWD-style: each readout in units of its own spread across pairs; for each pair the generalised
     least-squares weighted mean of the readouts using the bootstrap covariance, and chi-square / (k - 1).
     MSWD near 1: the readouts agree within noise (one clock read k ways). Far above 1: they disagree beyond noise
     (different information, or a readout that measures something else);
  6. family sorting: score = P(a same-family pair is closer than a different-family pair), with a bootstrap interval.

  python first_order.py --replies records/replies --models <models.json with families> --out records/analysis/first_order.json
"""
import argparse, glob, json, os
import numpy as np

EXCLUDED = {'antoiloui/belgpt2', 'jackoyoungblood/TinyStoriesProject', 'yuntian-deng/gpt2-implicit-cot-multiplication-20-digits'}


def norm(p):
    p = np.clip(p.astype(np.float64), 0, None)
    return p / p.sum(-1, keepdims=True)


def ang(p, q):
    return np.degrees(np.arccos(np.clip((np.sqrt(p * q)).sum(-1), -1, 1)))


def readouts(P, idx):
    """P: dict model -> (lists, places, 100) normalised. idx: probe indices. Returns dict readout -> (n, n) distances."""
    names = list(P)
    n = len(names)
    S = {m: P[m][idx] for m in names}
    H = {m: np.sqrt(S[m]).mean(0) for m in names}                     # simplex position: mean sqrt(p) per place
    B = {m: ang(S[m][:, :-1], S[m][:, 1:]).mean(0) for m in names}   # bounce profile: 9 turn angles
    out = {k: np.zeros((n, n)) for k in ('answer_angle', 'simplex', 'bounce')}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = names[i], names[j]
            v = {'answer_angle': ang(S[a], S[b]).mean(),
                 'simplex': np.sqrt(((H[a] - H[b]) ** 2).sum()),
                 'bounce': np.sqrt(((B[a] - B[b]) ** 2).sum())}
            for k in out:
                out[k][i, j] = out[k][j, i] = v[k]
    return out


def family_score(D, fam):
    n = len(fam)
    same, diff = [], []
    for i in range(n):
        for j in range(i + 1, n):
            (same if fam[i] == fam[j] else diff).append(D[i, j])
    same, diff = np.array(same), np.array(diff)
    if not len(same) or not len(diff):
        return None
    return float((same[:, None] < diff[None, :]).mean() + 0.5 * (same[:, None] == diff[None, :]).mean())


def mantel(A, B, perms, rng):
    iu = np.triu_indices(len(A), 1)
    from scipy.stats import spearmanr
    r0 = spearmanr(A[iu], B[iu])[0]
    cnt = 0
    for _ in range(perms):
        p = rng.permutation(len(A))
        if abs(spearmanr(A[iu], B[p][:, p][iu])[0]) >= abs(r0):
            cnt += 1
    return float(r0), (cnt + 1) / (perms + 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--replies', default='records/replies')
    ap.add_argument('--models', required=True)
    ap.add_argument('--out', default='records/analysis/first_order.json')
    ap.add_argument('--boot', type=int, default=200)
    ap.add_argument('--perms', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    meta = json.load(open(a.models))
    fam_of = {m['name']: m['family'] for m in meta['models']}
    P = {}
    for f in sorted(glob.glob(os.path.join(a.replies, '*.npz'))):
        repo = os.path.basename(f)[:-4].replace('__', '/', 1)
        d = np.load(f)
        if 'probe_probs' in d.files and repo not in EXCLUDED:
            P[repo] = norm(d['probe_probs'])
    names = list(P)
    n, L = len(names), next(iter(P.values())).shape[0]
    fam = [fam_of.get(m, m) for m in names]
    base = readouts(P, np.arange(L))
    keys = list(base)
    iu = np.triu_indices(n, 1)
    boots = {k: [] for k in keys}
    for _ in range(a.boot):
        r = readouts(P, rng.integers(0, L, L))
        for k in keys:
            boots[k].append(r[k][iu])
    Bk = {k: np.array(boots[k]) for k in keys}                        # (boot, pairs)
    se = {k: Bk[k].std(0, ddof=1) for k in keys}
    pi_noise = {k: base[k][iu] / np.maximum(se[k], 1e-12) for k in keys}
    # error correlation, pooled over pairs
    dev = {k: Bk[k] - Bk[k].mean(0) for k in keys}
    err_corr = {f'{x}|{y}': float((dev[x] * dev[y]).sum() / np.sqrt((dev[x] ** 2).sum() * (dev[y] ** 2).sum()))
                for i, x in enumerate(keys) for y in keys[i + 1:]}
    # signal correlation (Mantel), answers and weights
    W = np.array(meta['mats']['stretch'], dtype=float)
    widx = [meta['names'].index(m) for m in names]
    Wsub = W[np.ix_(widx, widx)]
    mats = dict(base, weights_stretch=Wsub)
    sig = {}
    mk = list(mats)
    for i, x in enumerate(mk):
        for y in mk[i + 1:]:
            r0, p = mantel(mats[x], mats[y], a.perms, rng)
            sig[f'{x}|{y}'] = dict(spearman=round(r0, 4), mantel_p=round(p, 4))
    # MSWD-style consistency across the three answer readouts
    scale = {k: base[k][iu].std(ddof=1) for k in keys}
    Z = np.stack([base[k][iu] / scale[k] for k in keys], 1)              # (pairs, k)
    Zb = np.stack([Bk[k] / scale[k] for k in keys], 2)                   # (boot, pairs, k)
    mswd = []
    for p in range(Z.shape[0]):
        C = np.cov(Zb[:, p, :].T) + 1e-12 * np.eye(len(keys))
        Ci = np.linalg.inv(C)
        one = np.ones(len(keys))
        mu = one @ Ci @ Z[p] / (one @ Ci @ one)
        r = Z[p] - mu
        mswd.append(float(r @ Ci @ r / (len(keys) - 1)))
    mswd = np.array(mswd)
    # family sorting with a bootstrap over models
    fs = {}
    for k, D in mats.items():
        s0 = family_score(D, fam)
        bs = []
        for _ in range(a.boot):
            pick = rng.integers(0, n, n)
            Db = D[np.ix_(pick, pick)]
            fb = [fam[q] for q in pick]
            same, diff = [], []
            for i2 in range(n):
                for j2 in range(i2 + 1, n):
                    if pick[i2] == pick[j2]:                       # a model drawn twice is not a family pair
                        continue
                    (same if fb[i2] == fb[j2] else diff).append(Db[i2, j2])
            if same and diff:
                s_, d_ = np.array(same), np.array(diff)
                bs.append((s_[:, None] < d_[None, :]).mean() + 0.5 * (s_[:, None] == d_[None, :]).mean())
        fs[k] = dict(score=None if s0 is None else round(s0, 4), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)] if bs else None)
    out = dict(src='internal', models=names, families=fam, n_models=n, n_pairs=int(len(iu[0])), probe_lists=int(L), boot=a.boot,
               noise={k: dict(median_se=round(float(np.median(se[k])), 5), median_pi_noise=round(float(np.median(pi_noise[k])), 2),
                              share_pairs_pi_above_3=round(float((pi_noise[k] > 3).mean()), 4)) for k in keys},
               error_correlation=err_corr, signal_correlation=sig,
               mswd=dict(median=round(float(np.median(mswd)), 3), q25=round(float(np.percentile(mswd, 25)), 3), q75=round(float(np.percentile(mswd, 75)), 3),
                         share_above_2=round(float((mswd > 2).mean()), 4), df=len(keys) - 1),
               family_score=fs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    return out


if __name__ == '__main__':
    print(json.dumps(main(), indent=1))
