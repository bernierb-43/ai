"""analyze_replies: does distance between models' answers track distance between their weights' optics, and lineage?

src: internal · open-weight models only. Reads records/replies/*.npz (from replies.py) and records/impacts.csv (lineage by weights).
Brigid Bernier and Claude (Anthropic), December 2026.

Distances between two models a, b
  exact answers   symmetric KL between their probabilities on the 200 shared probe lists, bits per answer
  sampled answers end divergence of their 400 sampled lists (what replies alone give; cloud_split.end_divergence)
  optics: scale   mean |log2(w99_a / w99_b)| over matrices both have under the same name and shape
  optics: stretch mean relative distance of the top-32 stretches, |s_a - s_b| / |s_b|, same matrices
Lineage pair: same family when both sit within 45 deg of the same root (impacts.csv root_before / root_before_deg).
"""
import os
import re
import sys
import csv
import glob
import json
import math
import itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'cloud'))
import cloud_split as cs   # noqa: E402


def load(rec):
    M = {}
    for f in sorted(glob.glob(os.path.join(rec, 'replies', '*.npz'))):
        z = np.load(f, allow_pickle=False)
        M[os.path.basename(f)[:-4].replace('__', '/', 1)] = {k: z[k] for k in z.files}
    return M


def families(rec):
    fam = {}
    for r in csv.DictReader(open(os.path.join(rec, 'impacts.csv'), newline='')):
        if r.get('root_before') and r['repo'] not in fam:
            d = float(r['root_before_deg'] or 'nan')
            fam[r['repo']] = r['root_before'] if d < 45 else 'own:' + r['repo']
    return fam


def kl(p, q):
    p, q = p.astype(np.float64), q.astype(np.float64)
    return float((p * (np.log2(np.clip(p, 1e-12, 1)) - np.log2(np.clip(q, 1e-12, 1)))).sum(-1).mean())


def optics_dist(a, b):
    ia = {str(n): i for i, n in enumerate(a['matrices'])}
    sc, st = [], []
    for i, n in enumerate(b['matrices']):
        j = ia.get(str(n))
        if j is None or tuple(a['shapes'][j]) != tuple(b['shapes'][i]):
            continue
        sc.append(abs(math.log2(a['w99'][j] / b['w99'][i])))
        st.append(float(np.linalg.norm(a['sv'][j] - b['sv'][i]) / max(np.linalg.norm(b['sv'][i]), 1e-12)))
    return (float(np.mean(sc)) if sc else np.nan, float(np.mean(st)) if st else np.nan, len(sc))


def pairs(M, fam):
    names = sorted(M)
    rows = []
    for a, b in itertools.combinations(names, 2):
        A, B = M[a], M[b]
        r = dict(a=a, b=b, same_family=(fam.get(a) == fam.get(b)) if a in fam and b in fam else None)
        r['scale'], r['stretch'], r['matched'] = optics_dist(A, B)
        if 'probe_probs' in A and 'probe_probs' in B:
            r['exact'] = (kl(A['probe_probs'], B['probe_probs']) + kl(B['probe_probs'], A['probe_probs'])) / 2
            P = np.vstack([A['paths'], B['paths']]).astype(int)
            r['sampled'] = cs.end_divergence(P, np.arange(len(A['paths'])), len(A['paths']) + np.arange(len(B['paths'])))
        rows.append(r)
    return rows


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    rx, ry = np.argsort(np.argsort(x[ok])), np.argsort(np.argsort(y[ok]))
    return float(np.corrcoef(rx, ry)[0, 1]), int(ok.sum())


def auc(pos, neg):
    """chance that a same-family pair is closer than a different-family pair (1 = perfect, 0.5 = chance)"""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    return float(((pos[:, None] < neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def mantel(rows, kx, ky, names, draws=2000, seed=0):
    """permutation p-value for the Spearman link between two distance matrices (models relabelled at random)"""
    idx = {n: i for i, n in enumerate(names)}
    X, Y = np.full((len(names),) * 2, np.nan), np.full((len(names),) * 2, np.nan)
    for r in rows:
        if r.get(kx) is not None and r.get(ky) is not None:
            i, j = idx[r['a']], idx[r['b']]
            X[i, j] = X[j, i] = r[kx]; Y[i, j] = Y[j, i] = r[ky]
    iu = np.triu_indices(len(names), 1)
    obs, n = spearman(X[iu], Y[iu])
    rng, hits = np.random.default_rng(seed), 0
    for _ in range(draws):
        o = rng.permutation(len(names))
        hits += spearman(X[iu], Y[o][:, o][iu])[0] >= obs
    return obs, n, (hits + 1) / (draws + 1)
