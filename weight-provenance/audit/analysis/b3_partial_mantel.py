"""B3: partial Mantel, answer distance vs same-family, controlling for a weight-angle proxy. See audit/tests/B3.md."""
import csv, os
import numpy as np
from scipy.stats import rankdata
import common


def resid(y, x):
    x = x - x.mean(); y = y - y.mean()
    return y - x * (x @ y) / (x @ x)


def partial(Dr, S, g):
    """Spearman of D with S given g, on upper-triangle vectors. Dr, S, g are already rank-transformed."""
    return float(np.corrcoef(resid(Dr, g), resid(S, g))[0, 1])


def selfcheck():
    rng = np.random.default_rng(0); g = rng.normal(size=300); S = rng.normal(size=300)
    assert abs(partial(S + 0 * g, S, g) - 1) < 1e-9                       # identical -> 1
    D = g + 0.01 * rng.normal(size=300)
    assert abs(partial(D, S, g)) < 0.3                                    # D explained by g -> partial near 0


def roots():
    rows = list(csv.reader(open(os.path.join(common.WP, 'records', 'roots_matrix.csv'))))
    return {r[0]: {h: (float(v) if v else 90.0) for h, v in zip(rows[0][1:], r[1:])} for r in rows[1:]}


def run(D, S, g1, g2, perms, boot, rng):
    n = D.shape[0]; iu = np.triu_indices(n, 1)
    rk = lambda v: rankdata(v)
    S_, g1_, g2_ = rk(S[iu]), rk(g1[iu]), rk(g2[iu])
    Dv = rk(D[iu])
    r0 = partial(Dv, S_, g1_)
    rD = np.zeros((n, n)); rD[iu] = resid(Dv, g1_); rD = rD + rD.T
    rS = resid(S_, g1_)
    null = np.empty(perms)
    for t in range(perms):
        p = rng.permutation(n); null[t] = np.corrcoef(rD[np.ix_(p, p)][iu], rS)[0, 1]
    p = (1 + np.sum(np.abs(null) >= abs(r0))) / (1 + perms)
    bs = []
    for _ in range(boot):
        pick = rng.integers(0, n, n); ok = pick[iu[0]] != pick[iu[1]]
        A, B_ = pick[iu[0]][ok], pick[iu[1]][ok]
        bs.append(partial(rk(D[A, B_]), rk(S[A, B_]), rk(g1[A, B_])))
    lo, hi = max(g1[iu][S[iu] == 1].min(), g1[iu][S[iu] == 0].min()), min(g1[iu][S[iu] == 1].max(), g1[iu][S[iu] == 0].max())
    win = (g1[iu] >= lo) & (g1[iu] <= hi); sw = S[iu][win]
    overlap = dict(g_window_deg=[round(float(lo), 2), round(float(hi), 2)], n_same_in_window=int(sw.sum()), n_diff_in_window=int((1 - sw).sum()),
                   same_closer_prob_in_window=(round(float(1 - (rankdata(D[iu][win])[sw == 1].sum() - sw.sum() * (sw.sum() + 1) / 2) / (sw.sum() * (1 - sw).sum())), 4) if 0 < sw.sum() < len(sw) else None))
    return dict(overlap=overlap, partial_r=round(r0, 4), perm_p=round(float(p), 5), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                unadjusted_r=round(float(np.corrcoef(Dv, S_)[0, 1]), 4), partial_r_upper_bound_proxy=round(partial(Dv, S_, g2_), 4),
                corr_same_vs_proxy=round(float(np.corrcoef(S_, g1_)[0, 1]), 4), n_models=int(n), n_pairs=int(len(Dv)),
                n_same_pairs=int(S[iu].sum()))


def main(perms=5000, boot=1000):
    selfcheck()
    names, fam, D, w, _ = common.load()
    R = roots()
    size = {f: int((fam == f).sum()) for f in set(fam)}
    keep = np.array([size[f] > 1 for f in fam]) & np.isfinite(w)
    out = dict(note='B3; proxy for pairwise weight angle: sqrt(wi^2+wj^2+R^2) (primary), wi+wj+R (sensitivity); see tests/B3.md', perms=perms, boot=boot, subsets={})
    for label, sub in [('all kept (5 families)', keep), ('without GPT-2 small', keep & (fam != 'openai-gpt2'))]:
        idx = np.flatnonzero(sub); f = fam[idx]; wi = w[idx]
        Rm = np.array([[0.0 if a == b else R[a][b] for b in f] for a in f])
        S = (f[:, None] == f[None, :]).astype(float)
        g1 = np.sqrt(wi[:, None] ** 2 + wi[None] ** 2 + Rm ** 2); g2 = wi[:, None] + wi[None] + Rm
        res = {}
        for k in common.READOUTS:
            res[k] = run(D[k][np.ix_(idx, idx)], S, g1, g2, perms, boot, np.random.default_rng(31))
        res['_min_p_x6'] = round(min(1.0, 6 * min(r['perm_p'] for r in res.values())), 5)
        out['subsets'][label] = dict(families={x: int((f == x).sum()) for x in sorted(set(f))}, readouts=res)
    out['test_p_for_BH'] = out['subsets']['all kept (5 families)']['readouts']['_min_p_x6']
    common.dump('B3', out)
    return out


if __name__ == '__main__':
    o = main()
    for lab, s in o['subsets'].items():
        print(lab, s['families'])
        for k, r in s['readouts'].items():
            print(' ', k, r if not isinstance(r, dict) else {x: r[x] for x in ('overlap','partial_r', 'ci95', 'perm_p', 'unadjusted_r', 'corr_same_vs_proxy', 'n_models')})
    print('BH p', o['test_p_for_BH'])
