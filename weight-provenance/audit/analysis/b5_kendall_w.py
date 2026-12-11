"""B5: Kendall's W across clocks over GPT-2 small descendants' angle to GPT-2. See audit/tests/B5.md."""
import numpy as np
from scipy.stats import rankdata
import common

B = 2000; PERMS = 2000; SEED = 20261210


def kendall_w(X):
    """X: (raters m, objects n). Tie-corrected W from mid-ranks."""
    m, n = X.shape
    R = np.apply_along_axis(rankdata, 1, X)
    S = ((R.sum(0) - R.sum(0).mean()) ** 2).sum()
    T = sum((t ** 3 - t).sum() for t in (np.unique(r, return_counts=True)[1] for r in R))
    return float(12 * S / (m ** 2 * (n ** 3 - n) - m * T))


def resid_ranks(X, w):
    rw = rankdata(w); rw = rw - rw.mean()
    out = []
    for x in X:
        r = rankdata(x); r = r - r.mean(); out.append(rankdata(r - rw * (rw @ r) / (rw @ rw)))
    return np.array(out)


def main():
    rng0 = np.random.default_rng(0)
    base = rng0.normal(size=50)
    assert abs(kendall_w(np.tile(base, (4, 1))) - 1) < 1e-12                      # identical rankings -> 1
    assert abs(kendall_w(rng0.normal(size=(6, 2000))) - 1 / 6) < 0.02             # independent raters: W near 1/m
    names, fam, D, w, wg = common.load()
    g = names.index('openai-community/gpt2')
    sel = np.array([f == 'openai-gpt2' and i != g for i, f in enumerate(fam)])
    X = np.array([D[k][g][sel] for k in common.READOUTS]); wsel = w[sel]
    fin = np.isfinite(wsel) & (wsel > 0)
    rng = np.random.default_rng(SEED)
    n = X.shape[1]
    W = kendall_w(X)
    bs = [kendall_w(X[:, rng.integers(0, n, n)]) for _ in range(B)]
    null = [kendall_w(np.array([rng.permutation(r) for r in X])) for _ in range(PERMS)]
    p = (1 + sum(v >= W for v in null)) / (1 + PERMS)
    Xf, wf = X[:, fin], wsel[fin]; nf = Xf.shape[1]
    W_r = kendall_w(resid_ranks(Xf, wf))
    bsr = []
    for _ in range(B):
        j = rng.integers(0, nf, nf); bsr.append(kendall_w(resid_ranks(Xf[:, j], wf[j])))
    pair = {}                                    # which clock drives it: W without each clock
    for i, k in enumerate(common.READOUTS):
        pair['without_' + k] = round(kendall_w(np.delete(X, i, 0)), 4)
    out = dict(readouts=common.READOUTS, n_models=int(n), W=round(W, 4), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
               permutation_p=round(float(p), 5), null_W_mean=round(float(np.mean(null)), 4), null_W_max=round(float(np.max(null)), 4),
               W_after_removing_weight_dose=dict(n_models=int(nf), W=round(W_r, 4), ci95=[round(float(np.percentile(bsr, 2.5)), 4), round(float(np.percentile(bsr, 97.5)), 4)]),
               leave_one_clock_out=pair, test_p_for_BH=round(float(p), 5), boot=B, perms=PERMS, seed=SEED)
    common.dump('B5', out)
    print(out)


if __name__ == '__main__':
    main()
