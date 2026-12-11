"""B4: bootstrap intervals on every closure dose w50 (followup.json). See audit/tests/B4.md.
fit() is copied verbatim from followup.py (which cannot be imported without rerunning and overwriting its output)."""
import json, math, os
import numpy as np
from scipy.optimize import minimize
import common

B = 2000; SEED = 20261210


def fit(hit, c, ww):
    def nll(t):
        lw50, k = float(np.clip(t[0], -7, 4.6)), float(np.clip(t[1], 0.1, 10)); z = np.clip(k * (np.log(ww) - lw50), -50, 50)
        s = 1 / (1 + np.exp(z)); p = np.clip(c + (1 - c) * s, 1e-6, 1 - 1e-6)
        return -(hit * np.log(p) + (1 - hit) * np.log(1 - p)).sum()
    best = min((minimize(nll, [lw, 1.0], method='Nelder-Mead') for lw in (-1, 0, 1, 2, 3)), key=lambda r: r.fun)
    return math.exp(float(np.clip(best.x[0], -7, 4.6))), float(np.clip(best.x[1], 0.1, 10)), best.fun, float(best.x[0])


def failed(fun, lw):
    return (not np.isfinite(fun)) or (not np.isfinite(lw)) or lw <= -7 + 1e-6 or lw >= 4.6 - 1e-6   # w50 pinned on the clip = unidentified


def main():
    # self-check: a curve generated from known w50 is recovered
    r0 = np.random.default_rng(1); ww = np.exp(r0.uniform(-3, 4, 4000)); c = np.full(4000, 0.2)
    hit = (r0.random(4000) < c + (1 - c) / (1 + (ww / 5.0) ** 1.5)).astype(float)
    assert 3.5 < fit(hit, c, ww)[0] < 7.0
    F = json.load(open(os.path.join(common.WP, 'records', 'analysis', 'followup.json')))
    fam = np.array(json.load(open(os.path.join(common.WP, 'records', 'analysis', 'clock_scores.json')))['families'])
    size = {f: int((fam == f).sum()) for f in set(fam)}
    w = np.array([np.nan if x is None else x for x in F['weight_angle']], float)
    keep = np.array([size[f] > 1 for f in fam]) & np.isfinite(w)
    idx = np.flatnonzero(keep); c = np.array(F['chance']); wpos = np.maximum(w, 1e-3)
    rng = np.random.default_rng(SEED)
    picks = [rng.choice(idx, len(idx)) for _ in range(B)]                 # same resamples for every readout (paired)
    res, logs = {}, {}
    for k, d in F['dose'].items():
        hit = np.array(d['hits'])
        w50, kk, _, _ = fit(hit[idx], c[idx], wpos[idx])
        assert abs(w50 - d['w50_deg']) < 5e-3 * max(1, d['w50_deg']), (k, w50, d['w50_deg'])      # reproduces followup.json
        v, bad = [], 0
        for j in picks:
            a, _, fun, lw = fit(hit[j], c[j], wpos[j])
            bad += failed(fun, lw); v.append((a, failed(fun, lw)))
        a = np.array([x for x, _ in v]); f = np.array([b for _, b in v])
        logs[k] = np.log(a)
        res[k] = dict(w50_point=round(w50, 3), w50_followup=d['w50_deg'], followup_ci95_200=d['w50_ci95'],
                      ci95_all=[round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)],
                      ci95_nonfailed=[round(float(np.percentile(a[~f], 2.5)), 3), round(float(np.percentile(a[~f], 97.5)), 3)] if (~f).sum() > 20 else None,
                      ratio_upper_to_lower=round(float(np.percentile(a, 97.5) / np.percentile(a, 2.5)), 1),
                      failed_share=round(float(f.mean()), 4), share_pinned_low=round(float((np.log(a) <= -7 + 1e-6).mean()), 4), share_pinned_high=round(float((np.log(a) >= 4.6 - 1e-6).mean()), 4),
                      point_inside_ci=bool(np.percentile(a, 2.5) <= w50 <= np.percentile(a, 97.5)))
        print(k, res[k], flush=True)
    lo, hi = min(res, key=lambda k: res[k]['w50_point']), max(res, key=lambda k: res[k]['w50_point'])
    diff = logs[hi] - logs[lo]
    p1 = 2 * min((diff <= 0).mean(), (diff >= 0).mean()); p1 = max(p1, 1 / B)
    out = dict(n_models_kept=int(len(idx)), resamples=B, seed=SEED, readouts=res,
               extreme_pair=dict(smallest=lo, largest=hi, log_ratio_mean=round(float(diff.mean()), 3), ci95_log_ratio=[round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)],
                                 p_two_sided=round(float(p1), 5), p_x21=round(float(min(1, 21 * p1)), 5)),
               test_p_for_BH=round(float(min(1, 21 * p1)), 5), note='hits held fixed when resampling (as followup.py); see tests/B4.md')
    common.dump('B4', out)


if __name__ == '__main__':
    main()
