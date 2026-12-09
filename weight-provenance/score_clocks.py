#!/usr/bin/env python3
"""score_clocks: every black-box clock scored against the open-weight standards (PROVENANCE_PLAN.md steps 0, 4a and 4).

src: internal · open-weight models only. Brigid Bernier and Claude (Anthropic), December 2026.

Reads records/clocks/*.npz (and records/clocks_twin/ for the second seed), the rows in records/parts/clocks-*.csv and
finetune-*.csv (weight angles on both rulers), and manifests/sample_v1.json (families by weights: the root a model sits
within 45 deg of, else a family of its own).

Readouts (each a matrix of distances between models, in degrees unless said):
  A_level            clock A: mean Bhattacharyya angle between answers on the shared probe lists
  A_bounce           clock A: distance between bounce profiles (how answers turn along a list)
  B_rare_k<K>        clock B after K undertrained tokens;  B_common_k<K>: the control, K common tokens
  C                  clock C: mean angle between unprompted distributions (stored vectors, renormalised)
  D_f<F>             clock D after F tokens of filler
  W_stretch          weights, from the stored optics (reference only)
For each: noise floor (bootstrap over probes; twins where both models have a second seed), Pi_noise, family score with a
bootstrap interval, whole-model-held-out family prediction (balanced accuracy, permutation p, bootstrap interval), the
Mantel test against A_level, the overlap of misassigned models with A_level (Jaccard), closure along the training
sequences, and the combination of A_level with the best other clock (McNemar).
Settings are chosen on one half of the families and reported on the other (split by family, fixed seed).

  python score_clocks.py [--records records] [--out records/analysis/clock_scores.json] [--perms 10000] [--boot 200]
"""
import argparse, csv, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_SEED = 20261208
MASS_FLAG = 0.5                      # a model with less mass than this on the numbers is kept but flagged
SEQUENCES = {'GPT-2 licence fine-tune': ['openai-community/gpt2', 'internal/gpt2-licences-step1', 'internal/gpt2-licences-step10', 'internal/gpt2-licences-step100'],
             'MiniLLM recipe': ['MiniLLM/init-gpt2-120M', 'MiniLLM/SFT-gpt2-120M', 'MiniLLM/MiniLLM-gpt2-120M']}


def unit(p):
    """Probabilities -> sqrt-probabilities of unit length."""
    s = np.sqrt(np.clip(np.asarray(p, np.float64), 0, None))
    return s / np.linalg.norm(s, axis=-1, keepdims=True)


def angles(dot):
    return np.degrees(np.arccos(np.clip(dot, -1, 1)))


class Level:
    """Mean Bhattacharyya angle. X: (models, probes, places, outcomes) of unit sqrt-probabilities."""

    def __init__(self, X):
        n, P, K, _ = X.shape
        self.cube = np.zeros((P, n, n), np.float32)                   # per probe: mean angle over places
        for k in range(K):
            self.cube += angles(np.einsum('ipk,jpk->pij', X[:, :, k], X[:, :, k], optimize=True)).astype(np.float32)
        self.cube /= K
        self.P = P

    def dist(self, idx=None):
        D = (self.cube if idx is None else self.cube[idx]).mean(0).astype(np.float64)
        np.fill_diagonal(D, 0)
        return D


class Bounce:
    """Distance between bounce profiles: the mean angle between neighbouring places, place by place."""

    def __init__(self, X):
        self.T = angles((X[:, :, :-1] * X[:, :, 1:]).sum(-1))         # (models, probes, places - 1)
        self.P = X.shape[1]

    def dist(self, idx=None):
        B = (self.T if idx is None else self.T[:, idx]).mean(1)
        return np.sqrt(((B[:, None] - B[None]) ** 2).sum(-1))


def family_score(D, fam):
    """The chance a same-family pair is closer than a pair from different families (1 perfect, 0.5 chance)."""
    fam = np.asarray(fam)
    iu = np.triu_indices(len(fam), 1)
    same = fam[iu[0]] == fam[iu[1]]
    a, b = D[iu][same], D[iu][~same]
    if not len(a) or not len(b):
        return None
    order = np.argsort(np.concatenate([a, b]), kind='mergesort')
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([a, b]))
    u = r[:len(a)].sum() - len(a) * (len(a) + 1) / 2                 # pairs (same, different) with same > different, ties half
    return float(1 - u / (len(a) * len(b)))


def boot_models(fn, n, rng, B):
    """Bootstrap over models; a model drawn twice is not paired with itself."""
    out = []
    for _ in range(B):
        pick = rng.integers(0, n, n)
        v = fn(pick)
        if v is not None:
            out.append(v)
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)] if out else None


def family_score_boot(D, fam, rng, B):
    fam = np.asarray(fam)

    def one(pick):
        Db, fb = D[np.ix_(pick, pick)].copy(), fam[pick]
        twice = pick[:, None] == pick[None, :]
        iu = np.triu_indices(len(pick), 1)
        keep = ~twice[iu]
        same = (fb[iu[0]] == fb[iu[1]])[keep]
        d = Db[iu][keep]
        a, b = d[same], d[~same]
        if not len(a) or not len(b):
            return None
        from scipy.stats import rankdata
        r = rankdata(np.concatenate([a, b]))
        return 1 - (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    return boot_models(one, len(fam), rng, B)


def held_out(D, fam):
    """Each model left out whole and given the family of its nearest other model. Only models whose family has another
    member can be right, so only they are scored. Returns (balanced accuracy, right/wrong per scored model, scored index)."""
    fam = np.asarray(fam)
    Dn = D.copy()
    np.fill_diagonal(Dn, np.inf)
    pred = fam[Dn.argmin(1)]
    counts = {f: int((fam == f).sum()) for f in set(fam)}
    scored = np.array([i for i in range(len(fam)) if counts[fam[i]] >= 2], dtype=int)
    if not len(scored):
        return None, np.array([], bool), scored
    right = pred[scored] == fam[scored]
    recall = [right[fam[scored] == f].mean() for f in sorted(set(fam[scored]))]
    return float(np.mean(recall)), right, scored


def held_out_stats(D, fam, rng, perms=1000, B=200):
    acc, right, scored = held_out(D, fam)
    if acc is None:
        return None
    fam = np.asarray(fam)
    hits = sum((held_out(D, rng.permutation(fam))[0] or 0) >= acc for _ in range(perms))

    def one(pick):
        pick = np.unique(pick)                                         # whole models, each once
        return held_out(D[np.ix_(pick, pick)], fam[pick])[0]
    return dict(balanced_accuracy=round(acc, 4), n_scored=int(len(scored)), n_families_scored=len(set(fam[scored])),
                chance=round(1 / max(1, len(set(fam))), 4), permutation_p=round((hits + 1) / (perms + 1), 5), ci95=boot_models(one, len(fam), rng, B),
                wrong=[int(i) for i in scored[~right]])


def mantel(A, Bm, perms, rng):
    """Spearman between two distance matrices, with a permutation test (models relabelled)."""
    from scipy.stats import rankdata
    n = len(A)
    iu = np.triu_indices(n, 1)
    ra = rankdata(A[iu]); ra = (ra - ra.mean()) / ra.std()
    RB = np.zeros((n, n))
    rb = rankdata(Bm[iu]); RB[iu] = (rb - rb.mean()) / rb.std(); RB = RB + RB.T
    r0 = float((ra * RB[iu]).mean())
    cnt = 0
    for _ in range(perms):
        p = rng.permutation(n)
        cnt += abs((ra * RB[np.ix_(p, p)][iu]).mean()) >= abs(r0)
    return round(r0, 4), round(float((cnt + 1) / (perms + 1)), 5)


def mcnemar(right_a, right_b):
    """Exact two-sided McNemar test on the models two predictions disagree about."""
    from scipy.stats import binomtest
    b, c = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    return dict(only_first_right=b, only_second_right=c, p=round(float(binomtest(b, b + c, 0.5).pvalue), 5) if b + c else 1.0)


def load(rec):
    man = json.load(open(os.path.join(HERE, 'manifests', 'sample_v1.json')))
    meta = {m['repo']: m for m in man['models']}
    rows = {}
    for f in sorted(glob.glob(os.path.join(rec, 'parts', 'clocks-*.csv')) + glob.glob(os.path.join(rec, 'parts', 'finetune-*.csv'))):
        for r in csv.DictReader(open(f, newline='')):
            if str(r.get('seed', '0')) in ('0', ''):
                rows[r['repo']] = r
    M = {}
    for f in sorted(glob.glob(os.path.join(rec, 'clocks', '*.npz'))):
        name = os.path.basename(f)[:-4].replace('__', '/', 1)
        if name == 'clock_c_gpt2_full':
            continue
        z = np.load(f, allow_pickle=False)
        if 'probe_probs' in z.files and 'c_sqrt' in z.files:
            M[name] = z
    T = {}
    for f in sorted(glob.glob(os.path.join(rec, 'clocks_twin', '*.npz'))):
        z = np.load(f, allow_pickle=False)
        if 'probe_probs' in z.files:
            T[os.path.basename(f)[:-4].replace('__', '/', 1)] = z
    names = sorted(M)

    def family(m):
        if m.startswith('internal/gpt2-licences'):
            return 'openai-gpt2'
        x = meta.get(m, {})
        return x['root'] if x.get('root') and (x.get('root_deg') is not None and x['root_deg'] < 45) else 'own:' + m
    return names, M, T, [family(m) for m in names], rows, meta


def readouts(Z, names):
    """name -> readout object, from a dict model -> npz. Only settings every model has."""
    R = {}
    get = lambda key: np.stack([unit(Z[m][key]) for m in names])
    R['A_level'] = Level(get('probe_probs'))
    R['A_bounce'] = Bounce(get('probe_probs'))
    keys = sorted(k for k in Z[names[0]].files if k.startswith(('b_rare_k', 'b_common_k', 'd_f')) and not k.endswith(('_mass', '_tok')))
    for k in keys:
        if all(k in Z[m].files for m in names):
            R[('B_' + k[2:]) if k.startswith('b_') else ('D_' + k[2:])] = Level(get(k))
    C = np.stack([Z[m]['c_sqrt'].astype(np.float64) for m in names])
    C /= np.linalg.norm(C, axis=-1, keepdims=True)
    R['C'] = Level(C[:, :, None, :])                                   # contexts play the part of probes
    return R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', default=os.path.join(HERE, 'records'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--perms', type=int, default=10000)
    ap.add_argument('--boot', type=int, default=200)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(7)
    names, M, T, fam, rows, meta = load(a.records)
    n = len(names)
    num = lambda x: float(x) if x not in (None, '') else None
    mass = {m: num(rows.get(m, {}).get('mass_probe')) for m in names}
    flagged = [m for m in names if mass[m] is not None and mass[m] < MASS_FLAG]
    R = readouts(M, names)
    D = {k: r.dist() for k, r in R.items()}
    out = dict(src='internal', models=names, families=fam, n_models=n, family_sizes={f: fam.count(f) for f in sorted(set(fam))},
               flagged_low_mass=flagged, mass_flag=MASS_FLAG, readouts={})
    # ---- split by family: tune on one half, report on the other
    fams = sorted(set(fam))
    order = np.random.default_rng(SPLIT_SEED).permutation(len(fams))
    big = [f for f in fams if fam.count(f) >= 2]
    tune_f = set(big[::2]) | set(f for i, f in enumerate(fams) if f not in big and order[i] % 2 == 0)
    half = np.array([f in tune_f for f in fam])
    out['split'] = dict(seed=SPLIT_SEED, tune_families=sorted(tune_f), report_families=sorted(set(fams) - tune_f), n_tune=int(half.sum()), n_report=int((~half).sum()))
    # ---- noise floor: bootstrap over probes, and twins
    iu = np.triu_indices(n, 1)
    boots = {k: np.array([r.dist(rng.integers(0, r.P, r.P))[iu] for _ in range(a.boot)]) for k, r in R.items()}
    se = {k: b.std(0, ddof=1) for k, b in boots.items()}
    tw = [m for m in names if m in T]
    twin_sd = {}
    if len(tw) >= 3:
        R1 = readouts(T, tw)
        ix = [names.index(m) for m in tw]
        ju = np.triu_indices(len(tw), 1)
        for k in R:
            if k in R1 and k != 'C':                                   # clock C has no draw: its twin is the same reading
                d0, d1 = D[k][np.ix_(ix, ix)][ju], R1[k].dist()[ju]
                twin_sd[k] = float(np.sqrt(((d0 - d1) ** 2).mean() / 2))
    # ---- scores
    for k in R:
        rep = np.flatnonzero(~half)
        r = dict(noise=dict(boot_se_median=round(float(np.median(se[k])), 5), twin_sd=round(twin_sd[k], 5) if k in twin_sd else None,
                            pi_noise_median=round(float(np.median(D[k][iu] / np.maximum(twin_sd.get(k, 0), se[k]).clip(1e-12))), 2)),
                 family_score=dict(all=family_score(D[k], fam), ci95=family_score_boot(D[k], fam, rng, a.boot),
                                   tune_half=family_score(D[k][np.ix_(half, half)], list(np.array(fam)[half])),
                                   report_half=family_score(D[k][np.ix_(rep, rep)], list(np.array(fam)[rep])),
                                   report_half_ci95=family_score_boot(D[k][np.ix_(rep, rep)], np.array(fam)[rep], rng, a.boot)),
                 held_out=held_out_stats(D[k], fam, rng, perms=min(a.perms, 1000), B=a.boot))
        if k != 'A_level':
            rho, p = mantel(D['A_level'], D[k], a.perms, rng)
            wa, wk = set(out['readouts']['A_level']['held_out']['wrong']) if out['readouts']['A_level']['held_out'] else set(), set(r['held_out']['wrong']) if r['held_out'] else set()
            r['against_A_level'] = dict(spearman=rho, mantel_p=p, error_correlation=round(float(np.corrcoef((boots[k] - boots[k].mean(0)).ravel(), (boots['A_level'] - boots['A_level'].mean(0)).ravel())[0, 1]), 4) if R[k].P == R['A_level'].P else None,
                                        jaccard_misassigned=round(len(wa & wk) / len(wa | wk), 4) if wa | wk else None, misassigned_both=len(wa & wk), misassigned_either=len(wa | wk))
        out['readouts'][k] = r
    # ---- the rare-token claim: rare preambles sort families better than common ones
    out['clock_B_claim'] = {k[len('B_rare_'):]: dict(rare=out['readouts'][k]['family_score']['all'], common=out['readouts'].get('B_common_' + k[len('B_rare_'):], {}).get('family_score', {}).get('all'))
                            for k in R if k.startswith('B_rare_')}
    # ---- closure: degrees of answer per degree of weight, along the training sequences (whole-model ruler)
    clo = {}
    for label, seq in SEQUENCES.items():
        if not all(m in names for m in seq):
            continue
        i0, steps = names.index(seq[0]), []
        for m in seq[1:]:
            j = names.index(m)
            w = num(rows.get(m, {}).get('deg_all_gpt2')) if seq[0] == 'openai-community/gpt2' else None
            steps.append(dict(model=m, from_=seq[0], weights_deg_all=w, clocks={k: round(float(D[k][i0, j]), 4) for k in R},
                              per_degree={k: round(float(D[k][i0, j] / w), 2) for k in R} if w else None))
        clo[label] = steps
    out['closure'] = clo
    # ---- dose: among GPT-2's own descendants, does a clock's angle from GPT-2 rise with the weight angle from GPT-2?
    if 'openai-community/gpt2' in names:
        from scipy.stats import spearmanr
        g = names.index('openai-community/gpt2')
        wdeg = np.array([num(rows.get(m, {}).get('deg_all_gpt2')) if num(rows.get(m, {}).get('deg_all_gpt2')) is not None else np.nan for m in names])
        sel = np.array([f == 'openai-gpt2' and i != g and wdeg[i] > 0 for i, f in enumerate(fam)])
        if sel.sum() >= 5:
            out['dose'] = dict(n=int(sel.sum()), weights_deg_all_quartiles=[round(float(x), 4) for x in np.nanpercentile(wdeg[sel], [0, 25, 50, 75, 100])],
                               note='GPT-2 small descendants with a weight angle above 0; Spearman of the weight angle (whole model) with each clock\'s angle from GPT-2',
                               readouts={k: dict(spearman=round(float(spearmanr(wdeg[sel], D[k][g][sel])[0]), 4), median_clock_deg=round(float(np.median(D[k][g][sel])), 3),
                                                 median_deg_per_weight_deg=round(float(np.median(D[k][g][sel] / wdeg[sel])), 2)) for k in R})
    # ---- combination: A_level alone, the best other clock alone, both together
    others = [k for k in R if not k.startswith('A_') and out['readouts'][k]['held_out']]
    if others and out['readouts']['A_level']['held_out']:
        best = max(others, key=lambda k: out['readouts'][k]['family_score']['tune_half'] or 0)      # chosen on the tuning half
        z = lambda X: X / X[iu].std()
        both = z(D['A_level']) + z(D[best])
        _, ra, sc = held_out(D['A_level'], fam)
        _, rb, _ = held_out(D[best], fam)
        acc, rj, _ = held_out(both, fam)
        out['combination'] = dict(best_other=best, chosen_on='family score on the tuning half', balanced_accuracy=dict(A_level=out['readouts']['A_level']['held_out']['balanced_accuracy'],
                                  best_other=out['readouts'][best]['held_out']['balanced_accuracy'], both=round(acc, 4)),
                                  family_score_both=family_score(both, fam), mcnemar_both_vs_A=mcnemar(rj, ra), mcnemar_both_vs_best=mcnemar(rj, rb))
    path = a.out or os.path.join(a.records, 'analysis', 'clock_scores.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, 'w'), indent=1)
    return out


if __name__ == '__main__':
    o = main()
    print('%d models, families %s' % (o['n_models'], o['family_sizes']))
    for k, r in o['readouts'].items():
        h = r['held_out'] or {}
        print('%-16s family score %s %s  report half %s | held out %s (p %s) | vs A: %s' % (
            k, r['family_score']['all'] and round(r['family_score']['all'], 3), r['family_score']['ci95'], r['family_score']['report_half'] and round(r['family_score']['report_half'], 3),
            h.get('balanced_accuracy'), h.get('permutation_p'), r.get('against_A_level')))
