"""B11: pairwise weight angles from the specimen PNGs; validation, partial Mantel with the real control, matched-dose comparison.
See audit/tests/B11.md (pre-registered). src: internal."""
import glob, json, os, re, struct, zlib
import numpy as np
from scipy.stats import spearmanr, rankdata
import common
import b3_partial_mantel as b3
import specimens as spec   # png_planes_f16

WP = common.WP
GPT2 = 'openai-community/gpt2'
READ = common.READOUTS


def decode_png(b):
    """Inverse of specimens.png_planes_f16: PNG bytes -> float64 array."""
    assert b[:8] == b'\x89PNG\r\n\x1a\n'
    p, meta, idat = 8, None, b''
    while p < len(b):
        n = struct.unpack('>I', b[p:p + 4])[0]; t = b[p + 4:p + 8]; d = b[p + 8:p + 8 + n]; p += 12 + n
        if t == b'IHDR': w, h = struct.unpack('>II', d[:8])
        elif t == b'tEXt': meta = json.loads(d.split(b'\x00', 1)[1])
        elif t == b'IDAT': idat += d
    rows, cols, pow2 = meta['rows'], meta['cols'], meta['pow2']
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, cols + 1)
    assert (raw[:, 0] == 0).all() and h == 2 * rows                      # filter type 0 only, as written
    img = raw[:, 1:].astype(np.uint16)
    u = (img[:rows] << 8) | img[rows:]
    return u.astype(np.uint16).view(np.float16).astype(np.float64) / 2.0 ** pow2


def roundtrip_check():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(7, 5)) * 3; a[0, 0] = 0
    q = np.asarray(a, np.float32)
    m = float(np.abs(q).max()); pow2 = max(-20, min(20, int(np.floor(np.log2(30000.0 / m)))))
    expect = (q * np.float32(2.0 ** pow2)).astype(np.float16).astype(np.float64) / 2.0 ** pow2   # what the encoding stores
    got = decode_png(spec.png_planes_f16(a, {'name': 't'}))
    assert got.shape == a.shape and np.array_equal(got, expect), 'decoder does not round-trip'
    assert np.abs(got - a).max() < 3e-3 * np.abs(a).max()                                      # f16 rounding only


def unit_angle(u, v):
    """Angle in degrees between vectors, 2 arcsin(|u^ - v^|/2): stable near 0."""
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v)
    return float(np.degrees(2 * np.arcsin(min(1.0, np.linalg.norm(u - v) / 2))))


def load_specimens():
    S = {}
    for f in sorted(glob.glob(os.path.join(WP, 'records', 'specimens', '*', 'specimen.json'))):
        s = json.load(open(f)); d = os.path.dirname(f)
        mats = [decode_png(open(os.path.join(d, t['file']), 'rb').read()) for t in s['tensors']]
        assert all(list(m.shape) == t['shape'] for m, t in zip(mats, s['tensors']))
        S[s['repo']] = dict(key=(s['layers'], tuple(tuple(t['shape']) for t in s['tensors'])), mats=[m.ravel() for m in mats])
    return S


def pair_angles(S, models, which):
    """Matrix of angles (nan if not comparable). which: 'cat3', 'cat2' (wpe+h.0), or matrix index 0..2."""
    n = len(models); A = np.full((n, n), np.nan)
    sel = lambda m: (np.concatenate(S[m]['mats'][:2]) if which == 'cat2' else np.concatenate(S[m]['mats']) if which == 'cat3' else S[m]['mats'][which])
    V = [sel(m) / np.linalg.norm(sel(m)) for m in models]
    for i in range(n):
        A[i, i] = 0
        for j in range(i + 1, n):
            ok = S[models[i]]['key'] == S[models[j]]['key'] if which in ('cat3', 1, 2) else S[models[i]]['key'][1][:2] == S[models[j]]['key'][1][:2]
            if which == 0: ok = S[models[i]]['key'][1][0] == S[models[j]]['key'][1][0]
            if ok: A[i, j] = A[j, i] = np.degrees(2 * np.arcsin(min(1.0, np.linalg.norm(V[i] - V[j]) / 2)))
    return A


def validation(S, rng, boot=2000):
    AM = json.load(open(os.path.join(WP, 'records', 'analysis', 'angles.json')))['models']
    models = [m for m in S if m in AM and (AM[m].get('weights') or {}).get('deg_all_gpt2') is not None and m != GPT2 and S[m]['key'] == S[GPT2]['key']]
    whole = np.array([AM[m]['weights']['deg_all_gpt2'] for m in models])
    out = dict(n=len(models), whole_range_deg=[round(float(whole.min()), 4), round(float(whole.max()), 4)])
    for lab, sel in [('concat3', lambda m: np.concatenate(S[m]['mats'])), ('wpe', lambda m: S[m]['mats'][0]), ('h0_attn_c_proj', lambda m: S[m]['mats'][1]), ('h11_attn_c_proj', lambda m: S[m]['mats'][2])]:
        g = sel(GPT2); x = np.array([unit_angle(sel(m), g) for m in models])
        r = spearmanr(x, whole)[0]
        bs = []
        for _ in range(boot):
            i = rng.integers(0, len(x), len(x)); bs.append(spearmanr(x[i], whole[i])[0])
        pos = x > 0
        out[lab] = dict(spearman=round(float(r), 4), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                        median_ratio_specimen_over_whole=round(float(np.median(x[pos] / whole[pos])), 4), n_specimen_zero=int((~pos).sum()))
        if lab == 'concat3': out['_x'], out['_whole'], out['_models'] = x.tolist(), whole.tolist(), models
    c = out['concat3']
    out['accepted'] = bool(c['spearman'] >= 0.90 and c['ci95'][0] >= 0.80)
    return out


def matched_dose(Dm, S_, g, boot, rng, nbin=6, min_pair=20):
    """Dm answer distance, S_ same-family (GPT-2 small both) pair matrix, g angle; pairs: same (both GPT-2 small) or one GPT-2 small + one other.
    Returns point, bootstrap CI of mean (same - diff) over bins and P(same closer)."""
    n = Dm.shape[0]; iu = np.triu_indices(n, 1)
    gv, sv, dv = g[iu], S_[iu], Dm[iu]
    keep = np.isfinite(gv) & (sv >= 0)                               # sv: 1 same, 0 diff, -1 excluded pair
    lo = max(gv[keep & (sv == 1)].min(), gv[keep & (sv == 0)].min()); hi = min(gv[keep & (sv == 1)].max(), gv[keep & (sv == 0)].max())
    win = keep & (gv >= lo) & (gv <= hi)
    edges = np.quantile(gv[win], np.linspace(0, 1, nbin + 1)); edges[0] -= 1e-9; edges[-1] += 1e-9
    def stat(G, SV, DV, ok):
        d, p = [], []
        for b in range(nbin):
            m = ok & (G > edges[b]) & (G <= edges[b + 1]); a, c = DV[m & (SV == 1)], DV[m & (SV == 0)]
            if len(a) >= min_pair and len(c) >= min_pair:
                d.append(a.mean() - c.mean()); p.append((a[:, None] < c[None]).mean() + 0.5 * (a[:, None] == c[None]).mean())
        return (np.mean(d), np.mean(p), len(d)) if d else (np.nan, np.nan, 0)
    d0, p0, nb = stat(gv, sv, dv, win)
    bd, bp = [], []
    for _ in range(boot):
        pick = rng.integers(0, n, n); A, B_ = pick[iu[0]], pick[iu[1]]; ok = A != B_
        G, SV, DV = g[A, B_], S_[A, B_], Dm[A, B_]
        r = stat(G, SV, DV, ok & np.isfinite(G) & (SV >= 0) & (G >= lo) & (G <= hi))
        if np.isfinite(r[0]): bd.append(r[0]); bp.append(r[1])
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    cnt = [[int((win & (sv == k) & (gv > edges[b]) & (gv <= edges[b + 1])).sum()) for b in range(nbin)] for k in (1, 0)]
    return dict(mean_diff_deg=round(float(d0), 4), ci95=ci(bd), p_same_closer=round(float(p0), 4), p_same_closer_ci95=ci(bp), n_bins_used=nb,
                g_window_deg=[round(float(lo), 3), round(float(hi), 3)], bin_edges_deg=[round(float(e), 3) for e in edges], n_same_per_bin=cnt[0], n_diff_per_bin=cnt[1], n_boot_ok=len(bd))


def mantel_subset(names, fam, D, A, label, perms, boot):
    ok = np.isfinite(A).all(1)
    size = {f: int(((fam == f) & ok).sum()) for f in set(fam)}
    idx = np.flatnonzero(ok & np.array([size[f] > 1 for f in fam]))
    f = fam[idx]; Asub = A[np.ix_(idx, idx)]; Sm = (f[:, None] == f[None, :]).astype(float)
    res = {k: b3.run(D[k][np.ix_(idx, idx)], Sm, Asub, Asub, perms, boot, np.random.default_rng(31)) for k in READ}
    for r in res.values(): r.pop('partial_r_upper_bound_proxy')
    res['_min_p_x6'] = round(min(1.0, 6 * min(r['perm_p'] for r in res.values())), 5)
    return dict(label=label, families={x: int((f == x).sum()) for x in sorted(set(f))}, readouts=res), idx


def main(perms=5000, boot=1000):
    roundtrip_check(); b3.selfcheck()
    names, fam, D, w, _ = common.load()
    S = load_specimens()
    rng = np.random.default_rng(20261211)
    val = validation(S, rng)
    out = dict(note='B11; see tests/B11.md', n_specimens=len(S), validation={k: v for k, v in val.items() if not k.startswith('_')},
               validation_points=dict(models=val['_models'], specimen_deg=val['_x'], whole_model_deg=val['_whole']), perms=perms, boot=boot)
    if not val['accepted']:
        out['stopped'] = 'validation failed (Spearman point < 0.90 or lower bound < 0.80); no Mantel run'; out['test_p_for_BH'] = 1.0
        common.dump('B11', out); return out
    have = np.array([n in S for n in names]); nm = [n if h else None for n, h in zip(names, have)]
    sub = np.flatnonzero(have)
    # primary: 12-layer 768-wide, concatenated ruler
    ref = S[GPT2]['key']; prim = np.array([i for i in sub if S[names[i]]['key'] == ref])
    pm = [names[i] for i in prim]
    A3 = pair_angles(S, pm, 'cat3')
    fam_p, Dp = fam[prim], {k: D[k][np.ix_(prim, prim)] for k in READ}
    m1, idx1 = mantel_subset(pm, fam_p, Dp, A3, 'primary: concat3, 12-layer 768-wide', perms, boot)
    # sensitivity: 2-matrix ruler on all 768-wide
    wide = np.array([i for i in sub if S[names[i]]['key'][1][0] == (1024, 768) and S[names[i]]['key'][1][1] == (768, 768)])
    wm = [names[i] for i in wide]
    A2 = pair_angles(S, wm, 'cat2')
    m2, _ = mantel_subset(wm, fam[wide], {k: D[k][np.ix_(wide, wide)] for k in READ}, A2, 'sensitivity: wpe+h.0 ruler, all 768-wide', perms, boot)
    out['partial_mantel'] = dict(primary=m1, sensitivity=m2)
    # matched dose, on the primary set
    fp = fam_p[idx1]; Am = A3[np.ix_(idx1, idx1)]; small = (fp == 'openai-gpt2')
    Sx = np.where(small[:, None] & small[None, :], 1.0, np.where(small[:, None] ^ small[None, :], 0.0, -1.0))
    out['matched_dose'] = {k: matched_dose(Dp[k][np.ix_(idx1, idx1)], Sx, Am, boot, np.random.default_rng(37)) for k in READ}
    iu = np.triu_indices(len(idx1), 1); same_any = (fp[:, None] == fp[None, :])[iu]       # for the figure (A level distances only)
    out['pairs_A_level'] = dict(angle_deg=np.round(Am[iu], 3).tolist(), answer_deg=np.round(Dp['A_level'][np.ix_(idx1, idx1)][iu], 3).tolist(), same_family=same_any.astype(int).tolist())
    out['matched_dose_note'] = 'same = both GPT-2 small; different = one GPT-2 small and one other family; negative mean_diff = same-family closer'
    out['corr_same_vs_angle_spearman'] = round(float(spearmanr(Am[np.triu_indices(len(idx1), 1)], (fp[:, None] == fp[None, :])[np.triu_indices(len(idx1), 1)])[0]), 4)
    # per-matrix angle Mantel is not run (pre-registration): per-matrix angles for the validation only
    out['test_p_for_BH'] = m1['readouts']['_min_p_x6']
    common.dump('B11', out)
    return out


if __name__ == '__main__':
    o = main()
    print(json.dumps(o['validation'], indent=1))
    if 'stopped' in o: print(o['stopped'])
    else:
        for lab in ('primary', 'sensitivity'):
            s = o['partial_mantel'][lab]; print(s['label'], s['families'])
            for k in READ: r = s['readouts'][k]; print(' ', k, r['partial_r'], r['ci95'], r['perm_p'], r['unadjusted_r'], r['corr_same_vs_proxy'], r['overlap'])
            print(' minp x6', s['readouts']['_min_p_x6'])
        for k, v in o['matched_dose'].items(): print(k, {x: v[x] for x in ('mean_diff_deg', 'ci95', 'p_same_closer', 'p_same_closer_ci95', 'n_bins_used', 'g_window_deg', 'n_same_per_bin', 'n_diff_per_bin')})
    print('BH p', o['test_p_for_BH'])
