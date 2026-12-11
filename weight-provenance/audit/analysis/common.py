"""Shared loader for audit tests B3-B5 (src: internal, open-weight only). Reuses score_clocks.load/readouts."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
WP = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, WP)
import score_clocks as sc

READOUTS = ['A_level', 'A_bounce', 'B_rare_k8', 'B_common_k8', 'C', 'D_f600']
OUTDIR = os.path.join(WP, 'records', 'audit')


def load():
    """names, families, distance matrices (deg) per readout, weight angle to own root (deg, nan if unknown)."""
    names, M, T, fam, rows, meta = sc.load(os.path.join(WP, 'records'))
    cs = json.load(open(os.path.join(WP, 'records', 'analysis', 'clock_scores.json')))
    assert names == cs['models'] and fam == cs['families']
    R = sc.readouts(M, names)
    D = {k: R[k].dist() for k in READOUTS}
    AM = json.load(open(os.path.join(WP, 'records', 'analysis', 'angles.json')))['models']
    w, wg = [], []
    for m in names:
        wt = AM.get(m, {}).get('weights') or {}
        v = wt.get('deg_all_root'); g = wt.get('deg_all_gpt2')
        w.append(np.nan if (v if v is not None else g) is None else float(v if v is not None else g))
        wg.append(np.nan if g is None else float(g))
    return names, np.array(fam), D, np.array(w), np.array(wg)


def dump(name, obj):
    obj = dict(src='internal', **obj)
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(obj, open(os.path.join(OUTDIR, name + '.json'), 'w'), indent=1)
