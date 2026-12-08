#!/usr/bin/env python3
"""standards: the reference standards file that first_order.py reads. src: internal (open-weight models only).

For every model in records/replies: its family by weights (the root it sits within 45 deg of in records/impacts.csv,
else a family of its own), and the matrices of weight distances between models from the stored optics
(stretch: mean relative distance of the top-32 stretches; scale: mean |log2| ratio of w99), as in analyze_replies.py.

  python standards.py [--records records] [--out records/analysis/standards.json]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_replies as ar     # noqa: E402


def build(rec):
    M, fam = ar.load(rec), ar.families(rec)
    names = sorted(M)
    n = len(names)
    scale, stretch = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            sc, st, _ = ar.optics_dist(M[names[i]], M[names[j]])
            scale[i, j] = scale[j, i] = sc
            stretch[i, j] = stretch[j, i] = st
    return dict(src='internal', names=names,
                models=[dict(name=m, family=fam.get(m, 'own:' + m), answers='probe_probs' in M[m]) for m in names],
                mats=dict(stretch=stretch.round(6).tolist(), scale=scale.round(6).tolist()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', default='records')
    ap.add_argument('--out', default='records/analysis/standards.json')
    a = ap.parse_args()
    out = build(a.records)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'))
    print(len(out['names']), 'models;', len(set(m['family'] for m in out['models'])), 'families')
