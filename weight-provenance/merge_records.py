#!/usr/bin/env python3
# Merges the part files into the two record files and adds the measured call. src: internal.
import csv, glob, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'records')


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def call(r):
    """Measured lineage against the reference used, and the kind of change."""
    if r.get('status') != 'read':
        return '', ''
    d, same = num(r.get('deg_blocks_med')), num(r.get('same')) or 0.0
    if d is None:
        return '', ''
    if same >= 0.999999:
        lin = 'identical'
    elif d < 45:
        lin = 'descendant'
    elif d < 80:
        lin = 'distant'
    else:
        lin = 'unrelated'
    kind = ''
    if lin in ('descendant', 'identical'):
        f16, bf16, tz13 = num(r.get('f16_exact')) or 0, num(r.get('bf16_exact')) or 0, num(r.get('tz13')) or 0
        rank, noise = num(r.get('rank_med')), num(r.get('noise_rank_med'))
        if lin == 'identical':
            kind = 'same weights'
        elif f16 > 0.99:
            kind = '16-bit copy'
        elif bf16 > 0.99:
            kind = 'bf16 copy'
        elif rank is not None and noise and rank < 0.5 * noise:
            kind = 'training' + (', through 16-bit' if tz13 > 0.99 else '')
        elif rank is not None:
            kind = 'broad change'
    return lin, kind


def main():
    sweep, impacts = {}, {}
    cols_s, cols_i = None, None
    for p in sorted(glob.glob(os.path.join(R, 'parts', '*.csv'))):
        rows = list(csv.DictReader(open(p, newline='')))
        if not rows:
            continue
        if 'impact' in rows[0]:
            cols_i = cols_i or list(rows[0].keys())
            for r in rows:
                impacts[(r['repo'], r['impact'])] = r
        else:
            cols_s = cols_s or list(rows[0].keys())
            for r in rows:
                sweep[(r['repo'], r.get('sha', ''))] = r
    if sweep:
        cols = cols_s[:17] + ['lineage', 'kind'] + cols_s[17:]
        with open(os.path.join(R, 'records.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            for k in sorted(sweep, key=lambda k: -(num(sweep[k].get('downloads')) or 0)):
                r = dict(sweep[k])
                r['lineage'], r['kind'] = call(r)
                w.writerow(r)
    if impacts:
        with open(os.path.join(R, 'impacts.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols_i, extrasaction='ignore')
            w.writeheader()
            for k in sorted(impacts):
                w.writerow(impacts[k])
    print('records.csv: %d models; impacts.csv: %d rows' % (len(sweep), len(impacts)))


if __name__ == '__main__':
    sys.exit(main())
