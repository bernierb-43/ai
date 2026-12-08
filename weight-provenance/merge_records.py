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


def union(cols, more):
    """Columns in order of first appearance, so files written by different versions of the code merge by name."""
    for c in more:
        if c not in cols:
            cols.append(c)
    return cols


def later(table, key, row):
    """Keep the most recent reading of the same thing (a model read again replaces its earlier row)."""
    if key not in table or (row.get('when') or '') >= (table[key].get('when') or ''):
        table[key] = row


def test_of(impact):
    """Which version of the training test a row belongs to, and whether it should be used."""
    if impact.startswith(('text3:', 'match3:')):
        return 'v3', ''
    if impact.startswith('text:'):
        return 'v2', 'retired: the text was too short to be learned; read as disturbance only' if impact != 'text:numbers' else 'retired name; this load was learned'
    if impact.startswith('match:'):
        return 'v2', 'retired: the stop rule overshot, so gains are not equal'
    return 'v1', ''


def main():
    sweep, impacts = {}, {}
    cols_s, cols_i = [], []
    for p in sorted(glob.glob(os.path.join(R, 'parts', '*.csv'))):
        with open(p, newline='') as f:
            rd = csv.reader(f)
            head = next(rd, None)
            raw = list(rd)
        if not head or not raw:
            continue
        bad = [i + 2 for i, r in enumerate(raw) if len(r) != len(head)]
        if bad:
            sys.exit('%s: line %d does not fit the header; repair the file before merging' % (p, bad[0]))
        rows = [dict(zip(head, r)) for r in raw]
        if 'impact' in head:
            union(cols_i, head)
            for r in rows:
                later(impacts, (r['repo'], r['impact']), r)
        else:
            union(cols_s, head)
            for r in rows:
                later(sweep, (r['repo'], r.get('sha', '')), r)
    if sweep:
        cols = cols_s[:17] + ['lineage', 'kind'] + cols_s[17:]
        with open(os.path.join(R, 'records.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore', restval='')
            w.writeheader()
            for k in sorted(sweep, key=lambda k: -(num(sweep[k].get('downloads')) or 0)):
                r = dict(sweep[k])
                r['lineage'], r['kind'] = call(r)
                w.writerow(r)
    if impacts:
        cols = cols_i[:3] + ['test', 'use'] + cols_i[3:]
        with open(os.path.join(R, 'impacts.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore', restval='')
            w.writeheader()
            for k in sorted(impacts):
                r = dict(impacts[k])
                r['test'], r['use'] = test_of(r['impact']) if r['impact'] else ('', '')
                w.writerow(r)
    print('records.csv: %d models; impacts.csv: %d rows' % (len(sweep), len(impacts)))


if __name__ == '__main__':
    sys.exit(main())
