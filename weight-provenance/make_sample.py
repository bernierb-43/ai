#!/usr/bin/env python3
"""make_sample: the wider sample of PROVENANCE_PLAN.md step 3, drawn from the sweep records. src: internal.

A seeded, stratified draw of about 200 open-weight models from records/records.csv (models the sweep read):
  roots        the roots themselves (roots.json);
  standards    the 27 models already read for replies (records/replies), kept so earlier results carry over;
  gpt2         descendants of openai-community/gpt2 that keep GPT-2's vocabulary (within 45 deg of it, 50,257 to 50,259
               token rows): N_GPT2 models spread evenly over bins of their angle to the root, so near copies and far
               descendants are both there. (All of them would be about 785.)
  other        up to 10 descendants of each other root (within 45 deg of it).
Files over MAX_MB are left out: a runner cannot hold such a model, its root and the training copy at once.
The draw orders candidates by a seeded hash of the name (as the sweep's random draw does), so it is the same everywhere.
The 20 twins (second seed) are the standards that give answers plus a seeded draw of GPT-2 descendants.

  python make_sample.py [--out manifests/sample_v1.json] [--requests DIR]     # DIR: write the request files there
"""
import argparse, csv, glob, json, os, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, N_GPT2, N_OTHER, N_TWIN, MAX_MB, PER_REQUEST = 20261208, 110, 10, 20, 4000, 8
GPT2 = 'openai-community/gpt2'
BINS = [0, 1e-9, 0.1, 0.3, 1, 3, 10, 20, 45]          # angle to the root, degrees (the first bin is exact copies)


def num(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'manifests', 'sample_v1.json'))
    ap.add_argument('--requests')
    a = ap.parse_args()
    key = lambda repo: zlib.crc32(('%s:%s' % (SEED, repo)).encode())
    roots = json.load(open(os.path.join(HERE, 'roots.json')))
    root_repo = {r['id']: r['repo'] for r in roots}
    rows = {}
    for r in csv.DictReader(open(os.path.join(HERE, 'records', 'records.csv'), newline='')):
        if r['status'] == 'read':
            rows[r['repo']] = r
    standards = sorted(os.path.basename(f)[:-4].replace('__', '/', 1) for f in glob.glob(os.path.join(HERE, 'records', 'replies', '*.npz')))
    picked, skipped = {}, []

    def add(repo, stratum):
        r = rows.get(repo, {})
        if num(r.get('size_mb'), 0) > MAX_MB:
            skipped.append(dict(repo=repo, stratum=stratum, why='file of %.0f MB is over %d MB' % (num(r['size_mb']), MAX_MB)))
            return False
        if repo not in picked:
            picked[repo] = dict(repo=repo, stratum=stratum, root=r.get('best_root') or None, root_repo=root_repo.get(r.get('best_root')),
                                root_deg=num(r.get('best_root_deg')), vocab_rows=int(num(r.get('vocab_rows'), 0)), ctx_rows=int(num(r.get('ctx_rows'), 0)),
                                size_mb=num(r.get('size_mb')), sha=r.get('sha') or None, in_sweep=bool(r))
        return True

    for r in roots:
        add(r['repo'], 'root')
    for m in standards:
        add(m, 'standard')
    near = lambda r: r.get('best_root') and num(r.get('best_root_deg'), 99) < 45 and r['repo'] != root_repo.get(r['best_root'])
    cand = sorted((r for r in rows.values() if near(r) and r['best_root'] == 'openai-gpt2' and r['vocab_rows'] in ('50257', '50258', '50259')),
                  key=lambda r: key(r['repo']))
    bins = [[r for r in cand if lo <= num(r['best_root_deg']) < hi] for lo, hi in zip(BINS[:-1], BINS[1:])]
    counts, got, i = [len(b) for b in bins], 0, 0
    while got < N_GPT2 and any(len(b) > i for b in bins):              # one from each bin in turn, so the bins fill evenly
        for b in bins:
            if len(b) > i and got < N_GPT2 and b[i]['repo'] not in picked and add(b[i]['repo'], 'gpt2'):
                got += 1
        i += 1
    for rid in sorted(root_repo):
        if rid == 'openai-gpt2':
            continue
        n = 0
        for r in sorted((r for r in rows.values() if near(r) and r['best_root'] == rid), key=lambda r: key(r['repo'])):
            if n >= N_OTHER:
                break
            if r['repo'] not in picked and add(r['repo'], 'other'):
                n += 1
    models = sorted(picked.values(), key=lambda m: (m['root'] or '', m['repo']))
    answers = lambda m: m['vocab_rows'] in (50257, 50258, 50259)
    twins = [m['repo'] for m in models if m['stratum'] in ('root', 'standard') and answers(m)]
    twins = sorted(twins, key=key)[:N_TWIN - 6] if len(twins) > N_TWIN - 6 else twins
    for must in [GPT2] + [r['repo'] for r in roots if r['id'].startswith('crfm')][:2]:      # GPT-2 and two unrelated seeds are always twinned
        if must not in twins:
            twins.append(must)
    for m in sorted((m for m in models if m['stratum'] == 'gpt2'), key=lambda m: key(m['repo'])):
        if len(twins) >= N_TWIN:
            break
        twins.append(m['repo'])
    out = dict(src='internal', seed=SEED, rule=__doc__.split('\n\n')[1], bins_deg=BINS, gpt2_candidates_per_bin=counts,
               n=len(models), by_stratum={s: sum(m['stratum'] == s for m in models) for s in ('root', 'standard', 'gpt2', 'other')},
               expected_answers=sum(answers(m) for m in models), twins=sorted(twins), skipped=skipped, models=models)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('%d models: %s; %d expected to give answers; %d twins; %d left out for size' % (out['n'], out['by_stratum'], out['expected_answers'], len(twins), len(skipped)))
    print('GPT-2 descendants per angle bin (candidates):', counts)
    if a.requests:
        os.makedirs(a.requests, exist_ok=True)
        refs = {m['repo']: m['root_repo'] for m in models if m['root_repo'] and m['root_repo'] != m['repo']}
        ids = [m['repo'] for m in models]                              # already grouped by root, so a root is read once per request
        for j in range(0, len(ids), PER_REQUEST):
            part = ids[j:j + PER_REQUEST]
            json.dump(dict(task='clocks', ids=part, refs={k: refs[k] for k in part if k in refs}, seed=0, est_seconds=300, max_seconds=3300),
                      open(os.path.join(a.requests, 'clocks-%02d.json' % (j // PER_REQUEST)), 'w'))
        tw = [m for m in ids if m in set(twins)]
        for j in range(0, len(tw), PER_REQUEST):
            part = tw[j:j + PER_REQUEST]
            json.dump(dict(task='clocks', ids=part, refs={k: refs[k] for k in part if k in refs}, seed=1, est_seconds=300, max_seconds=3300),
                      open(os.path.join(a.requests, 'clocks-twin-%d.json' % (j // PER_REQUEST)), 'w'))
        have = set(os.listdir(os.path.join(HERE, 'records', 'specimens'))) if os.path.isdir(os.path.join(HERE, 'records', 'specimens')) else set()
        sp = [m for m in ids if m.replace('/', '__') not in have]
        for j in range(0, len(sp), PER_REQUEST):
            json.dump(dict(task='specimens', ids=sp[j:j + PER_REQUEST], max_seconds=3300), open(os.path.join(a.requests, 'specimens-s-%02d.json' % (j // PER_REQUEST)), 'w'))
        print('request files in %s: %d clocks, %d twin, %d specimens' % (a.requests, -(-len(ids) // PER_REQUEST), -(-len(tw) // PER_REQUEST), -(-len(sp) // PER_REQUEST)))


if __name__ == '__main__':
    main()
