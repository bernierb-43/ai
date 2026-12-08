#!/usr/bin/env python3
# Runs one request file. src: internal (open-weight models only).
import json, os, sys, time, zlib
import weightprov as wp

path = sys.argv[1]
req = json.load(open(path))
name = os.path.splitext(os.path.basename(path))[0]
out = 'records'
os.makedirs(os.path.join(out, 'parts'), exist_ok=True)
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
log('request', name, json.dumps(req)[:300])
budget = float(req.get('max_seconds', 1300))
if req['task'] == 'sweep':
    roots = json.load(open('roots.json'))
    sw = wp.Sweep(out, [(r['id'], r['repo']) for r in roots], workers=int(req.get('workers', 4)), log=log, name=name)
    if req.get('root_table'):
        log('root table', sw.root_table())
    models, seen = [], set()
    for filt in req.get('filters', ['gpt2']):
        for m in wp.list_models(filt, int(req.get('limit', 300)), sort=req.get('sort', 'downloads')):
            rid = m.get('id') or m.get('modelId')
            if rid not in seen:
                seen.add(rid)
                models.append(m)
    for rid in req.get('ids', []):
        if rid not in seen:
            seen.add(rid)
            models.append(dict(id=rid, sha='', tags=[]))
    if req.get('random'):                       # an unbiased draw: order every listed model by a seeded hash, keep the first n
        rr = req['random']
        key = lambda m: zlib.crc32(('%s:%s' % (rr.get('seed', 1), m.get('id') or m.get('modelId'))).encode())
        models = sorted(models, key=key)[:int(rr['n'])]
    if req.get('shard'):
        i, n = req['shard']
        models = [m for m in models if zlib.crc32((m.get('id') or m.get('modelId')).encode()) % n == i]
    sys.exit(3 if sw.run(models, budget) else 0)
if req['task'] == 'batch':
    man = json.load(open(req['manifest']))
    left = wp.run_batch(man, os.path.join(out, 'parts', req.get('out', name + '.jsonl')), mode=req.get('mode', 'file'), cache='/tmp/wp',
                        log=log, threads=int(req.get('threads', 4)), max_seconds=budget)
    sys.exit(3 if left else 0)
if req['task'] == 'impacts':
    import impacts
    sys.exit(impacts.main(['--ids', ','.join(req['ids']), '--out', os.path.join(out, 'parts', name + '.csv'), '--roots', 'roots.json',
                           '--max-seconds', str(budget)] + (['--prefix', req['prefix']] if req.get('prefix') else [])))
if req['task'] == 'recheck':
    # every layer, with restoration and the layer-to-layer map, for models the quick reading placed far from their reference
    import csv, glob
    todo, seen = [], set()
    for pth in sorted(glob.glob(os.path.join(out, 'parts', '*.csv'))):
        for r in csv.DictReader(open(pth, newline='')):
            try:
                far = r.get('status') == 'read' and float(r['deg_blocks_med']) > float(req.get('above', 30))
            except (KeyError, ValueError):
                far = False
            ref = r.get('ref', '')
            if far and '/' in ref and r['repo'] not in seen and r.get('ref_is') == 'declared':
                seen.add(r['repo'])
                todo.append((r['repo'], ref))
    man = dict(models={}, pairs=[])
    for c, rf in todo[:int(req.get('limit', 60))]:
        man['models'][c] = dict(repo=c, declared='declared parent ' + rf)
        man['models'][rf] = dict(repo=rf)
        man['pairs'].append([c, rf])
    man['pairs'].sort(key=lambda p: p[1])
    log('recheck: %d pairs' % len(man['pairs']))
    left = wp.run_batch(man, os.path.join(out, 'parts', name + '.jsonl'), mode='file', cache='/tmp/wp', log=log, max_seconds=budget)
    sys.exit(3 if left else 0)
log('unknown task')
sys.exit(2)
