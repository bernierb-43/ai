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
                           '--max-seconds', str(budget)]))
log('unknown task')
sys.exit(2)
