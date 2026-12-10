#!/usr/bin/env python3
# Runs one request file. src: internal (open-weight models only).
#   python run_request.py <request.json> [name]
# Records go to ./records (the working folder). Everything else (roots, manifests, text loads) is read from the
# folder this file sits in, so a job that runs from a copy of the code is not affected by later changes.
# Exit code: 0 done, 3 work left for another round, 2 bad request.
# Two clocks limit a round: "max_seconds" in the request, and the WP_DEADLINE environment variable (a clock time
# set by the workflow), after which nothing new is started.
import json, os, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weightprov as wp

path = sys.argv[1]
req = json.load(open(path))
name = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(os.path.basename(path))[0]
out = 'records'
os.makedirs(os.path.join(out, 'parts'), exist_ok=True)
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
log('request', name, json.dumps(req)[:300])
log('code', wp.CODE or '(not stamped)', '| weightprov', wp.VERSION)
deadline = float(os.environ.get('WP_DEADLINE') or 0) or None
budget = float(req.get('max_seconds', 900))
if deadline:
    budget = min(budget, deadline - time.time() - 150)          # 150 s are kept for saving the records
    log('time left in this job: %.0f s; this round may use %.0f s' % (deadline - time.time(), max(0, budget)))
if budget < 60:
    log('no time left in this job; nothing started')
    sys.exit(3)
ROOTS = os.path.join(HERE, 'roots.json')

if req['task'] == 'sweep':
    roots = json.load(open(ROOTS))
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
    for rid in req.get('ids', []):                # named models: their card facts are fetched, so they are read like listed ones
        if rid not in seen:
            seen.add(rid)
            try:
                models.append(wp.hub_info(rid))
            except Exception as ex:
                log('no card facts for %s (%s); read without a declared parent' % (rid, type(ex).__name__))
                models.append(dict(id=rid, sha='', tags=[]))
    if req.get('random'):                       # an unbiased draw: order every listed model by a seeded hash, keep the first n
        rr = req['random']
        key = lambda m: zlib.crc32(('%s:%s' % (rr.get('seed', 1), m.get('id') or m.get('modelId'))).encode())
        models = sorted(models, key=key)[:int(rr['n'])]
    if req.get('shard'):
        i, n = req['shard']
        models = [m for m in models if zlib.crc32((m.get('id') or m.get('modelId')).encode()) % n == i]
    sys.exit(3 if sw.run(models, budget, redo=bool(req.get('redo'))) else 0)

if req['task'] == 'batch':
    man = json.load(open(os.path.join(HERE, req['manifest'])))
    left = wp.run_batch(man, os.path.join(out, 'parts', req.get('out', name + '.jsonl')), mode=req.get('mode', 'file'), cache='/tmp/wp',
                        log=log, threads=int(req.get('threads', 4)), max_seconds=budget)
    sys.exit(3 if left else 0)

if req['task'] == 'impacts':
    import impacts
    args = ['--ids', ','.join(req['ids']), '--out', os.path.join(out, 'parts', name + '.csv'), '--roots', ROOTS,
            '--max-seconds', str(budget), '--est', str(req.get('est_seconds', 600))]
    if deadline:
        args += ['--deadline', str(deadline - 150)]
    if req.get('only'):
        args += ['--impacts', ','.join(req['only'])]
    if req.get('prefix'):
        args += ['--prefix', req['prefix']]
    sys.exit(impacts.main(args))

if req['task'] == 'replies':
    import replies
    args = ['--ids', ','.join(req['ids']), '--out', os.path.join(out, 'parts', name + '.csv'), '--dir', os.path.join(out, 'replies'),
            '--est', str(req.get('est_seconds', 180))]
    if deadline:
        args += ['--deadline', str(deadline - 150)]
    sys.exit(replies.main(args))

if req['task'] == 'clocks':
    # all four clocks over the capture grid, and both weight rulers against GPT-2 and the root ("refs": model -> root repository)
    import replies
    seed = int(req.get('seed', 0))
    args = ['--clocks', '--seed', str(seed), '--ids', ','.join(req['ids']), '--out', os.path.join(out, 'parts', name + '.csv'),
            '--dir', os.path.join(out, 'clocks' if seed == 0 else 'clocks_twin'), '--est', str(req.get('est_seconds', 300)),
            '--refs', json.dumps(req.get('refs', {}))]
    if deadline:
        args += ['--deadline', str(deadline - 150)]
    sys.exit(replies.main(args))

if req['task'] == 'finetune':
    # GPT-2 small trained on the licence texts as in the 0.3017 deg run; both rulers at each mark, then the clocks on each checkpoint
    import finetune, replies
    marks = tuple(int(s) for s in req.get('marks', [1, 10, 100]))
    res = finetune.run(marks=marks, save='/tmp/wp_ft', log=log)
    res['code'] = wp.CODE
    os.makedirs(os.path.join(out, 'analysis'), exist_ok=True)
    json.dump(res, open(os.path.join(out, 'analysis', 'finetune_angles_runner.json'), 'w'), indent=1)
    paths = ['/tmp/wp_ft/gpt2-licences-step%d.safetensors' % s for s in marks]
    args = ['--clocks', '--ids', ','.join(paths), '--out', os.path.join(out, 'parts', name + '.csv'), '--dir', os.path.join(out, 'clocks'),
            '--refs', json.dumps({p: replies.GPT2 for p in paths})]
    if deadline:
        args += ['--deadline', str(deadline - 150)]
    sys.exit(replies.main(args))

if req['task'] == 'specimens':
    import specimens
    args = ['--ids', ','.join(req['ids']), '--dir', os.path.join(out, 'specimens')]
    if deadline:
        args += ['--deadline', str(deadline - 150)]
    sys.exit(specimens.main(args))

if req['task'] == 'fetch':
    # download open files named in the request (open-weight models and their tokenizers) into records/<dir>,
    # with source, size and sha256 recorded; no token is used
    import hashlib, urllib.request
    d = os.path.join(out, req.get('dir', 'fetched')); os.makedirs(d, exist_ok=True); rec = []
    for f in req['files']:
        dst = os.path.join(d, f['as'])
        if not os.path.exists(dst):
            log('fetching', f['url'])
            with urllib.request.urlopen(urllib.request.Request(f['url'], headers={'User-Agent': 'weight-provenance'}), timeout=300) as r, open(dst + '.part', 'wb') as o:
                n = 0
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    n += len(b)
                    if n > f.get('max_bytes', 200 << 20): raise SystemExit('too large: ' + f['url'])
                    o.write(b)
            os.replace(dst + '.part', dst)
        h = hashlib.sha256(open(dst, 'rb').read()).hexdigest()
        rec.append(dict(file=f['as'], url=f['url'], bytes=os.path.getsize(dst), sha256=h, licence=f.get('licence', '')))
        log(f['as'], rec[-1]['bytes'], h[:12])
    json.dump(dict(src='internal', note=req.get('note', ''), files=rec), open(os.path.join(d, 'FETCHED.json'), 'w'), indent=1)
    sys.exit(0)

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
