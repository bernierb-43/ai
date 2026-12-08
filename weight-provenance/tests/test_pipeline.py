#!/usr/bin/env python3
# Offline checks of the three faults of the first night's runs. src: internal.
#   python tests/test_pipeline.py            row writing and merging (no torch needed)
#   python tests/test_pipeline.py <gpt2.safetensors>   also runs a request end to end on a local weight file
import csv, json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import weightprov as wp


def src(name):
    """A code file, in the working-folder layout (repo_copy/) or the repository layout."""
    a = os.path.join(ROOT, 'repo_copy', name)
    return a if os.path.exists(a) else os.path.join(ROOT, name)

ok = []


def check(name, cond, detail=''):
    ok.append(bool(cond))
    print('%s  %s%s' % ('pass' if cond else 'FAIL', name, ('  [' + detail + ']') if detail and not cond else ''))


def rows_of(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


tmp = tempfile.mkdtemp(prefix='wptest_')
# ---- 1. rows are written by column name
p = os.path.join(tmp, 'a.csv')
wp.append_rows(p, ['repo', 'x', 'note'], [dict(repo='m1', x=1.5, note='first')])
wp.append_rows(p, ['repo', 'x', 'note'], [dict(repo='m2', x=2.5, note='second')])
r = rows_of(p)
check('same header: rows appended', len(r) == 2 and r[1]['note'] == 'second')
# the code now has two more columns, one of them in the middle (the fault of the first night)
wp.append_rows(p, ['repo', 'x', 'y', 'z', 'note'], [dict(repo='m3', x=3.5, y='why', z='zed', note='third')])
r = rows_of(p)
check('changed header: file rewritten, every value under its own name',
      [d['note'] for d in r] == ['first', 'second', 'third'] and [d['x'] for d in r] == ['1.5', '2.5', '3.5'] and r[0]['y'] == '' and r[2]['y'] == 'why',
      json.dumps(r))
with open(p, newline='') as f:
    lens = set(len(x) for x in csv.reader(f))
check('changed header: every line has the same number of fields', lens == {5}, str(lens))
# a column that the new code dropped is kept
wp.append_rows(p, ['repo', 'x', 'note'], [dict(repo='m4', x=4.5, note='fourth')])
r = rows_of(p)
check('dropped column: old values kept', r[2]['y'] == 'why' and r[3]['note'] == 'fourth' and r[3]['y'] == '')
# a file that is already misaligned is refused and left as it was
q = os.path.join(tmp, 'bad.csv')
open(q, 'w').write('repo,x,note\nm1,1,ok\nm2,2,extra,field\n')
before = open(q).read()
try:
    wp.append_rows(q, ['repo', 'x', 'y', 'note'], [dict(repo='m3')])
    refused = False
except ValueError:
    refused = True
check('misaligned file: refused and untouched', refused and open(q).read() == before)

# ---- 2. the merge script joins by name and refuses a misaligned file
rec = os.path.join(tmp, 'wp', 'records', 'parts')
os.makedirs(rec)
shutil.copy(src('merge_records.py'), os.path.join(tmp, 'wp', 'merge_records.py'))
open(os.path.join(rec, 'i1.csv'), 'w').write('repo,sha,impact,deg_all,note,src\nm1,s,all,0.19,,internal\n')
open(os.path.join(rec, 'i2.csv'), 'w').write('repo,sha,impact,deg_all,gain,note,src,code\nm1,s,match3:all,0.2,1.0,,internal,abc\nm1,s,text:time,0.18,,,internal,abc\n')
out = subprocess.run([sys.executable, os.path.join(tmp, 'wp', 'merge_records.py')], capture_output=True, text=True)
m = rows_of(os.path.join(tmp, 'wp', 'records', 'impacts.csv')) if out.returncode == 0 else []
by = {d['impact']: d for d in m}
check('merge: files with different columns join by name', out.returncode == 0 and len(m) == 3 and by['match3:all']['gain'] == '1.0' and by['all']['gain'] == '' and by['all']['deg_all'] == '0.19', out.stderr[-200:])
check('merge: retired tests are labelled', bool(by) and by['text:time']['test'] == 'v2' and by['text:time']['use'].startswith('retired') and by['match3:all']['test'] == 'v3' and by['all']['test'] == 'v1')
open(os.path.join(rec, 'i3.csv'), 'w').write('repo,sha,impact,note,src\nm2,s,all,,internal,stray\n')
out = subprocess.run([sys.executable, os.path.join(tmp, 'wp', 'merge_records.py')], capture_output=True, text=True)
check('merge: a misaligned file stops the merge', out.returncode != 0)

# ---- 2b. files that store their matrices the other way round
import numpy as np
shp = lambda fc: {'h.0.attn.c_proj.weight': ('F32', [768, 768]), 'h.0.mlp.c_fc.weight': ('F32', fc)}
check('turned: GPT-2 layout is not turned, a turned layout is seen',
      not wp.stored_turned(shp([768, 3072])) and wp.stored_turned(shp([3072, 768])))
check('turned: a pruned MLP (768 x 614) is not mistaken for a turned file', not wp.stored_turned(shp([768, 614])))
rng = np.random.default_rng(0)
sq = {('h.%d.attn.c_proj.weight' % i): rng.normal(size=(64, 64)).astype(np.float32) for i in range(3)}
A = wp.Loaded.from_arrays(dict(sq))
A.turned = False
B = wp.Loaded.from_arrays({k: np.ascontiguousarray((v + 1e-4 * rng.normal(size=v.shape)).astype(np.float32).T) for k, v in sq.items()})
B.turned = True
rec, flipped = wp.reconcile(A, B)
check('turned: a turned copy reads as a copy even when the reference holds square matrices only',
      flipped and max(wp.angle_from_sums(*wp._sums(a, b)) for a, b, note in rec.values()) < 0.1)

# ---- 3. a request run end to end from a copy of the code, on a local weight file
if len(sys.argv) > 1:
    weights = sys.argv[1]
    code = os.path.join(tmp, 'code')
    work = os.path.join(tmp, 'work')
    os.makedirs(code)
    os.makedirs(work)
    for f in ('weightprov.py', 'impacts.py', 'loads_text_v3.json'):
        shutil.copy(os.path.join(ROOT, f), code)
    shutil.copy(src('run_request.py'), code)
    json.dump([], open(os.path.join(code, 'roots.json'), 'w'))            # no hub in this test
    req = os.path.join(code, 'request.json')
    json.dump(dict(task='impacts', ids=[weights], only=['positions', 'match3:norms', 'text3:time'], est_seconds=60, max_seconds=900), open(req, 'w'))
    env = dict(os.environ, WP_CODE='testcode')

    def run(deadline):
        e = dict(env, WP_DEADLINE=str(deadline))
        t = time.time()
        o = subprocess.run([sys.executable, os.path.join(code, 'run_request.py'), req, 'local'], cwd=work, env=e, capture_output=True, text=True)
        return o.returncode, o.stdout + o.stderr, time.time() - t

    part = os.path.join(work, 'records', 'parts', 'local.csv')
    c, o, dt = run(time.time() + 100)                 # under 150 s left: nothing may start
    check('no time left: exits 3 at once, starts nothing, writes nothing', c == 3 and dt < 60 and not os.path.exists(part), o[-300:])
    c, o, dt = run(time.time() + 215)                 # 65 s usable, one model expected to need 75 s: too tight, left for later
    check('too little time for one model: left for the next round, no row lost or half written', c == 3 and 'left for the next round' in o and not os.path.exists(part), o[-300:])
    # an older part file with the previous column layout is already there
    os.makedirs(os.path.dirname(part), exist_ok=True)
    open(part, 'w').write('repo,sha,impact,deg_all,note,src\nolder-model,s,all,0.19,kept,internal\n')
    c, o, dt = run(time.time() + 3600)
    r = rows_of(part) if os.path.exists(part) else []
    new = [d for d in r if d['repo'] != 'older-model']
    print(o[-900:])
    check('request ran to the end (exit 0)', c == 0, 'exit %s' % c)
    check('three impacts written, stamped with the code version', len(new) == 3 and all(d['code'] == 'testcode' and d['src'] == 'internal' for d in new), json.dumps([(d['impact'], d.get('code')) for d in new]))
    check('older row survives under its own columns', bool(r) and r[0]['repo'] == 'older-model' and r[0]['note'] == 'kept' and r[0]['deg_all'] == '0.19')
    by = {d['impact']: d for d in new}
    if len(by) == 3:
        g = float(by['match3:norms']['gain'] or 0)
        check('matched effort lands on the 1-bit target', by['match3:norms']['reached'] == 'yes' and 1.0 <= g < 1.05, 'gain %s reached %s' % (g, by['match3:norms']['reached']))
        own = float(by['text3:time']['time_after']) - float(by['text3:time']['time_before'])
        check('text load improves its own held-out text', own < -0.2, 'change %+.3f' % own)
    c, o, dt = run(time.time() + 3600)                # the same request again: nothing to redo
    check('same request again: nothing redone', c == 0 and len(rows_of(part)) == len(r) and dt < 60)

shutil.rmtree(tmp, ignore_errors=True)
print('%d of %d checks passed' % (sum(ok), len(ok)))
sys.exit(0 if all(ok) else 1)
