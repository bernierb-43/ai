#!/usr/bin/env python3
# Offline check of a sweep request, end to end, against the local stand-in for the hub. src: internal.
#   python tests/test_sweep.py <base.safetensors> <copy1.safetensors> [<copy2.safetensors> ...]
# The first file plays the root (openai-community/gpt2); the others play models that declare it as their parent.
import csv, json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import hubstub
import weightprov as wp


def src(name):
    """A code file, in the working-folder layout (repo_copy/) or the repository layout."""
    a = os.path.join(ROOT, 'repo_copy', name)
    return a if os.path.exists(a) else os.path.join(ROOT, name)

files = sys.argv[1:]
repos = {'openai-community/gpt2': (files[0], 'model.safetensors', ['gpt2'])}
for i, f in enumerate(files[1:]):
    repos['tester/copy%d' % i] = (f, 'model.safetensors', ['gpt2', 'base_model:openai-community/gpt2', 'base_model:finetune:openai-community/gpt2'])
ep = hubstub.start(repos)

tmp = tempfile.mkdtemp(prefix='wpsweep_')
code, work = os.path.join(tmp, 'code'), os.path.join(tmp, 'work')
os.makedirs(code)
os.makedirs(os.path.join(work, 'records', 'parts'))
shutil.copy(os.path.join(ROOT, 'weightprov.py'), code)
shutil.copy(src('run_request.py'), code)
json.dump([{'id': 'openai-gpt2', 'repo': 'openai-community/gpt2'}], open(os.path.join(code, 'roots.json'), 'w'))
req = os.path.join(code, 'request.json')
json.dump(dict(task='sweep', filters=['gpt2'], limit=10, workers=2, max_seconds=600), open(req, 'w'))
# a part file left by the previous version of the code: same name, one column fewer
old_cols = [c for c in wp.COLS if c != 'code']
part = os.path.join(work, 'records', 'parts', 'local.csv')
with open(part, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(old_cols)
    w.writerow(['earlier/model' if c == 'repo' else 'sha-earlier' if c == 'sha' else 'kept' if c == 'note' else 'internal' if c == 'src' else '' for c in old_cols])
env = dict(os.environ, HF_ENDPOINT=ep, WP_CODE='testcode', WP_DEADLINE=str(time.time() + 3600))
t = time.time()
o = subprocess.run([sys.executable, os.path.join(code, 'run_request.py'), req, 'local'], cwd=work, env=env, capture_output=True, text=True)
print((o.stdout + o.stderr)[-1500:])
ok = []


def check(name, cond, detail=''):
    ok.append(bool(cond))
    print('%s  %s%s' % ('pass' if cond else 'FAIL', name, ('  [' + detail + ']') if detail and not cond else ''))


with open(part, newline='') as f:
    lens = set(len(x) for x in csv.reader(f))
rows = list(csv.DictReader(open(part, newline='')))
new = [r for r in rows if r['repo'].startswith('tester/')]
check('sweep ran to the end (exit 0) in %.0f s' % (time.time() - t), o.returncode == 0, 'exit %d' % o.returncode)
check('every line has the same number of fields', len(lens) == 1, str(lens))
check('one row per model, read, stamped with the code version', len(new) == len(files) - 1 and all(r['status'] == 'read' and r['code'] == 'testcode' and r['src'] == 'internal' for r in new),
      json.dumps([(r['repo'], r['status'], r.get('code')) for r in new]))
check('the earlier row survives under its own columns', rows[0]['repo'] == 'earlier/model' and rows[0]['note'] == 'kept' and rows[0]['src'] == 'internal' and rows[0]['code'] == '')
for r in new:
    print('   %s: %s degrees from its declared parent; nearest root %s at %s' % (r['repo'], r['deg_blocks_med'], r['best_root'], r['best_root_deg']))
check('angles are small and against the declared parent', all(r['ref_is'] == 'declared' and 0 < float(r['deg_blocks_med']) < 5 for r in new))
o = subprocess.run([sys.executable, os.path.join(code, 'run_request.py'), req, 'local'], cwd=work, env=env, capture_output=True, text=True)
check('same request again: nothing redone', o.returncode == 0 and len(list(csv.DictReader(open(part, newline='')))) == len(rows))
shutil.rmtree(tmp, ignore_errors=True)
print('%d of %d checks passed' % (sum(ok), len(ok)))
sys.exit(0 if all(ok) else 1)
