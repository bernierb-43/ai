#!/usr/bin/env python3
# Offline check of the clocks (replies.py --clocks) and the two rulers, on tiny random models with GPT-2's layout and
# vocabulary. src: internal. No network.
#   python tests/test_clocks.py
import collections, os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import weightprov as wp
import impacts as imp
import replies as rp

D, LAYERS = 16, 2
ok_n = n = 0


def check(name, cond):
    global ok_n, n
    n += 1
    ok_n += bool(cond)
    print('pass ' if cond else 'FAIL ', name)


def tiny(seed, rows=1024, base=None, move=0.0):
    rng = np.random.default_rng(seed)
    r = lambda *s: (rng.standard_normal(s) * 0.2).astype(np.float32)
    T = collections.OrderedDict()
    T['wte.weight'], T['wpe.weight'] = r(50257, D), r(rows, D) * 0.1
    for i in range(LAYERS):
        p = 'h.%d.' % i
        T[p + 'ln_1.weight'], T[p + 'ln_1.bias'] = np.ones(D, np.float32), np.zeros(D, np.float32)
        T[p + 'attn.c_attn.weight'], T[p + 'attn.c_attn.bias'] = r(D, 3 * D), np.zeros(3 * D, np.float32)
        T[p + 'attn.c_proj.weight'], T[p + 'attn.c_proj.bias'] = r(D, D), np.zeros(D, np.float32)
        T[p + 'ln_2.weight'], T[p + 'ln_2.bias'] = np.ones(D, np.float32), np.zeros(D, np.float32)
        T[p + 'mlp.c_fc.weight'], T[p + 'mlp.c_fc.bias'] = r(D, 4 * D), np.zeros(4 * D, np.float32)
        T[p + 'mlp.c_proj.weight'], T[p + 'mlp.c_proj.bias'] = r(4 * D, D), np.zeros(D, np.float32)
    T['ln_f.weight'], T['ln_f.bias'] = np.ones(D, np.float32), np.zeros(D, np.float32)
    if base is not None:                                   # a descendant: the base plus a small change everywhere
        T = collections.OrderedDict((k, (base[k] + move * T[k]).astype(np.float32)) for k in base)
    return T


def reference(T):
    L = wp.Loaded.from_arrays(T, label='base')
    cfg = dict(n_layer=LAYERS, width=D, n_head=1, eps=1e-5, scale_by_layer=False, act='tanh')
    return L, rp.full_c(imp.to_torch(L), cfg)


tmp = tempfile.mkdtemp(prefix='wpclocks_')
base = tiny(1)
kid = tiny(2, base=base, move=0.05)
short = tiny(3, rows=512)
files = {}
for name, T in (('base', base), ('kid', kid), ('short', short)):
    files[name] = os.path.join(tmp, name + '.safetensors')
    wp.save_safetensors(files[name], T)
ref = reference(base)
quiet = lambda *a: None
run = lambda name, seed=0, sub='c': rp.run_model({'path': files[name], 'label': 'internal/' + name}, os.path.join(tmp, sub), log=quiet, clocks=True,
                                                 seed=seed, ref=ref, root=('base', ref[0]))
z = lambda name, sub='c': np.load(os.path.join(tmp, sub, 'internal__%s.npz' % name))

row = run('kid')
k = z('kid')
F = rp.FRAME
check('clocks: all four ran on a model with 1,024 position rows', row['clocks'] == 'A,B,C,D')
dist = [key for key in k.files if key.startswith(('b_rare_k', 'b_common_k', 'd_f')) and not key.endswith('_mass')] + ['probe_probs']
check('clocks: every stored answer distribution sums to 1', all(np.abs(k[key].astype(np.float64).sum(-1) - 1).max() < 2e-3 for key in dist))
check('clocks: every mass on the numbers is a share', all(0 < k[key].min() and k[key].max() <= 1 for key in k.files if key.endswith('_mass')))
check('grid: the main settings keep ten places, the others the first %d' % F['GRID_PLACES'],
      k['b_rare_k%d' % F['B_MAIN']].shape == (200, 10, 100) and k['d_f%d' % F['D_MAIN']].shape == (200, 10, 100)
      and all(k['b_rare_k%d' % q].shape == (200, F['GRID_PLACES'], 100) for q in F['B_K'] if q != F['B_MAIN']))
check('clock B: each probe holds different tokens of its own set', all(len(set(r_)) == len(r_) for r_ in k['b_rare_tok'])
      and set(k['b_rare_tok'].ravel()) <= set(F['rare_ids']) and set(k['b_common_tok'].ravel()) <= set(F['common_ids']))
check('clock B: no probe token is a number, the comma or a prompt token',
      not (set(F['rare_ids']) | set(F['common_ids'])) & (set(F['num_ids']) | set(F['prompt_ids']) | {F['comma_id']}))
check('clock B: a preamble changes the answers', np.abs(k['b_rare_k8'].astype(float) - k['probe_probs'].astype(float)).max() > 1e-3)
check('clock D: filler changes the answers', np.abs(k['d_f600'].astype(float) - k['probe_probs'].astype(float)).max() > 1e-3)
# clock C
check('clock C: each stored vector is a distribution (sum of squares 1 within float16)', k['c_norm_err'].max() < 1e-3)
check('clock C: reducing never raises the angle', (k['c_deg_reduced'] <= k['c_deg_full'] + 1e-9).all()
      and (np.diff(k['c_deg_by_share'], axis=0) >= -1e-9).all())
check('clock C: float16 moves a vector by under 0.05 deg', k['c_deg_f16'].max() < 0.05)
check('clock C: the stored angle is the reduced angle within 0.05 deg', np.abs(k['c_deg_stored'] - k['c_deg_reduced']).max() < 0.05)
rb = run('base')
kb = z('base')
check('clock C: a model against itself reads 0', kb['c_deg_full'].max() < 1e-6 and kb['c_deg_stored'].max() < 1e-6)
check('rulers: a model against itself reads 0 on both', rb['deg_all_gpt2'] == 0 and rb['deg_blocks_med_gpt2'] == 0)
check('rulers: a descendant reads a small angle on both, and they are two different numbers',
      0 < row['deg_all_gpt2'] < 10 and 0 < row['deg_blocks_med_gpt2'] < 10 and row['deg_all_gpt2'] != row['deg_blocks_med_gpt2'])
whole = wp.two_rulers(ref[0], wp.Loaded.from_arrays(kid))
a, b = np.concatenate([v.ravel() for v in base.values()]).astype(np.float64), np.concatenate([v.ravel() for v in kid.values()]).astype(np.float64)
check('rulers: the whole-model angle is the angle of all weights as one vector',
      abs(whole['deg_all'] - np.degrees(np.arccos(a @ b / np.sqrt((a @ a) * (b @ b))))) < 1e-6)
# seeds
again = run('kid', sub='c2')
k2 = z('kid', 'c2')
check('seed: the same seed gives the same record', all(np.array_equal(k[key], k2[key]) for key in k.files))
run('kid', seed=1, sub='t')
kt = z('kid', 't')
check('seed: the twin has other lists, other preamble tokens, other probes and other filler',
      not np.array_equal(k['paths'], kt['paths']) and not np.array_equal(k['b_rare_tok'], kt['b_rare_tok'])
      and not np.array_equal(k['probe_probs'], kt['probe_probs']) and not np.array_equal(k['d_f600'], kt['d_f600']))
check('seed: clock C has no draw, so the twin reads the same', np.array_equal(k['c_sqrt'], kt['c_sqrt']))
# a short position table
rs = run('short')
ks = z('short')
check('clock D: skipped where the position table is too short for it, the other clocks still run',
      rs['clocks'] == 'A,B,C' and 'd_f600' not in ks.files and 'd_f300' in ks.files)
print('%d of %d checks passed' % (ok_n, n))
sys.exit(0 if ok_n == n else 1)
