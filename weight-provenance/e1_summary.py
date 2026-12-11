#!/usr/bin/env python3
"""e1_summary: per method and mark, loss, weight angles, each clock's answer angle to GPT-2 and degrees of answer per degree of weight.

src: internal · Brigid Bernier and Claude (Anthropic), December 2026. The clock angles are score_clocks.readouts(...).dist() on the
GPT-2 base plus the E1 checkpoints, exactly the closure table's quantity (D[k][GPT-2, model]); per_degree divides by deg_all (whole model).
  python e1_summary.py   -> records/e1/e1_summary.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_clocks as sc   # noqa: E402

E1 = os.path.join(HERE, 'records', 'e1')
METHODS, MARKS = ('full', 'lora_attn', 'lora_mlp', 'last2', 'no_embed'), (1, 10, 100, 300)
name = lambda m, s: 'internal/gpt2-licences-step%d' % s if m == 'full' else 'internal/gpt2-licences-%s-step%d' % (m, s)
names = ['internal/gpt2-base'] + [name(m, s) for m in METHODS for s in MARKS]
Z = {n: np.load(os.path.join(E1, 'clocks', n.replace('/', '__') + '.npz'), allow_pickle=False) for n in names}
D = {k: r.dist() for k, r in sc.readouts(Z, names).items()}
out = dict(src='internal', note='clock angles in degrees (mean Bhattacharyya angle over probes and places, score_clocks.Level) between GPT-2 (read locally) and each checkpoint; '
           'per_degree = clock angle / whole-model weight angle; loss = training loss of the batch at that step (no matching); full is the default recipe, so its rows reproduce the licence fine-tune',
           clocks=list(D), methods={})
for m in METHODS:
    ft = json.load(open(os.path.join(E1, 'finetune_%s.json' % m)))
    out['methods'][m] = {'trainable': ft.get('trainable'), 'lr': ft['recipe']['lr']}
    for s in MARKS:
        r, i = ft['steps'][str(s)], names.index(name(m, s))
        clk = {k: round(float(D[k][0, i]), 4) for k in D}
        out['methods'][m][str(s)] = dict(loss=round(r['loss'], 4), deg_all=round(r['deg_all'], 4), deg_blocks_med=round(r['deg_blocks_med'], 4), clock_deg=clk,
                                         deg_per_deg={k: round(v / r['deg_all'], 2) for k, v in clk.items()})
json.dump(out, open(os.path.join(E1, 'e1_summary.json'), 'w'), indent=1)
F = json.load(open(os.path.join(HERE, 'replies_frame.json')))
kb, kd = [k for k in D if k.startswith('B_rare') and k.endswith('k%d' % F['B_MAIN'])], 'D_f%d' % F['D_MAIN']
print(kb, kd, list(D))
for m in METHODS:
    for s in MARKS:
        x = out['methods'][m][str(s)]
        c = x['clock_deg']
        print('%-9s %3d loss %.3f wt %.4f/%.4f A %.3f B %.3f C %.3f D %.3f | /deg A %.1f B %.1f C %.1f D %.1f' % (m, s, x['loss'], x['deg_all'], x['deg_blocks_med'], c['A_level'], c[kb[0]], c['C'], c[kd],
              *[x['deg_per_deg'][k] for k in ('A_level', kb[0], 'C', kd)]))
