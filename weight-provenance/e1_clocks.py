#!/usr/bin/env python3
"""e1_clocks: clocks A to D (replies.py --clocks, unchanged) on the E1 checkpoints, GPT-2 read from a local file, not the hub.

src: internal · open-weight models only. Brigid Bernier and Claude (Anthropic), December 2026.
  python e1_clocks.py GPT2.safetensors CKPT_DIR [CKPT_DIR ...]   -> records/e1/parts/clocks-e1.csv, records/e1/clocks/*.npz
Each checkpoint is read with the weight rulers against GPT-2 (the same file). GPT-2 itself is read too (as internal/gpt2-base) so
the reference and the checkpoints come from the same machine.
"""
import glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import replies, weightprov as wp   # noqa: E402

gpt2, dirs = sys.argv[1], sys.argv[2:]
_orig = replies.load_gpt2


def local_gpt2(log=print):
    mdl, info, cfg = wp.open_model({'path': gpt2}, mode='file', cache='/tmp/wp_replies', log=log)
    L = wp.Loaded(mdl, replies.GPT2, cfg, info)
    mdl.src.close()
    lay = wp.gpt2_layout(L.t, cfg)
    return L, replies.full_c(replies.imp.to_torch(L), dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=1e-5, scale_by_layer=False, act='tanh'))


replies.load_gpt2 = local_gpt2
base = os.path.join(os.path.dirname(gpt2), 'gpt2-base.safetensors')
if not os.path.exists(base):
    os.symlink(gpt2, base)
ids = [base] + [p for d in dirs for p in sorted(glob.glob(os.path.join(d, '*.safetensors')), key=lambda f: (os.path.basename(f).rsplit('-step', 1)[0], int(f.rsplit('-step', 1)[1].split('.')[0])))]
out = os.path.join(HERE, 'records', 'e1')
sys.exit(replies.main(['--clocks', '--ids', ','.join(ids), '--out', os.path.join(out, 'parts', 'clocks-e1.csv'), '--dir', os.path.join(out, 'clocks'),
                       '--refs', json.dumps({p: replies.GPT2 for p in ids})]))
