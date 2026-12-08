#!/usr/bin/env python3
"""finetune: GPT-2 small trained for a few steps exactly as in the run that gave 0.3017 deg, read on both rulers.

src: internal · open-weight models only. Brigid Bernier and Claude (Anthropic), December 2026.

The recipe is the first pass of cloud/cloud_open.py (run_open), unchanged: AdamW, learning rate 3e-5, no weight decay,
batches of 8 windows of 64 tokens drawn with torch.Generator().manual_seed(5), on the 58,206 token ids of the 14 licence
texts in finetune_text_tokens.json. The model class is cloud_open.GPT2, so the arithmetic is the cloud's own.

At each mark (default 1, 10, 100 steps) the weights are read against the start on both rulers (weightprov.two_rulers):
the angle of the whole model and the median angle over blocks. With --save, each checkpoint is written as safetensors
so the clocks can be read on it.

  python finetune.py [--path gpt2.safetensors] [--marks 1,10,100] [--out records/analysis/finetune_angles.json] [--save DIR]
"""
import argparse, collections, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'cloud'))
import weightprov as wp          # noqa: E402
import cloud_open as co          # noqa: E402

REPO = 'openai-community/gpt2'
LR, BATCH, BLOCK, SEED = 3e-5, 8, 64, 5


def start_weights(path=None, cache='/tmp/wp_finetune', log=print):
    mdl, info, cfg = wp.open_model({'path': path} if path else {'repo': REPO}, mode='file', cache=cache, log=log)
    L0 = wp.Loaded(mdl, REPO, cfg, info)
    mdl.src.close()
    W = collections.OrderedDict((k, torch.from_numpy(np.array(a, dtype=np.float32, copy=True))) for k, a in L0.t.items() if k != 'lm_head.weight')
    return W, info, cfg


def arrays(model, names):
    return collections.OrderedDict((k, model.w(k).detach().numpy().copy()) for k in names)


def run(path=None, marks=(1, 10, 100), save=None, threads=None, log=print):
    if threads:
        torch.set_num_threads(threads)
    text = json.load(open(os.path.join(HERE, 'finetune_text_tokens.json')))
    ids = torch.as_tensor(text['ids'])
    W, info, cfg = start_weights(path, log=log)
    names = list(W)
    model = co.GPT2(W)
    A = wp.Loaded.from_arrays(arrays(model, names), label=REPO, config=cfg)
    out = dict(src='internal', model=REPO, sha=info.get('sha') or '', text_files=text['files'], text_tokens=len(ids),
               recipe=dict(optimiser='AdamW', lr=LR, weight_decay=0.0, batch=BATCH, block=BLOCK, seed=SEED),
               torch=torch.__version__, weights=int(sum(v.numel() for v in W.values())), steps={})
    # the loop below is cloud_open.run_open's first pass, line for line
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    g = torch.Generator().manual_seed(SEED)
    t0 = time.time()
    for step in range(1, max(marks) + 1):
        start = torch.randint(0, len(ids) - 65, (8,), generator=g)
        logits, _ = model(torch.stack([ids[s:s + 64] for s in start]))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.stack([ids[s + 1:s + 65] for s in start]).reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in marks:
            now = arrays(model, names)
            B = wp.Loaded.from_arrays(now, label='%s +%d steps' % (REPO, step), config=cfg)
            r = wp.two_rulers(A, B)
            r.update(loss=float(loss.detach()), relative_change=co.relative_change({k: torch.from_numpy(v) for k, v in A.t.items()}, {k: torch.from_numpy(v) for k, v in now.items()}))
            out['steps'][str(step)] = r
            log('step %d: loss %.4f · whole model %.4f deg · blocks median %.4f deg · relative change %.6f · %.0f s'
                % (step, r['loss'], r['deg_all'], r['deg_blocks_med'], r['relative_change'], time.time() - t0))
            if save:
                os.makedirs(save, exist_ok=True)
                wp.save_safetensors(os.path.join(save, 'gpt2-licences-step%d.safetensors' % step), now, metadata=dict(src='internal', steps=str(step)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--path')
    ap.add_argument('--marks', default='1,10,100')
    ap.add_argument('--out', default='records/analysis/finetune_angles.json')
    ap.add_argument('--save')
    ap.add_argument('--threads', type=int)
    a = ap.parse_args(argv)
    log = lambda *x: print(time.strftime('%H:%M:%S'), *x, flush=True)
    out = run(a.path, tuple(int(s) for s in a.marks.split(',')), a.save, a.threads, log)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
