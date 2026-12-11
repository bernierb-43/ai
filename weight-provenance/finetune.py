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
                     [--method full|lora_attn|lora_mlp|last2|no_embed]

--method (plan E1, partial fine-tunes; default full = the recipe above, unchanged). last2 trains blocks 10 and 11 only,
no_embed everything but wte and wpe (both with the recipe's AdamW 3e-5). lora_attn / lora_mlp keep the base frozen and
train rank-8 adapters (A ~ N(0, 0.02) seeded, B = 0, alpha = rank so scale 1, AdamW lr 1e-3) on attention q and v
(c_attn columns 0:768 and 1536:2304) or on the MLP (c_fc and mlp.c_proj). A checkpoint is always the merged full weights.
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
METHODS = ('full', 'lora_attn', 'lora_mlp', 'last2', 'no_embed')
LORA_LR, RANK = 1e-3, 8


class LoRAGPT2(co.GPT2):
    """cloud_open.GPT2 with the base frozen; w(name) returns W0 + A @ B (scale alpha/rank = 1) for the adapted tensors."""

    def __init__(self, weights, method, rank=RANK, seed=SEED):
        super().__init__(weights)
        for p in self.p.values():
            p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        self.a, self.b, self.cols = torch.nn.ParameterDict(), torch.nn.ParameterDict(), {}
        for k, v in weights.items():
            if not k.endswith('.weight') or '.ln_' in k:
                continue
            if method == 'lora_attn' and k.endswith('attn.c_attn.weight'):
                self.cols[k.replace('.', '_')] = ((0, 768), (1536, 2304))
            elif method == 'lora_mlp' and (k.endswith('mlp.c_fc.weight') or k.endswith('mlp.c_proj.weight')):
                self.cols[k.replace('.', '_')] = ((0, v.shape[1]),)
            else:
                continue
            n = k.replace('.', '_')
            self.a[n] = torch.nn.Parameter(torch.randn(len(self.cols[n]), v.shape[0], rank, generator=g) * 0.02)
            self.b[n] = torch.nn.Parameter(torch.zeros(len(self.cols[n]), rank, v.shape[1] if method == 'lora_mlp' else 768))

    def w(self, name):
        n, W = name.replace('.', '_'), self.p[name.replace('.', '_')]
        if n not in self.cols:
            return W
        d = torch.zeros_like(W)
        for i, (c0, c1) in enumerate(self.cols[n]):
            d = d + torch.nn.functional.pad(self.a[n][i] @ self.b[n][i], (c0, W.shape[1] - c1))
        return W + d


def build(W, method):
    """(model, trainable parameters, learning rate) for a method."""
    if method in ('lora_attn', 'lora_mlp'):
        m = LoRAGPT2(W, method)
        return m, [p for p in list(m.a.values()) + list(m.b.values())], LORA_LR
    m = co.GPT2(W)
    if method == 'last2':
        keep = lambda k: k.startswith(('h_10_', 'h_11_'))
    elif method == 'no_embed':
        keep = lambda k: k not in ('wte_weight', 'wpe_weight')
    else:
        keep = lambda k: True
    for k, p in m.p.items():
        p.requires_grad_(keep(k))
    return m, [p for p in m.parameters() if p.requires_grad], LR


def start_weights(path=None, cache='/tmp/wp_finetune', log=print):
    mdl, info, cfg = wp.open_model({'path': path} if path else {'repo': REPO}, mode='file', cache=cache, log=log)
    L0 = wp.Loaded(mdl, REPO, cfg, info)
    mdl.src.close()
    W = collections.OrderedDict((k, torch.from_numpy(np.array(a, dtype=np.float32, copy=True))) for k, a in L0.t.items() if k != 'lm_head.weight')
    return W, info, cfg


def arrays(model, names):
    return collections.OrderedDict((k, model.w(k).detach().numpy().copy()) for k in names)


def run(path=None, marks=(1, 10, 100), save=None, threads=None, log=print, method='full'):
    if threads:
        torch.set_num_threads(threads)
    text = json.load(open(os.path.join(HERE, 'finetune_text_tokens.json')))
    ids = torch.as_tensor(text['ids'])
    W, info, cfg = start_weights(path, log=log)
    names = list(W)
    model, params, lr = build(W, method)
    A = wp.Loaded.from_arrays(arrays(model, names), label=REPO, config=cfg)
    out = dict(src='internal', model=REPO, sha=info.get('sha') or '', text_files=text['files'], text_tokens=len(ids),
               recipe=dict(optimiser='AdamW', lr=lr, weight_decay=0.0, batch=BATCH, block=BLOCK, seed=SEED),
               torch=torch.__version__, weights=int(sum(v.numel() for v in W.values())), steps={})
    if method != 'full':
        out.update(method=method, trainable=int(sum(p.numel() for p in params)))
    # the loop below is cloud_open.run_open's first pass, line for line
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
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
                wp.save_safetensors(os.path.join(save, ('gpt2-licences-step%d.safetensors' if method == 'full' else 'gpt2-licences-' + method + '-step%d.safetensors') % step), now, metadata=dict(src='internal', steps=str(step)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--path')
    ap.add_argument('--marks', default='1,10,100')
    ap.add_argument('--out', default='records/analysis/finetune_angles.json')
    ap.add_argument('--save')
    ap.add_argument('--threads', type=int)
    ap.add_argument('--method', default='full', choices=METHODS)
    a = ap.parse_args(argv)
    log = lambda *x: print(time.strftime('%H:%M:%S'), *x, flush=True)
    out = run(a.path, tuple(int(s) for s in a.marks.split(',')), a.save, a.threads, log, a.method)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
