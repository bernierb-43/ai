"""finetune.py --method: LoRA with B=0 equals the base, a frozen-subset step moves only the selected tensors, LoRA moves only its deltas."""
import os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import finetune as ft  # noqa: E402


def random_weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.02
    W = {'wte.weight': r(50, 768), 'wpe.weight': r(32, 768), 'ln_f.weight': torch.ones(768), 'ln_f.bias': torch.zeros(768)}
    for l in range(12):
        p = 'h.%d.' % l
        W.update({p + 'ln_1.weight': torch.ones(768), p + 'ln_1.bias': torch.zeros(768), p + 'ln_2.weight': torch.ones(768), p + 'ln_2.bias': torch.zeros(768),
                  p + 'attn.c_attn.weight': r(768, 2304), p + 'attn.c_attn.bias': r(2304), p + 'attn.c_proj.weight': r(768, 768), p + 'attn.c_proj.bias': r(768),
                  p + 'mlp.c_fc.weight': r(768, 3072), p + 'mlp.c_fc.bias': r(3072), p + 'mlp.c_proj.weight': r(3072, 768), p + 'mlp.c_proj.bias': r(768)})
    return W


def step(model, params, lr, ids=torch.arange(16).reshape(2, 8)):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    logits, _ = model(ids)
    F.cross_entropy(logits[:, :-1].reshape(-1, 50), ids[:, 1:].reshape(-1)).backward()
    opt.step()


def changed(model, W):
    return {k for k in W if not torch.equal(model.w(k).detach(), W[k])}


def test_lora_zero_B_is_base():
    W = random_weights()
    ids = torch.arange(16).reshape(2, 8)
    base = ft.co.GPT2(W)(ids)[0]
    for m in ('lora_attn', 'lora_mlp'):
        model, params, lr = ft.build(W, m)
        assert lr == 1e-3 and torch.equal(model(ids)[0], base)
        assert not changed(model, W)


def test_frozen_subsets_change_only_selected():
    W = random_weights()
    for m, want in (('last2', lambda k: k.startswith(('h.10.', 'h.11.'))), ('no_embed', lambda k: k not in ('wte.weight', 'wpe.weight'))):
        model, params, lr = ft.build(W, m)
        step(model, params, 1e-2)
        ch = changed(model, W)
        assert ch and all(want(k) for k in ch), m


def test_lora_step_changes_only_adapted_columns():
    W = random_weights()
    model, params, lr = ft.build(W, 'lora_attn')
    step(model, params, 1e-2)
    step(model, params, 1e-2)
    assert changed(model, W) == {'h.%d.attn.c_attn.weight' % l for l in range(12)}
    d = (model.w('h.0.attn.c_attn.weight') - W['h.0.attn.c_attn.weight']).detach()
    assert d[:, 768:1536].abs().max() == 0 and d[:, :768].abs().max() > 0 and d[:, 1536:].abs().max() > 0
    model, params, lr = ft.build(W, 'lora_mlp')
    step(model, params, 1e-2)
    step(model, params, 1e-2)
    assert changed(model, W) == {'h.%d.mlp.%s.weight' % (l, n) for l in range(12) for n in ('c_fc', 'c_proj')}
