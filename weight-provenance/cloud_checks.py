#!/usr/bin/env python3
"""cloud_checks: the Conversation Cloud's methods run on the open-weight standards (PROVENANCE_PLAN.md step 4b).

src: internal · open-weight models only; no API data. Brigid Bernier and Claude (Anthropic), December 2026.
The cloud files (cloud/gap_rule.py, cloud/cloud_split.py) are used as they are.

  A3        the gap-rule settings fitted to each model's 400 sampled lists (six settings and beta): a compact signature
            of clock A. Scored like every other readout, and tested against the bounce: a separate readout or a copy?
  setting   setting_or_source on batches whose answer is known: a model's own second-seed lists ("same"), GPT-2
            sampled at another temperature ("setting"; needs GPT-2's weights, --gpt2), and another model ("source").
  unmixing  pooled bags of 2 to 5 models in known shares. group_batches is given unlabelled batches (each from one
            model) and must recover which belong together; find_clouds is given the pooled lists and splits them by
            their tree. Scored by the adjusted Rand index against the true members, and by the error in the shares.

  python cloud_checks.py [--records records] [--gpt2 gpt2.safetensors] [--bags 20] [--out records/analysis/cloud_checks.json]
"""
import argparse, glob, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'cloud'))
import gap_rule as gr            # noqa: E402
import cloud_split as cs         # noqa: E402
import score_clocks as sc        # noqa: E402


def signature(paths):
    """Six fitted settings, beta under the shared settings, and the bits per answer of the fit."""
    R = gr.Rows(np.asarray(paths).astype(int), 1, 100, first=5)
    S, b = gr.fit(R)
    beta, _ = gr.fit_beta(gr.SHARED, R)
    return dict(S, beta=beta, bits=b, die_bits=R.die_bits(), repeats=bool(R.repeats_seen))


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def temperature_batch(path, temp, seed, n=400):
    """n lists from GPT-2 small at another temperature (replies.answers, with the logits divided by temp)."""
    import torch
    import weightprov as wp, impacts as imp, replies as rp
    mdl, info, cfg0 = wp.open_model({'path': path}, mode='file')
    L = wp.Loaded(mdl, 'gpt2', cfg0, info)
    lay = wp.gpt2_layout(L.t, cfg0)
    cfg = dict(n_layer=lay[0], width=lay[1], n_head=lay[2], eps=1e-5, scale_by_layer=False, act='tanh')
    P = imp.to_torch(L)
    F = rp.FRAME
    num, comma, prompt, head = torch.tensor(F['num_ids']), F['comma_id'], F['prompt_ids'], P['wte.weight']
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        _, past0 = rp.step(P, cfg, torch.tensor([prompt[:-1]]))
        paths = torch.zeros(n, rp.K, dtype=torch.long)
        for s in range(0, n, 100):
            past, feed = past0, torch.full((100, 1), prompt[-1])
            for k in range(rp.K):
                h, past = rp.step(P, cfg, feed, past)
                p = ((h[:, -1] @ head[num].T).double() / temp).softmax(-1)
                pick = torch.multinomial(p, 1, generator=g).squeeze(1)
                paths[s:s + 100, k] = pick + 1
                feed = torch.stack([num[pick], torch.full((100,), comma)], 1)
    return paths.numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', default=os.path.join(HERE, 'records'))
    ap.add_argument('--gpt2')
    ap.add_argument('--bags', type=int, default=20)
    ap.add_argument('--pairs', type=int, default=30)
    ap.add_argument('--out')
    ap.add_argument('--perms', type=int, default=10000)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(11)
    names, M, T, fam, rows, meta = sc.load(a.records)
    n = len(names)
    paths = {m: M[m]['paths'].astype(int) for m in names}
    out = dict(src='internal', models=names, n_models=n)
    # ---- A3: the gap-rule signature
    sig = {m: signature(paths[m]) for m in names}
    keys = gr.NAMES + ['beta']
    X = np.array([[sig[m][k] for k in keys] for m in names])
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    D3 = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
    R = sc.readouts(M, names)
    DA, DB = R['A_level'].dist(), R['A_bounce'].dist()
    r3 = dict(family_score=sc.family_score(D3, fam), family_score_ci95=sc.family_score_boot(D3, fam, rng, 200),
              held_out=sc.held_out_stats(D3, fam, rng), mean_bits_per_answer=float(np.mean([sig[m]['bits'] for m in names])),
              mean_die_bits=float(np.mean([sig[m]['die_bits'] for m in names])))
    if n >= 4:
        r3['against_bounce'] = dict(zip(('spearman', 'mantel_p'), sc.mantel(DB, D3, a.perms, rng)))
        r3['against_A_level'] = dict(zip(('spearman', 'mantel_p'), sc.mantel(DA, D3, a.perms, rng)))
        r3['bounce_against_A_level'] = dict(zip(('spearman', 'mantel_p'), sc.mantel(DA, DB, a.perms, rng)))
    flat = [m for m in names if sig[m]['bits'] >= sig[m]['die_bits'] - 1e-4]      # the fit found nothing better than a fair die
    r3.update(collapsed_to_fair_die=len(flat), mean_abs_step={m: round(float(np.abs(np.diff(paths[m], axis=1)).mean()), 2) for m in names},
              share_of_lists_with_a_repeat={m: round(float(np.mean([len(set(r)) < len(r) for r in paths[m].tolist()])), 3) for m in names},
              note='The gap rule only pushes answers away from the last one and from earlier ones (gamma, kappa >= 0). A model whose answers are '
                   'drawn towards the last answer (mean step under the 33.3 of independent uniform draws, lists with repeats) is fitted best by all '
                   'pushes switched off, which is the fair die; its six settings then carry no signature, and the scores of A3 below are scores of noise.')
    out['A3_gap_rule'] = dict(settings=keys, signature={m: {k: round(float(v), 5) if not isinstance(v, bool) else v for k, v in sig[m].items()} for m in names}, **r3)
    # ---- setting or source, on batches whose answer is known
    verdicts = dict(same=[], source=[], setting=[])
    for m in [m for m in names if m in T]:
        v = cs.setting_or_source(T[m]['paths'].astype(int), paths[m])
        verdicts['same'].append(dict(suspect=m + ' (second seed)', reference=m, **v))
    seen = set()
    while len(verdicts['source']) < min(a.pairs, n * (n - 1)) and n > 1:
        i, j = rng.integers(0, n, 2)
        if i == j or (i, j) in seen:
            continue
        seen.add((int(i), int(j)))
        v = cs.setting_or_source(paths[names[i]], paths[names[j]])
        verdicts['source'].append(dict(suspect=names[i], reference=names[j], same_family=fam[i] == fam[j], **v))
    if a.gpt2 and 'openai-community/gpt2' in names:
        for temp in (0.8, 0.9, 1.1, 1.25):
            v = cs.setting_or_source(temperature_batch(a.gpt2, temp, seed=int(temp * 1000)), paths['openai-community/gpt2'])
            verdicts['setting'].append(dict(suspect='GPT-2 at temperature %.2f' % temp, reference='openai-community/gpt2', temperature=temp, **v))
    tally = lambda rows_, want: dict(n=len(rows_), right=sum(r['verdict'] == want for r in rows_), verdicts={v: sum(r['verdict'] == v for r in rows_) for v in ('same', 'setting', 'source')})
    out['setting_or_source'] = dict(expected_same=tally(verdicts['same'], 'same'), expected_setting=tally(verdicts['setting'], 'setting'),
                                    expected_source=tally(verdicts['source'], 'source'), cases=verdicts)
    # ---- unmixing pooled bags
    bags = []
    for b in range(a.bags if n >= 2 else 0):
        k = int(rng.integers(2, min(5, n) + 1))
        members = [names[i] for i in rng.choice(n, k, replace=False)]
        share = rng.dirichlet(np.ones(k) * 3)
        counts = np.maximum(50, np.round(share * 1000).astype(int))
        counts = np.minimum(counts, 400)
        lists, truth = [], []
        for q, (m, c) in enumerate(zip(members, counts)):
            idx = rng.choice(400, c, replace=False)
            lists.append(paths[m][idx]); truth += [q] * c
        truth = np.array(truth)
        true_share = counts / counts.sum()
        # (a) batches of 50, each from one model, unlabelled
        batches, owner = [], []
        for q, L in enumerate(lists):
            for s in range(0, len(L) - 49, 50):
                batches.append(L[s:s + 50]); owner.append(q)
        label, _ = cs.group_batches(batches, n_perm=100)
        # (b) the pooled bag, split by its tree
        pool = np.vstack(lists)
        cl, tests, _, _ = cs.find_clouds(pool)
        shares = np.sort(np.array([np.mean(cl == c) for c in sorted(set(cl))]))[::-1]
        ts = np.sort(true_share)[::-1]
        m_ = max(len(shares), len(ts))
        pad = lambda v: np.concatenate([v, np.zeros(m_ - len(v))])
        bags.append(dict(members=members, families=[fam[names.index(m)] for m in members], true_share=[round(float(x), 3) for x in true_share], n_lists=int(counts.sum()),
                         batches=dict(n=len(batches), groups_found=int(len(set(label))), ari=ari(owner, label)),
                         tree=dict(clouds_found=int(len(set(cl))), ari=ari(truth, cl), share_error=float(np.abs(pad(shares) - pad(ts)).sum() / 2))))
    if bags:
        out['unmixing'] = dict(n_bags=len(bags),
                               batches=dict(mean_ari=float(np.mean([b['batches']['ari'] for b in bags])), right_number_of_sources=int(sum(b['batches']['groups_found'] == len(b['members']) for b in bags))),
                               tree=dict(mean_ari=float(np.mean([b['tree']['ari'] for b in bags])), right_number_of_sources=int(sum(b['tree']['clouds_found'] == len(b['members']) for b in bags)),
                                         mean_share_error=float(np.mean([b['tree']['share_error'] for b in bags]))),
                               bags=bags)
    path = a.out or os.path.join(a.records, 'analysis', 'cloud_checks.json')
    json.dump(out, open(path, 'w'), indent=1)
    return out


if __name__ == '__main__':
    o = main()
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ('signature', 'cases', 'bags')} if isinstance(v, dict) else v) for k, v in o.items() if k != 'models'}, indent=1))
