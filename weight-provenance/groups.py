"""Step 4a: the nondimensional groups and the response surface, from the records the runners captured.

Open-weight models only (src: internal). Nothing is sampled again: every setting was captured in one pass
(rare/common tokens per probe 2, 4, 8, 16; filler 0 to 900; all 200 probes), so smaller budgets are subsampled here.

Separation is measured two ways for each setting: the family score (chance a same-family pair is closer than a
different-family pair) and the whole-model hold-out (nearest other model's family, balanced accuracy). Settings are
chosen on the tuning half of the families and read off on the report half (the split of score_clocks.py).

Writes records/analysis/groups.json.

    python groups.py
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_clocks as sc  # noqa: E402

BUDGETS = [5, 10, 25, 50, 100, 200]
DRAWS = 20
WINDOW = 64            # tokens per training window in finetune.py (the only fine-tune whose window is known)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def sep(D, fam, idx):
    idx = np.asarray(idx)
    Ds, fs = D[np.ix_(idx, idx)], [fam[i] for i in idx]
    fsc = sc.family_score(Ds, fs)
    acc = sc.held_out(Ds, fs)[0]
    return dict(family_score=None if fsc is None else round(fsc, 4), held_out=None if acc is None else round(acc, 4))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', default=os.path.join(HERE, 'records'))
    a = ap.parse_args(argv)
    A = os.path.join(a.records, 'analysis')
    names, M, T, fam, rows, meta = sc.load(a.records)
    S = json.load(open(os.path.join(A, 'clock_scores.json')))
    frame = json.load(open(os.path.join(HERE, 'replies_frame.json')))
    tune_f = set(S['split']['tune_families'])
    tune = [i for i, f in enumerate(fam) if f in tune_f]
    rep = [i for i, f in enumerate(fam) if f not in tune_f]
    R = sc.readouts(M, names)
    rng = np.random.default_rng(sc.SPLIT_SEED)
    out = dict(src='internal', n_models=len(names), n_tune=len(tune), n_report=len(rep),
               note='settings are chosen on the tuning half by family score; the report half is read at the chosen setting')

    # ---- response surface: every captured setting, both halves
    surf = {k: dict(tune=sep(r.dist(), fam, tune), report=sep(r.dist(), fam, rep), all=sep(r.dist(), fam, range(len(names)))) for k, r in R.items()}
    out['surface_settings'] = surf
    chosen = {}
    for clock, keys in (('B_rare', [k for k in R if k.startswith('B_rare')]), ('B_common', [k for k in R if k.startswith('B_common')]),
                        ('D', [k for k in R if k.startswith('D_')])):
        if keys:
            best = max(keys, key=lambda k: surf[k]['tune']['family_score'] or 0)
            chosen[clock] = dict(setting=best, tune=surf[best]['tune'], report=surf[best]['report'],
                                 spread_on_tune=round(max(surf[k]['tune']['family_score'] for k in keys) - min(surf[k]['tune']['family_score'] for k in keys), 4))
    out['chosen'] = chosen

    # ---- probe budget: subsample probes (contexts for clock C)
    bud = {}
    for k in ['A_level', 'A_bounce', 'C'] + [c['setting'] for c in chosen.values()]:
        r, res = R[k], {}
        for nb in [b for b in BUDGETS if b < r.P] + [r.P]:
            v = dict(tune=[], report=[])
            for _ in range(1 if nb == r.P else DRAWS):
                D = r.dist(rng.choice(r.P, nb, replace=False))
                for h, idx in (('tune', tune), ('report', rep)):
                    s = sep(D, fam, idx)
                    v[h].append([s['family_score'], s['held_out']])
            res[str(nb)] = {h: dict(family_score=round(float(np.mean([x[0] for x in v[h]])), 4), held_out=round(float(np.mean([x[1] for x in v[h]])), 4),
                                    held_out_sd=round(float(np.std([x[1] for x in v[h]])), 4)) for h in v}
        full = res[str(r.P)]['tune']['held_out']
        need = next(int(n) for n in res if res[n]['tune']['held_out'] >= 0.95 * full)
        bud[k] = dict(by_probes=res, probes_needed=need, pi_budget=round(r.P / need, 2),
                      note='probes_needed: fewest probes whose hold-out accuracy on the tuning half reaches 95% of the full-budget value')
    out['budget'] = bud

    # ---- the groups
    g = names.index('openai-community/gpt2')
    w = np.array([num(rows.get(m, {}).get('deg_all_gpt2')) if num(rows.get(m, {}).get('deg_all_gpt2')) is not None else np.nan for m in names])
    desc = np.array([f == 'openai-gpt2' and i != g and w[i] > 0 for i, f in enumerate(fam)])
    q = lambda x: [round(float(v), 4) for v in np.nanpercentile(x, [25, 50, 75])]
    col = lambda c: np.array([num(rows.get(m, {}).get(c)) if num(rows.get(m, {}).get(c)) is not None else np.nan for m in names])
    groups = dict(
        pi_noise={k: S['readouts'][k]['noise'] for k in S['readouts']},
        pi_closure=dict(note='degrees of answer per degree of weight (whole model), GPT-2 small descendants against GPT-2; quartiles',
                        n=int(desc.sum()), readouts={k: q(R[k].dist()[g][desc] / w[desc]) for k in R}),
        pi_dose=dict(note='relative weight change 2 sin(angle / 2) of GPT-2 small descendants from GPT-2 (whole model); quartiles',
                     quartiles=q(2 * np.sin(np.radians(w[desc]) / 2)),
                     licence_fine_tune={m: round(float(2 * np.sin(np.radians(w[names.index(m)]) / 2)), 6) for m in names if m.startswith('internal/gpt2-licences')}),
        pi_mass={c: dict(quartiles=q(col(c)), below_half=int(np.nansum(col(c) < 0.5))) for c in ('mass_probe', 'mass_b_rare', 'mass_b_common', 'mass_d')},
    )
    P0 = len(frame['prompt_ids']) if isinstance(frame.get('prompt_ids'), list) else int(frame.get('prompt_ids', 50))
    groups['pi_window'] = dict(note='position of the first read token / %d-token training window of the licence fine-tune (finetune.py); '
                                    'window lengths of hub fine-tunes are not published, so the group is known for that one sequence only' % WINDOW,
                               by_filler={str(f): round((P0 + f) / WINDOW, 2) for f in frame['D_FILL']})
    ft = np.asarray(json.load(open(os.path.join(HERE, 'finetune_text_tokens.json')))['ids']).ravel()
    cnt = np.bincount(ft, minlength=50257)
    groups['pi_exposure'] = dict(
        note='licence fine-tune only: occurrences of the preamble tokens in the %d training tokens. The pre-training frequency is not '
             'available for any model here, so the ratio itself cannot be formed; a zero count makes it zero whatever the denominator. '
             'For hub fine-tunes the training text is unknown.' % len(ft),
        rare_tokens_seen=int(cnt[frame['rare_ids']].sum()), rare_tokens_with_any=int((cnt[frame['rare_ids']] > 0).sum()),
        common_tokens_seen=int(cnt[frame['common_ids']].sum()), common_tokens_with_any=int((cnt[frame['common_ids']] > 0).sum()),
        common_share_of_training_tokens=round(float(cnt[frame['common_ids']].sum() / len(ft)), 5))
    out['groups'] = groups
    json.dump(out, open(os.path.join(A, 'groups.json'), 'w'), indent=1)

    for k, v in surf.items():
        print('%-13s tune %s  report %s' % (k, v['tune'], v['report']))
    print('chosen', json.dumps(chosen))
    for k, v in bud.items():
        print(k, 'needed', v['probes_needed'], 'pi_budget', v['pi_budget'], {n: x['tune']['held_out'] for n, x in v['by_probes'].items()})
    print(json.dumps({k: groups[k] for k in ('pi_closure', 'pi_dose', 'pi_mass', 'pi_window', 'pi_exposure')})[:1800])


if __name__ == '__main__':
    main()
