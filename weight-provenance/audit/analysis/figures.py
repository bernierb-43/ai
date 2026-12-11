"""Figures from result JSONs only (records/audit/B3-B6, B11, records/e1/e1_summary.json if present). src: internal.
Teacher-forced (B6, lab models) and hub-clock numbers are never on one axis. Output: records/audit/figs/*.png at 150 dpi."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WP = os.path.abspath(os.path.join(HERE, '..', '..'))
REC = os.path.join(WP, 'records', 'audit'); OUT = os.path.join(REC, 'figs')
READ = ['A_level', 'A_bounce', 'B_rare_k8', 'B_common_k8', 'C', 'D_f600']
LAB = ['A level', 'A bounce', 'B rare 8', 'B common 8', 'C', 'D 600']
C1, C2, C3 = '#1f77b4', '#d62728', '#7f7f7f'
plt.rcParams.update({'font.size': 11, 'axes.grid': True, 'grid.alpha': .25, 'axes.spines.top': False, 'axes.spines.right': False})
written, skipped = [], []


def J(path):
    p = path if os.path.isabs(path) else os.path.join(REC, path)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name, src):
    fig.text(0.01, 0.005, 'Source: %s (src: internal, open-weight models)' % src, fontsize=8, color='#444', ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(OUT, name), dpi=150); plt.close(fig); written.append((name, src))


def err(ci, pt): return [[pt - ci[0]], [ci[1] - pt]]


def fig_b3(B3, B11):
    fig, ax = plt.subplots(figsize=(9, 5))
    ys = np.arange(len(READ))
    sets = [('B3 proxy control (5 families, %d models)' % B3['subsets']['all kept (5 families)']['readouts']['A_level']['n_models'], B3['subsets']['all kept (5 families)']['readouts'], C3, -.15)]
    if B11 and 'partial_mantel' in B11:
        p = B11['partial_mantel']['primary']; sets.append(('B11 real specimen-angle control (%s; %d models)' % (', '.join(p['families']), p['readouts']['A_level']['n_models']), p['readouts'], C1, .15))
    for lab, ro, c, o in sets:
        r = np.array([ro[k]['partial_r'] for k in READ]); ci = np.array([ro[k]['ci95'] for k in READ])
        ax.errorbar(r, ys + o, xerr=[r - ci[:, 0], ci[:, 1] - r], fmt='o', color=c, capsize=3, label=lab)
    ax.axvline(0, color='k', lw=1); ax.set_yticks(ys); ax.set_yticklabels(LAB); ax.invert_yaxis()
    ax.set_xlabel('partial Spearman r (answer distance vs same family | weight angle); negative = ancestry')
    ax.set_title('B3 and B11: same-family effect at controlled weight angle (95% bootstrap CI)'); ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    save(fig, 'B3_B11_partial_r.png', 'records/audit/B3.json, B11.json')


def fig_b4(B4):
    ks = list(B4['readouts']); fig, ax = plt.subplots(figsize=(9, 5)); ys = np.arange(len(ks))
    pt = np.array([B4['readouts'][k]['w50_point'] for k in ks]); ci = np.array([B4['readouts'][k]['ci95_all'] for k in ks])
    ax.errorbar(pt, ys, xerr=[pt - ci[:, 0], ci[:, 1] - pt], fmt='o', color=C1, capsize=3)
    ax.set_xscale('log'); ax.set_yticks(ys); ax.set_yticklabels(ks); ax.invert_yaxis()
    ax.set_xlabel('w50: weight angle to the root at which half the above-chance family signal is gone (degrees, log axis)')
    ax.set_title('B4: w50 per readout, point and 95% bootstrap interval'); save(fig, 'B4_w50.png', 'records/audit/B4.json')


def fig_b5(B5):
    fig, ax = plt.subplots(figsize=(9, 5))
    items = [('overall', B5['W'], B5['ci95']), ('dose removed', B5['W_after_removing_weight_dose']['W'], B5['W_after_removing_weight_dose']['ci95'])]
    for i, (l, w, ci) in enumerate(items): ax.errorbar([i], [w], yerr=err(ci, w), fmt='o', color=C1, capsize=4)
    loo = B5['leave_one_clock_out']; names = list(loo)
    ax.bar(np.arange(len(names)) + 3, [loo[k] for k in names], color=C3, alpha=.7)
    ax.set_xticks(range(2 + 1 + len(names))); ax.set_xticklabels(['overall', 'dose\nremoved', ''] + [n.replace('without_', 'w/o\n').replace('_', ' ') for n in names], fontsize=8)
    ax.axhline(1 / 6, color=C2, ls='--', lw=1, label='chance (1/m, m = 6 clocks)'); ax.set_ylim(0, 1); ax.legend(fontsize=8)
    ax.set_ylabel("Kendall's W (concordance of 6 clocks, 0 to 1)"); ax.set_title("B5: Kendall's W, %d GPT-2 small descendants (points: 95%% CI; bars: leave one clock out, no CI)" % B5['n_models'], fontsize=10)
    save(fig, 'B5_kendall_w.png', 'records/audit/B5.json')


def fig_b6(B6):
    fams = ['tok', 'wq', 'wk', 'wv', 'wo', 'w1', 'w2', 'w3']; cols = plt.cm.tab10(np.arange(len(fams)))
    panels = [('stories260K', B6['cells'])] + ([('stories15M', B6['stories15M']['cells'])] if B6.get('stories15M') else [])
    fig, axs = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5.5), sharey=True, squeeze=False)
    for ax, (name, cells) in zip(axs[0], panels):
        ax.axhspan(.9, 1.1, color='#2ca02c', alpha=.2, label='band 0.9 to 1.1')
        for f, c in zip(fams, cols):
            cs = [x for x in cells if x['tensor'] == f and x['pred_mean_deg'] > 0]
            if not cs: continue
            cs.sort(key=lambda x: x['pred_mean_deg']); x = np.array([k['pred_mean_deg'] for k in cs]); y = np.array([k['ratio'] for k in cs]); ci = np.array([k['ratio_ci95'] for k in cs])
            ax.plot(x, y, '-', color=c, lw=.8, alpha=.6); ax.errorbar(x, y, yerr=[np.clip(y - ci[:, 0], 0, None), np.clip(ci[:, 1] - y, 0, None)], fmt='o', ms=4, color=c, capsize=2, label=f)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.axhline(1, color='k', lw=1)
        ax.set_xlabel('predicted angle, first-order Fisher-Rao (degrees, log axis)'); ax.set_title(name + ' (lab model, teacher-forced)'); ax.legend(fontsize=7, ncol=2)
    axs[0][0].set_ylabel('measured / predicted angle (log axis)')
    fig.suptitle('B6: teacher-forced answer angle on lab models, not a hub-model clock', fontsize=11)
    save(fig, 'B6_fisher_rao.png', 'records/audit/B6.json')


def fig_b11(B11):
    v = B11['validation_points']; x, y = np.array(v['whole_model_deg']), np.array(v['specimen_deg'])
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.5)); ax = axs[0]
    ax.scatter(x, y, s=14, color=C1, alpha=.7); lo, hi = max(min(x.min(), y[y > 0].min()), 1e-3), max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1, label='y = x'); ax.set_xscale('log'); ax.set_yscale('log')
    c = B11['validation']['concat3']; ax.set_xlabel('whole-model angle to GPT-2 (degrees, log axis)'); ax.set_ylabel('specimen-ruler angle to GPT-2 (degrees, log axis)')
    ax.text(.02, .02, 'specimen angle 0 drawn at the axis floor', transform=ax.transAxes, fontsize=7); ax.set_title('Validation (n = %d): Spearman %.3f, 95%% CI %.3f to %.3f' % (B11['validation']['n'], c['spearman'], *c['ci95']), fontsize=10); ax.legend()
    if 'pairs_A_level' in B11:
        P = B11['pairs_A_level']; a, d, sm = (np.array(P[k]) for k in ('angle_deg', 'answer_deg', 'same_family'))
        for flag, c, l in ((0, C2, 'different family'), (1, C1, 'same family')): axs[1].scatter(a[sm == flag], d[sm == flag], s=3, color=c, alpha=.25, label=l)
        axs[1].set_xlabel('pairwise specimen-ruler weight angle (degrees)'); axs[1].set_ylabel('answer distance, clock A level (degrees)')
        axs[1].set_title('Answer distance vs pairwise weight angle (hub models)', fontsize=10); axs[1].legend(markerscale=4, fontsize=8)
    ax = axs[2]
    if 'matched_dose' in B11:
        ks = READ; ys = np.arange(len(ks)); md = B11['matched_dose']
        d = np.array([md[k]['mean_diff_deg'] for k in ks]); ci = np.array([md[k]['ci95'] for k in ks])
        ax.errorbar(d, ys, xerr=[d - ci[:, 0], ci[:, 1] - d], fmt='o', color=C1, capsize=3); ax.axvline(0, color='k', lw=1)
        ax.set_yticks(ys); ax.set_yticklabels(LAB); ax.invert_yaxis()
        ax.set_xlabel('answer distance: same minus different family (degrees)')
        ax.set_title('Matched dose (binned specimen angle): negative = same family closer', fontsize=10)
    else: ax.text(.5, .5, 'validation failed; no Mantel run', ha='center'); ax.axis('off')
    save(fig, 'B11_validation_matched_dose.png', 'records/audit/B11.json')


def fig_bh(tests):
    names = [t[0] for t in tests]; raw = np.array([t[1] for t in tests]); m = len(raw)
    o = np.argsort(raw); adj = np.empty(m); run = 1.0
    for r in range(m - 1, -1, -1): run = min(run, raw[o[r]] * m / (r + 1)); adj[o[r]] = run
    fig, ax = plt.subplots(figsize=(9, 5)); x = np.arange(m)
    ax.bar(x - .2, raw, .4, color=C3, label='raw p'); ax.bar(x + .2, adj, .4, color=C1, label='BH-adjusted p')
    ax.axhline(.05, color=C2, ls='--', label='q = 0.05'); ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel('test-level p (log axis)'); ax.set_title('Benjamini-Hochberg over %d audit tests' % m); ax.legend(fontsize=8)
    save(fig, 'BH_summary.png', 'records/audit/B3.json, B4.json, B5.json, B6.json, B11.json')
    return adj


def fig_e1(E):
    """E1 partial fine-tunes (hub-style clocks on GPT-2 small checkpoints): clock angle against whole-model weight angle,
    and degrees per degree against step, one panel per main readout. Single run per cell: no CIs exist."""
    ks = ['A_level', 'B_rare_k8', 'C', 'D_f600']; ls = ['A level', 'B rare 8', 'C', 'D 600']
    M = E['methods']; meths = list(M); cols = dict(zip(meths, plt.cm.tab10(np.arange(len(meths)))))
    steps = lambda m: sorted((k for k in M[m] if k.isdigit()), key=int)
    for name, xkey, ylab, logy in (('E1_clock_vs_weight.png', 'deg_all', 'clock angle to GPT-2 (degrees)', False),
                                   ('E1_degrees_per_degree.png', 'step', 'degrees of answer per degree of weight', True)):
        fig, axs = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4.8), sharey=True)
        for ax, k, l in zip(axs, ks, ls):
            for m in meths:
                st = steps(m); x = [M[m][s]['deg_all'] if xkey == 'deg_all' else int(s) for s in st]
                y = [M[m][s]['clock_deg'][k] if xkey == 'deg_all' else M[m][s]['deg_per_deg'][k] for s in st]
                ax.plot(x, y, 'o-', color=cols[m], label=m, ms=4)
                if xkey == 'deg_all':
                    for xi, yi, s in zip(x, y, st): ax.annotate(s, (xi, yi), fontsize=6, xytext=(2, 2), textcoords='offset points')
            ax.set_xscale('log'); ax.set_title(l)
            if logy: ax.set_yscale('log')
            ax.set_xlabel('whole-model weight angle to GPT-2 (degrees, log axis)' if xkey == 'deg_all' else 'training step (log axis)')
        axs[0].set_ylabel(ylab); axs[0].legend(fontsize=8)
        fig.suptitle('E1: five ways to fine-tune GPT-2 small on the licence text (hub-style clocks, one run per cell, no CI; step labels at points)' if xkey == 'deg_all' else 'E1: degrees per degree by method and step (one run per cell, no CI)', fontsize=10)
        save(fig, name, 'records/e1/e1_summary.json')


def main():
    os.makedirs(OUT, exist_ok=True)
    B3, B4, B5, B6, B11 = (J(n + '.json') for n in ('B3', 'B4', 'B5', 'B6', 'B11'))
    E1 = J(os.path.join(WP, 'records', 'e1', 'e1_summary.json'))
    fig_b3(B3, B11); fig_b4(B4); fig_b5(B5); fig_b6(B6)
    if B11: fig_b11(B11)
    tests = [(n, d['test_p_for_BH']) for n, d in (('B3', B3), ('B4', B4), ('B5', B5), ('B6', B6), ('B11', B11)) if d]
    adj = fig_bh(tests)
    if E1: fig_e1(E1)
    else: skipped.append('E1 (records/e1/e1_summary.json not found)')
    lines = ['# Audit figures', '', 'Written by `audit/analysis/figures.py` from result JSONs only; 150 dpi. B6 (teacher-forced, lab models) is kept apart from hub-clock figures.', '',
             '| PNG | Source |', '|---|---|'] + ['| %s | %s |' % w for w in written]
    if skipped: lines += ['', 'Skipped: ' + '; '.join(skipped)]
    open(os.path.join(OUT, 'README.md'), 'w').write('\n'.join(lines) + '\n')
    print('written', [w[0] for w in written], 'skipped', skipped); print('BH', dict(zip([t[0] for t in tests], np.round(adj, 5))))


if __name__ == '__main__':
    main()
