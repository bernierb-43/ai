#!/usr/bin/env python3
"""report: the plots, angles.json and REPORT.md of PROVENANCE_PLAN.md steps 5 and 6. src: internal.

Reads the clock records and records/analysis/clock_scores.json, cloud_checks.json and finetune_angles.json, and writes,
all under records/analysis/:
  fig_plane.png      each model's weight angle from GPT-2 (log scale, whole-model ruler) against its answer angle from
                     GPT-2, one panel per clock on the same weight axis; the training sequences drawn as paths
  fig_closure.png    each clock's move per degree of weight change, along the fine-tune
  fig_concordia.png  clock A against the best other clock, for every model
  angles.json        the layout of angles_v1.json (a `models` key with the same fields) plus one block per clock
  REPORT.md          the numbers, each with the file it comes from

  python report.py [--records records]
"""
import argparse, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_clocks as sc        # noqa: E402

GPT2 = 'openai-community/gpt2'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
# fixed order, validated (dataviz validate_palette.js, light surface); a family keeps its colour and its marker
FAMILY_STYLE = [('openai-gpt2', '#257de0', 'o', 'GPT-2 small'), ('distilgpt2', '#f47230', 's', 'DistilGPT-2'), ('dialogpt', '#00b894', '^', 'DialoGPT'),
                ('gpt2-medium', '#f2a600', 'D', 'GPT-2 medium'), ('gpt2-large', '#ee7fac', 'v', 'GPT-2 large'), ('gpt2-xl', '#008a17', 'P', 'GPT-2 XL')]
OTHER = ('#8a8a8a', 'x', 'own family (unrelated seed or root)')
PANELS = [('A_level', 'Clock A: number lists'), ('B_rare_k8', 'Clock B: after 8 undertrained tokens'), ('C', 'Clock C: unprompted'), ('D_f600', 'Clock D: after 600 filler tokens')]


def style(f):
    for key, col, mk, lab in FAMILY_STYLE:
        if f == key:
            return col, mk, lab
    return OTHER


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', default=os.path.join(HERE, 'records'))
    a = ap.parse_args(argv)
    A = os.path.join(a.records, 'analysis')
    names, M, T, fam, rows, meta = sc.load(a.records)
    R = sc.readouts(M, names)
    D = {k: r.dist() for k, r in R.items()}
    scores = json.load(open(os.path.join(A, 'clock_scores.json')))
    num = lambda x: float(x) if x not in (None, '') else None
    g = names.index(GPT2)
    w = {m: num(rows.get(m, {}).get('deg_all_gpt2')) for m in names}
    wb = {m: num(rows.get(m, {}).get('deg_blocks_med_gpt2')) for m in names}
    best = (scores.get('combination') or {}).get('best_other') or 'C'
    floor = 0.005                                                   # copies (0 deg) are drawn at the left edge of the log axis

    # ---------------- the plane
    panels = [p for p in PANELS if p[0] in D]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, title) in zip(axes, panels):
        clean(ax)
        xs = np.logspace(-2.5, 2.3, 200)
        for slope in (1, 10, 100):                                    # guide lines: fixed degrees of answer per degree of weight
            ax.plot(xs, slope * xs, color='#c8c8c8', lw=1, zorder=1)
            ax.text(80 / slope * 1.12, 80, '%d° per °' % slope, fontsize=7, color=MUTED, ha='left', va='center')
        for f in sorted(set(fam), key=lambda f: [s[0] for s in FAMILY_STYLE].index(f) if f in [s[0] for s in FAMILY_STYLE] else 99):
            idx = [i for i, m in enumerate(names) if fam[i] == f and w[m] is not None and i != g]
            if idx:
                col, mk, lab = style(f)
                ax.scatter([max(w[names[i]], floor) for i in idx], [D[key][g, i] for i in idx], s=26, marker=mk, color=col, edgecolor='white' if mk != 'x' else None, linewidth=0.5 if mk != 'x' else 1, zorder=3,
                           label=lab if ax is axes[0] else None)
        for label, seq in sc.SEQUENCES.items():
            pts = [(max(w[m], floor), D[key][g, names.index(m)]) for m in seq if m in names and w.get(m) is not None and m != GPT2]
            if len(pts) >= 2:
                ax.plot(*zip(*pts), color=INK, lw=1.4, zorder=4)
                ax.annotate(label, pts[-1], textcoords='offset points', xytext=(-4, 6) if 'licence' in label else (6, -10), ha='right' if 'licence' in label else 'left', fontsize=7.5, color=INK)
        ax.set_xscale('log'); ax.set_xlim(0.004, 120); ax.set_ylim(0, 92)
        ax.set_title(title, fontsize=10, loc='left', color=INK)
        ax.set_xlabel('weight angle from GPT-2, whole model (degrees, log)', fontsize=8.5, color=INK)
    axes[0].set_ylabel('answer angle from GPT-2 (degrees)', fontsize=8.5, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    _u = dict(zip(labels, handles)); labels, handles = list(_u), list(_u.values())
    if handles:
        fig.legend(handles, labels, loc='lower center', ncol=min(7, len(labels)), frameon=False, fontsize=8)
    fig.suptitle('The plane: how far the answers have moved for how far the weights have moved (models of GPT-2 small\'s shape; src: internal)', fontsize=10.5, x=0.01, ha='left', color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(os.path.join(A, 'fig_plane.png'), dpi=150)
    plt.close(fig)

    # ---------------- the closure chart
    clo = scores.get('closure', {}).get('GPT-2 licence fine-tune') or []
    if clo:
        keys = [k for k in ('A_level', 'A_bounce', 'B_rare_k8', 'B_common_k8', 'C', 'D_f300', 'D_f600', 'D_f900') if k in clo[0]['clocks'] and k != 'A_bounce']
        fig, ax = plt.subplots(figsize=(8.4, 4.2))
        clean(ax)
        shades = ['#9dc8f7', '#519ced', '#1757ac']                    # one hue, light to dark: 1, 10, 100 steps
        wd = 0.26
        for s, (st, c) in enumerate(zip(clo, shades)):
            vals = [st['per_degree'][k] for k in keys]
            bars = ax.bar(np.arange(len(keys)) + (s - 1) * wd, vals, wd * 0.9, color=c, label='%s step%s (%.3f° of weights)' % (st['model'].split('step')[-1], '' if st['model'].endswith('step1') else 's', st['weights_deg_all']))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, '%.0f' % v, ha='center', va='bottom', fontsize=7, color=INK)
        ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels([k.replace('_', ' ') for k in keys], fontsize=8.5, color=INK)
        ax.set_ylabel('degrees of answer per degree of weight', fontsize=8.5, color=INK)
        ax.set_title('Closure: how far each clock moves per degree of weight change, along the licence-text fine-tune of GPT-2\n(high closure would be a small bar; src: internal)', fontsize=10, loc='left', color=INK)
        _h, _l = ax.get_legend_handles_labels(); _u = dict(zip(_l, _h)); ax.legend(list(_u.values()), list(_u), frameon=False, fontsize=8)
        ax.grid(axis='x', visible=False)
        fig.tight_layout()
        fig.savefig(os.path.join(A, 'fig_closure.png'), dpi=150)
        plt.close(fig)

    # ---------------- the concordia analogue
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    clean(ax)
    order = [s[0] for s in FAMILY_STYLE]
    for f in sorted(set(fam), key=lambda f: order.index(f) if f in order else 99):
        idx = [i for i in range(len(names)) if fam[i] == f and i != g]
        if idx:
            col, mk, lab = style(f)
            ax.scatter([D[best][g, i] for i in idx], [D['A_level'][g, i] for i in idx], s=28, marker=mk, color=col, edgecolor='white' if mk != 'x' else None, linewidth=0.5 if mk != 'x' else 1, label=lab, zorder=3)
    ax.set_xlabel('%s: angle from GPT-2 (degrees)' % best.replace('_', ' '), fontsize=9, color=INK)
    ax.set_ylabel('A level: angle from GPT-2 (degrees)', fontsize=9, color=INK)
    ax.set_title('Clock A against %s, every model with answers (src: internal)' % best.replace('_', ' '), fontsize=10, loc='left', color=INK)
    _h, _l = ax.get_legend_handles_labels(); _u = dict(zip(_l, _h)); ax.legend(list(_u.values()), list(_u), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(A, 'fig_concordia.png'), dpi=150)
    plt.close(fig)

    # ---------------- angles.json, in the layout of angles_v1.json
    v1 = json.load(open(os.path.join(A, 'angles_v1.json')))
    P = {m: sc.unit(M[m]['probe_probs']) for m in names}             # (probes, places, 100)
    ang = lambda x, y: np.degrees(np.arccos(np.clip((x * y).sum(-1), -1, 1)))
    models = {}
    for f in sorted(glob.glob(os.path.join(a.records, 'clocks', '*.npz'))):
        name = os.path.basename(f)[:-4].replace('__', '/', 1)
        if name == 'clock_c_gpt2_full':
            continue
        z = np.load(f, allow_pickle=False)
        e = dict(matrices=[str(x) for x in z['matrices']], w99=[round(float(x), 5) for x in z['w99']], rms=[round(float(x), 5) for x in z['rms']],
                 sv=np.round(z['sv'].astype(float), 4).tolist(), shapes=z['shapes'].tolist(), answers=name in P)
        if name in P:
            i = names.index(name)
            r = rows.get(name, {})
            e.update(mass=num(r.get('mass_probe')), iter_step=np.round(ang(P[name][:, :-1], P[name][:, 1:]).mean(0), 3).tolist(),
                     iter_from_first=np.round(ang(P[name][:, :1], P[name][:, 1:]).mean(0), 3).tolist(),
                     to_base=np.round(ang(P[name], P[GPT2]).mean(0), 3).tolist(), to_base_mean=round(float(D['A_level'][g, i]), 3),
                     family=fam[i], weights=dict(deg_all_gpt2=w[name], deg_blocks_med_gpt2=wb[name], root=r.get('root') or None, deg_all_root=num(r.get('deg_all_root')),
                                                 deg_blocks_med_root=num(r.get('deg_blocks_med_root'))),
                     clocks={k: dict(to_base_mean=round(float(D[k][g, i]), 3)) for k in D if k != 'A_level'},
                     clock_mass=dict(B_rare=num(r.get('mass_b_rare')), B_common=num(r.get('mass_b_common')), D=num(r.get('mass_d'))),
                     clock_C=dict(deg_full_to_gpt2_median=num(r.get('c_deg_full_med')), deg_stored_to_gpt2_median=num(r.get('c_deg_stored_med'))))
        models[name] = e
    H = np.stack([np.sqrt(np.clip(M[m]['probe_probs'].astype(np.float64), 0, None)).mean(0) for m in names])     # (models, places, 100)
    X = H.reshape(-1, H.shape[-1]); X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    pc = (X @ Vt[:2].T).reshape(len(names), -1, 2)
    train = {}
    for label, seq in sc.SEQUENCES.items():
        have = [m for m in seq if m in names]
        if len(have) == len(seq):
            train[label] = dict(models=seq, theta={k: [round(float(D[k][names.index(seq[0]), names.index(m)]), 4) for m in seq] for k in D},
                                weights_deg_all=[w[m] if seq[0] == GPT2 else None for m in seq])
    out = dict(src='internal GPT-2 runs + weight-provenance clocks (open-weight models only)', angle=v1['angle'], models=models, train=train,
               pca=dict(note=v1['pca']['note'], explained=np.round(S[:8] ** 2 / (S ** 2).sum(), 4).tolist(), n_points=int(X.shape[0]), n_models=len(names),
                        paths={m: np.round(pc[i], 5).tolist() for i, m in enumerate(names)}),
               clocks=dict(readouts=sorted(D), note='per model: clocks[readout].to_base_mean is the angle to GPT-2 on that readout; to_base_mean is clock A, as before'))
    json.dump(out, open(os.path.join(A, 'angles.json'), 'w'))
    print('figures, angles.json written for %d models with answers, %d in all; best other clock: %s' % (len(names), len(models), best))


if __name__ == '__main__':
    main()
