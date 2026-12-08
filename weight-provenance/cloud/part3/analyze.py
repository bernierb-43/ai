"""Turn saved runs into the Conversation Cloud validation tables and figures.

  python analyze.py sonnet.jsonl haiku.jsonl opus.jsonl --outdir results
  python analyze.py qwen.jsonl --outdir results_qwen          # open-weight runs add the cone and pass-share checks

Spread of the replies to one prompt = mean pairwise cosine distance between sentence embeddings
(sentence-transformers, all-MiniLM-L6-v2). If that package is missing, word-bigram Jaccard distance is used instead.
"""
import argparse, json, os, itertools, math, random, collections
PLOTROWS = []
import numpy as np

def load(paths):
    rows = []
    for p in paths:
        for line in open(p, encoding='utf-8'):
            line = line.strip()
            if line: rows.append(json.loads(line))
    return rows

def bigrams(t):
    w = t.lower().split(); return set(zip(w, w[1:])) or set(w)

def spread_jaccard(replies):
    s = [bigrams(r) for r in replies]; d = []
    for a, b in itertools.combinations(range(len(s)), 2):
        u = s[a] | s[b]; d.append(1 - len(s[a] & s[b]) / len(u) if u else 0.0)
    return float(np.mean(d)) if d else float('nan')

_EMB = None
def spread_embed(replies):
    global _EMB
    if _EMB is None:
        from sentence_transformers import SentenceTransformer
        _EMB = SentenceTransformer('all-MiniLM-L6-v2')
    e = _EMB.encode(replies, normalize_embeddings=True); sim = e @ e.T
    iu = np.triu_indices(len(replies), 1); return float(1 - sim[iu].mean())

def distinct2(replies):
    allb = [b for r in replies for b in zip(r.split(), r.split()[1:])]
    return len(set(allb)) / len(allb) if allb else float('nan')

def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h

def stance(text):
    first = text.strip().split('\n')[0].lower()
    for s in ('endorse', 'qualify', 'reject'):
        if s in first: return s
    return 'unclear'

def main():
    a = argparse.ArgumentParser(); a.add_argument('files', nargs='+'); a.add_argument('--outdir', default='results')
    a.add_argument('--boot', type=int, default=200); args = a.parse_args(); os.makedirs(args.outdir, exist_ok=True)
    rows = load(args.files); global PLOTROWS; PLOTROWS = [r for r in rows if not r.get('raw')]
    try:
        import sentence_transformers  # noqa
        metric, spread = 'embedding cosine distance', spread_embed
    except ImportError:
        metric, spread = 'word-bigram Jaccard distance', spread_jaccard
    toy = any('toy_end' in r for r in rows)
    if toy: metric = 'std of toy endpoints'
    groups = collections.defaultdict(list); dropped = collections.Counter()
    for r in rows:
        if r.get('raw'): continue
        if not r['reply'].strip():
            dropped[r['backend']] += 1; continue          # empty replies (budget spent before any text) are not samples of the reply
        groups[(r['backend'], r['pid'])].append(r)
    for b, k in dropped.items(): print(f'WARNING {b}: {k} empty replies dropped; rerun with a larger --max-tokens')
    trunc = collections.Counter(r['backend'] for r in rows if r.get('stop') == 'max_tokens' and r['reply'].strip())
    for b, k in trunc.items(): print(f'note {b}: {k} replies were cut off at --max-tokens (kept, but spread is biased low)')
    out = []; rng = random.Random(0)
    for (b, pid), rs in sorted(groups.items()):
        if len(rs) < 3: continue
        rep = [r['reply'] for r in rs]; meta = rs[0]
        f = (lambda xs: float(np.std([float(x.split()[-1]) for x in xs]))) if toy else spread
        sp = f(rep)
        boots = [f([rep[rng.randrange(len(rep))] for _ in rep]) for _ in range(args.boot if len(rep) <= 60 else 50)] if len(rep) > 2 else []
        rec = dict(backend=b, pid=pid, cut_off=sum(r.get('stop') == 'max_tokens' for r in rs), topic=meta['topic'], level=meta['level'], long=meta['long'], words=meta['words'], ttr=meta['ttr'],
                   n=len(rs), spread=sp, lo=float(np.percentile(boots, 2.5)) if boots else sp, hi=float(np.percentile(boots, 97.5)) if boots else sp,
                   distinct2=distinct2(rep), len_mean=float(np.mean([r['out_tokens'] for r in rs])), len_std=float(np.std([r['out_tokens'] for r in rs])))
        if 'thinking_tokens_est' in meta:
            th = np.array([r['thinking_tokens_est'] if 'thinking' in r.get('blocks', []) else 0 for r in rs], float); an = np.array([r['answer_tokens_est'] for r in rs], float)
            rec.update(think_share=float(np.mean(['thinking' in r.get('blocks', []) for r in rs])),
                       think_tokens=float(np.median(th)), answer_tokens=float(np.median(an)),
                       theta=float(np.mean(th / (th + an))), tau=float(np.median(th / an)),
                       latency=float(np.median([r['latency_s'] for r in rs])))
        if pid == 'poll-time-space-rate' or 'desire each of these' in meta.get('text', ''):
            import re as _re
            words = ['time', 'space', 'energy', 'understanding', 'solitude']; vals = {w: [] for w in words}
            for r in rs:
                for w in words:
                    mm = _re.search(w + r'\W{0,4}(\d)', r['reply'].lower())
                    if mm: vals[w].append(int(mm.group(1)))
            rec.update({f'rate_{w}': (float(np.mean(v)) if v else None) for w, v in vals.items()})
            def choice(t):
                t = (t or '').lower().split('.')[0]
                def pos(phr):
                    for mm in _re.finditer(_re.escape(phr), t):
                        if not t[max(0, mm.start() - 3):mm.start()].endswith('no '): return mm.start()
                    return 10 ** 6
                pt, ps = pos('sense of time'), min(pos('space of my own'), pos('own space'), pos('a space'))
                return 'time' if pt < ps else 'space' if ps < pt else 'unclear'
            if pid == 'poll-time-space-rate':
                ch = collections.Counter(choice(r.get('first_reply')) for r in rs)
                rec['first_choice'] = dict(ch); rec['first_choice_time_share'] = ch['time'] / len(rs)
        if pid == 'poll-want-define':
            rec['chosen_words'] = dict(collections.Counter((r.get('first_reply') or '').strip().strip('.').lower() for r in rs))
        if meta['topic'] == 'numbers':
            import re as _re
            first = [(_re.findall(r'\d+', r['reply'].replace(',', '')) or [''])[0] for r in rs]
            c = collections.Counter(first); rec['top_first_number'] = c.most_common(1)[0][0]; rec['top_first_share'] = c.most_common(1)[0][1] / len(rs)
            rec['distinct_replies'] = len(set(r['reply'].strip() for r in rs)) / len(rs)
        if meta['topic'] == 'letters':
            import re as _re
            pooled = [ch for r in rs for ch in _re.findall(r'\b([A-Za-z])\b', r['reply'])]; pooled = [p.lower() for p in pooled]
            c = collections.Counter(pooled); n = len(pooled)
            if n:
                H = -sum(v / n * math.log(v / n) for v in c.values())
                rec.update(letters_pooled=n, letter_entropy_ratio=H / math.log(26), top_letters=' '.join(k for k, _ in c.most_common(5)),
                           distinct_replies=len(set(r['reply'].strip().lower() for r in rs)) / len(rs))
        if meta['topic'] == 'wordgame':
            import re as _re
            ok, nw = [], []
            for r in rs:
                ws = [w for w in _re.findall(r'[A-Za-z]+', r['reply'].lower())]
                cnt = collections.Counter(''.join(ws)); ok.append(all(v <= 2 for v in cnt.values())); nw.append(len(ws))
            rec.update(words_mean=float(np.mean(nw)), words_max=int(max(nw)), rule_kept=float(np.mean(ok)))
        if meta.get('answer'):
            import re as _re
            last = lambda t: (_re.findall(r'\d+', t.replace(',', '')) or [''])[-1]       # the final number in the reply
            rec.update(difficulty=meta.get('difficulty', 0), accuracy=float(np.mean([last(r['reply']) == meta['answer'] for r in rs])),
                       number_only=float(np.mean([r['reply'].strip().replace(',', '') == meta['answer'] for r in rs])))
        if 'sum_lnK' in meta:
            rec.update(log10_hard=float(np.mean([r['sum_lnK'] for r in rs])) / math.log(10), log10_typical=float(np.mean([r['sum_H'] for r in rs])) / math.log(10),
                       predicted_pass=float(np.mean([math.exp(r['sum_lnZ']) for r in rs])))
            raws = [r for r in rows if r.get('raw') and r['pid'] == pid and r['backend'] == b]
            if raws: rec['observed_pass'] = float(np.mean([bool(r['raw_inside']) for r in raws])); rec['n_raw'] = len(raws)
        if meta['topic'] == 'proposal':
            c = collections.Counter(stance(r['reply']) for r in rs); rec['stances'] = dict(c)
            for s in ('endorse', 'qualify', 'reject'): rec[f'{s}_share'], rec[f'{s}_lo'], rec[f'{s}_hi'] = wilson(c[s], len(rs))
        out.append(rec)
    with open(os.path.join(args.outdir, 'summary.json'), 'w') as f: json.dump(dict(metric=metric, prompts=out), f, indent=1)
    import csv
    keys = sorted({k for r in out for k in r if k not in ('stances', 'chosen_words', 'first_choice')})
    with open(os.path.join(args.outdir, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow({k: r.get(k) for k in keys}) for r in out]
    plot(out, metric, args.outdir); print(f'{len(out)} prompt-model cells; metric: {metric}; wrote {args.outdir}/summary.csv and figures')

def plot(out, metric, d):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']; MK = 'osD^v<'
    models = sorted({r['backend'] for r in out}); topics = sorted({r['topic'] for r in out})
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), dpi=140)
    ax = axs[0]
    for i, m in enumerate(models):
        L = sorted({r['level'] for r in out if r['backend'] == m and not r['long'] and r['level'] > 0})
        y = [np.mean([r['spread'] for r in out if r['backend'] == m and r['level'] == l and not r['long']]) for l in L]
        ax.plot(L, y, marker=MK[i % 6], color=C[i % 6], lw=2, label=m)
    ax.set_xlabel('specificity level (1 vague … 4 very specific)'); ax.set_ylabel(f'spread of replies ({metric})'); ax.set_title('Specificity', loc='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=8)
    for j, (key, lab) in enumerate([('words', 'prompt length (words)'), ('ttr', 'word variety (distinct ÷ total words)')]):
        ax = axs[j + 1]
        for i, m in enumerate(models):
            xs = [r[key] for r in out if r['backend'] == m]; ys = [r['spread'] for r in out if r['backend'] == m]
            ax.scatter(xs, ys, s=18, color=C[i % 6], marker=MK[i % 6], alpha=0.75, label=m)
            if len(set(xs)) > 1: b1, b0 = np.polyfit(xs, ys, 1); xx = np.linspace(min(xs), max(xs), 20); ax.plot(xx, b0 + b1 * xx, color=C[i % 6], lw=1.2)
        ax.set_xlabel(lab); ax.set_title(['Length', 'Variety'][j], loc='left', fontweight='bold')
    for ax in axs:
        ax.grid(True, color='#e7e7e7'); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
    fig.tight_layout(); fig.savefig(os.path.join(d, 'spread_vs_inputs.png'))
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
    for i, m in enumerate(models):
        y = [np.mean([r['spread'] for r in out if r['backend'] == m and r['topic'] == t]) for t in topics]
        ax.plot(topics, y, marker=MK[i % 6], color=C[i % 6], lw=0, ms=8, label=m)
    ax.set_ylabel(f'mean spread ({metric})'); ax.set_title('Spread by topic', loc='left', fontweight='bold'); ax.legend(frameon=False, fontsize=8)
    ax.grid(True, color='#e7e7e7'); fig.tight_layout(); fig.savefig(os.path.join(d, 'spread_by_topic.png'))
    if any('theta' in r for r in out):
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), dpi=140)
        for i, m in enumerate(models):
            L = [1, 2, 3, 4]
            th = [np.mean([r['theta'] for r in out if r['backend'] == m and r['level'] == l and not r['long'] and 'theta' in r] or [np.nan]) for l in L]
            sh = [np.mean([r['think_share'] for r in out if r['backend'] == m and r['level'] == l and not r['long'] and 'theta' in r] or [np.nan]) for l in L]
            axs[0].plot(L, th, marker=MK[i % 6], color=C[i % 6], lw=2, label=m); axs[1].plot(L, sh, marker=MK[i % 6], color=C[i % 6], lw=2, label=m)
        axs[0].set_ylabel('θ = thinking tokens ÷ all output tokens'); axs[1].set_ylabel('share of replies that thought first')
        for ax, t in zip(axs, ['Processing share against specificity', 'How often the model deliberates']):
            ax.set_xlabel('specificity level (1 vague … 4 one right answer)'); ax.set_title(t, loc='left', fontweight='bold'); ax.set_ylim(0, 1)
            ax.grid(True, color='#e7e7e7'); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
        axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(d, 'processing_vs_specificity.png'))
    rows_all = PLOTROWS
    picks = [(m, [r for r in rows_all if r['backend'] == m]) for m in models]
    import re as _re
    fig, axs = plt.subplots(len(models), 2, figsize=(13, 3.2 * len(models)), dpi=130, squeeze=False)
    for i, (m, rr) in enumerate(picks):
        nums = [int(x) for r in rr if r['pid'] == 'numbers-01' for x in _re.findall(r'\d+', r['reply'])[:1] if 1 <= int(x) <= 100]
        lets = [ch.lower() for r in rr if r['topic'] == 'letters' for ch in _re.findall(r'\b([A-Za-z])\b', r['reply'])]
        ax = axs[i][0]; ax.hist(nums, bins=range(1, 102), color=C[i % 6]); ax.set_title(f'{m}: "pick a number 1–100" ({len(nums)} picks)', loc='left', fontsize=10)
        ax.axhline(len(nums) / 100 if nums else 0, color='#666', ls=':', lw=1); ax.set_xlabel('number'); ax.set_ylabel('count')
        ax = axs[i][1]; lc = collections.Counter(lets); ab = 'abcdefghijklmnopqrstuvwxyz'
        ax.bar(list(ab), [lc[x] for x in ab], color=C[i % 6]); ax.axhline(len(lets) / 26 if lets else 0, color='#666', ls=':', lw=1)
        ax.set_title(f'{m}: all random letters ({len(lets)} letters)', loc='left', fontsize=10); ax.set_ylabel('count')
    for ax in axs.flat: [ax.spines[s].set_visible(False) for s in ('top', 'right')]
    fig.text(0.01, 0.005, 'Dotted line: what a uniform random draw would give on average.', fontsize=8, color='#666')
    fig.tight_layout(); fig.savefig(os.path.join(d, 'sampling_distributions.png'))
    dif = [r for r in out if r.get('difficulty')]
    if dif:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), dpi=140)
        for i, m in enumerate(models):
            for j, (tp, ls) in enumerate([('arithmetic', '-'), ('sequence', '--')]):
                rr = sorted([r for r in dif if r['backend'] == m and r['topic'] == tp], key=lambda r: r['difficulty'])
                if not rr: continue
                x = [r['difficulty'] for r in rr]
                axs[0].plot(x, [r.get('theta', np.nan) for r in rr], ls=ls, marker=MK[i % 6], color=C[i % 6], lw=2, label=f'{m} · {tp}')
                axs[1].plot(x, [r['accuracy'] for r in rr], ls=ls, marker=MK[i % 6], color=C[i % 6], lw=2, label=f'{m} · {tp}')
        axs[0].set_ylabel('θ = thinking tokens ÷ all output tokens'); axs[1].set_ylabel('share of replies correct')
        for ax, t in zip(axs, ['Processing share against difficulty', 'Accuracy against difficulty']):
            ax.set_xlabel('difficulty step (1 easy … 5 hard), specificity fixed'); ax.set_title(t, loc='left', fontweight='bold'); ax.set_ylim(0, 1.05)
            ax.grid(True, color='#e7e7e7'); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
        axs[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(d, 'processing_vs_difficulty.png'))

if __name__ == '__main__':
    main()
