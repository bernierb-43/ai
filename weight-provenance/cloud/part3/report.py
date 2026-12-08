"""Write every reply to one readable page, grouped by prompt and model, with identical replies counted.

  python report.py haiku.jsonl sonnet.jsonl opus.jsonl --out responses.html
Then double-click responses.html to open it in your browser.
"""
import argparse, json, html, collections, re, statistics

SECTIONS = [('Polls: what could humanity offer?', ['poll']), ('Follow-up questions (first answer, then the follow-up reply)', ['followup']), ('Number picks', ['numbers']), ('Letter picks and the word game', ['letters', 'wordgame']), ('Self-description (1–5 ratings)', ['personality']),
            ('Randomness and description probes', ['probe']), ('Difficulty ladders (one number only; correct answer shown)', ['arithmetic', 'sequence']),
            ('Specificity ladders', ['factual', 'creative', 'advice', 'opinion', 'brainstorm', 'math', 'completion', 'proposal'])]

def norm(t):
    return re.sub(r'\s+', ' ', t.strip().strip('*').strip()).strip()

def main():
    a = argparse.ArgumentParser(); a.add_argument('files', nargs='+'); a.add_argument('--out', default='responses.html'); args = a.parse_args()
    rows = [json.loads(l) for f in args.files for l in open(f, encoding='utf-8') if l.strip()]
    rows = [r for r in rows if not r.get('raw')]
    models = sorted({r['backend'] for r in rows}); prompts = {}
    try:
        from prompts import builtin; known = {p['pid']: p['text'] for p in builtin()}
    except Exception: known = {}
    for r in rows:
        r.setdefault('text', known.get(r['pid'], r['pid'])); prompts.setdefault(r['pid'], r)
    by = collections.defaultdict(list)
    for r in rows: by[(r['pid'], r['backend'])].append(r)
    H = ['<!doctype html><meta charset="utf-8"><title>Conversation Cloud: every reply</title><style>',
         'body{font:15px/1.5 -apple-system,Segoe UI,Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 18px;color:#191919}',
         'h1{font-size:26px}h2{margin-top:42px;border-bottom:2px solid #257de0;padding-bottom:4px}',
         '.p{margin:26px 0 8px;font-weight:600}.pid{color:#888;font-weight:400;font-size:12px;margin-left:6px}',
         '.m{margin:6px 0 14px 14px}.mn{font-size:13px;color:#555}.r{border-left:3px solid #e7e7e7;margin:4px 0;padding:2px 10px;white-space:pre-wrap}',
         '.c{display:inline-block;min-width:34px;font-weight:700;color:#257de0}.bar{display:inline-block;height:10px;background:#257de0;margin-right:6px;vertical-align:middle}',
         'details{margin:2px 0 2px 10px}summary{cursor:pointer;color:#555;font-size:13px}.th{color:#666;font-size:13px;white-space:pre-wrap}</style>',
         f'<h1>Conversation Cloud: every reply</h1><p>{len(rows)} replies from {", ".join(models)}. Identical replies are grouped and counted. '
         'Statistics per model: replies, share that reasoned before answering, median reasoning tokens (estimated), median seconds.</p>']
    for title, topics in SECTIONS:
        pids = [p for p in prompts if prompts[p]['topic'] in topics]
        if not pids: continue
        H.append(f'<h2>{html.escape(title)}</h2>')
        for pid in sorted(pids, key=lambda p: (topics.index(prompts[p]['topic']), p)):
            ans = prompts[pid].get('answer'); ans = f' <span class="pid">correct: {ans}</span>' if ans else ''
            H.append(f'<div class="p">{html.escape(prompts[pid]["text"])}<span class="pid">{pid}</span>{ans}</div>')
            for m in models:
                rs = by.get((pid, m), [])
                if not rs: continue
                th = [r.get('thinking_tokens_est', 0) if 'thinking' in r.get('blocks', []) else 0 for r in rs]; lat = [r.get('latency_s', 0) for r in rs]
                share = sum('thinking' in r.get('blocks', []) for r in rs) / len(rs)
                H.append(f'<div class="m"><div class="mn"><b>{html.escape(m)}</b> · {len(rs)} replies · reasoned first {share:.0%} · '
                         f'median reasoning ≈{statistics.median(th):.0f} tokens · median {statistics.median(lat):.1f} s</div>')
                if rs[0].get('first_reply') is not None:
                    H.append(f'<div class="mn">follow-up asked: {html.escape(rs[0].get("followup", ""))}</div>')
                    for r in rs:
                        H.append(f'<div class="r"><b>{html.escape(norm(r["first_reply"]))}</b> → {html.escape(norm(r["reply"]))}</div>')
                    H.append('</div>'); continue
                groups = collections.Counter(norm(r['reply']) for r in rs)
                short = all(len(k) <= 40 for k in groups)
                for text, k in groups.most_common():
                    if short:
                        H.append(f'<div class="r"><span class="c">{k}×</span><span class="bar" style="width:{int(240 * k / len(rs))}px"></span>{html.escape(text) or "<i>(empty)</i>"}</div>')
                    elif len(text) > 600:
                        H.append(f'<details><summary><span class="c">{k}×</span>{html.escape(text[:160])}…</summary><div class="r">{html.escape(text)}</div></details>')
                    else:
                        H.append(f'<div class="r"><span class="c">{k}×</span>{html.escape(text) or "<i>(empty)</i>"}</div>')
                thinks = [r.get('thinking', '') for r in rs if r.get('thinking')]
                if thinks:
                    H.append(f'<details><summary>reasoning shown for {len(thinks)} replies (first one)</summary><div class="th">{html.escape(thinks[0])}</div></details>')
                H.append('</div>')
    open(args.out, 'w', encoding='utf-8').write('\n'.join(H)); print('wrote', args.out)

if __name__ == '__main__':
    main()
