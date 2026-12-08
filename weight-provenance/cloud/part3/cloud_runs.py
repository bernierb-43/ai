"""Sample many replies per prompt and save them, for the Conversation Cloud validation runs.

Backends
  claude:<model-id>   Anthropic API (needs ANTHROPIC_API_KEY). Behaviour only: the API does not return token probabilities.
  hf:<hf-model-name>  An open-weight model run locally with its own sampler. Records the exact per-token quantities the
                      paper's claims are about: |K| (tokens in the top-p set), H (entropy inside the set), Z (mass kept),
                      and, for an unfiltered 'raw' draw, whether every token stayed inside the set.
  toy                 The 41-token toy, for a free dry run of the whole pipeline.

Examples
  python cloud_runs.py --backend toy --n 20 --out toy.jsonl
  python cloud_runs.py --backend claude:claude-haiku-5-5 --n 5 --out pilot.jsonl          # pilot, about 180 calls
  python cloud_runs.py --backend claude:claude-sonnet-5-5 --n 50 --out sonnet.jsonl
  python cloud_runs.py --backend hf:Qwen/Qwen2.5-1.5B-Instruct --n 200 --temperature 1.0 --top-p 0.9 --out qwen.jsonl
Re-running with the same --out skips work already saved, so an interrupted run can simply be restarted.
"""
import argparse, json, os, sys, time, random, threading, csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from prompts import builtin, word_stats

def load_prompts(path):
    if not path: return builtin()
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for i, r in enumerate(csv.DictReader(f)):
            t = r.get('text') or r.get('prompt'); r = dict(pid=r.get('pid') or f'ext-{i}', topic=r.get('topic', 'external'),
                                                       level=int(r.get('level') or 0), long=0, text=t)
            r.update(word_stats(t)); rows.append(r)
    return rows

# ---------- Anthropic ----------
def claude_sampler(model, args):
    import anthropic
    client = anthropic.Anthropic()
    def one(text, messages=None):
        kw = dict(model=model, max_tokens=args.max_tokens, messages=messages or [{'role': 'user', 'content': text}])
        if args.temperature is not None: kw['temperature'] = args.temperature      # some models ignore or reject sampling settings
        elif args.top_p is not None: kw['top_p'] = args.top_p                      # never send both: newer models refuse that
        for attempt in range(6):
            try:
                t0 = time.perf_counter(); m = client.messages.create(**kw); lat = time.perf_counter() - t0
                types = [getattr(b, 'type', '') for b in m.content]
                think = ''.join(getattr(b, 'thinking', '') or '' for b in m.content if getattr(b, 'type', '') == 'thinking')
                reply = ''.join(b.text for b in m.content if getattr(b, 'type', '') == 'text')
                ans_est = max(1, round(len(reply) / 4))                     # about 4 characters per token
                return dict(reply=reply, out_tokens=m.usage.output_tokens, stop=m.stop_reason, blocks=types,
                            thinking_chars=len(think), thinking=think[:6000], empty=not reply.strip(), latency_s=round(lat, 3),
                            answer_tokens_est=ans_est, thinking_tokens_est=max(0, m.usage.output_tokens - ans_est) if 'thinking' in types else 0,
                            in_tokens=m.usage.input_tokens)
            except anthropic.BadRequestError as e:
                if 'temperature' in kw or 'top_p' in kw:
                    kw.pop('temperature', None); kw.pop('top_p', None); continue   # model does not accept them: fall back to defaults
                raise
            except Exception as e:
                time.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError('API failed repeatedly')
    return one

# ---------- open-weight model with exact token statistics ----------
def hf_sampler(name, args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, torch_dtype='auto').to(dev).eval()
    T = args.temperature or 1.0; P = args.top_p or 1.0; lock = threading.Lock()
    def one(text, raw=False):
        ids = tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True, return_tensors='pt').to(dev)
        lnK = H = lnZ = 0.0; inside = True; out = []; past = None; x = ids
        with lock, torch.no_grad():
            for _ in range(args.max_tokens):
                o = model(input_ids=x, past_key_values=past, use_cache=True); past = o.past_key_values
                p = torch.softmax(o.logits[0, -1].float() / T, -1)
                ps, idx = torch.sort(p, descending=True); cum = ps.cumsum(0)
                k = int((cum < P).sum().item()) + 1                     # smallest set reaching top-p
                kept = ps[:k]; Z = float(kept.sum()); q = kept / Z
                lnK += float(torch.log(torch.tensor(float(k)))); H += float(-(q * torch.log(q + 1e-30)).sum()); lnZ += float(torch.log(torch.tensor(Z)))
                if raw:
                    t = int(torch.multinomial(p, 1)); inside &= t in set(idx[:k].tolist())
                else:
                    t = int(idx[torch.multinomial(q, 1)])
                out.append(t); x = torch.tensor([[t]], device=dev)
                if t == tok.eos_token_id: break
        return dict(reply=tok.decode(out, skip_special_tokens=True), out_tokens=len(out), sum_lnK=lnK, sum_H=H, sum_lnZ=lnZ,
                    raw=raw, raw_inside=inside if raw else None)
    return one

# ---------- toy ----------
def toy_sampler(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from toy import run
    def one(text):
        st = word_stats(text); kappa = 5 + 55 * min(1, st['words'] / 60)       # longer, more constrained prompts pin harder (toy assumption)
        r = run(kappa=kappa, M=1, seed=random.randrange(10 ** 9), T=args.temperature or 1.0, topP=args.top_p or 0.9)
        return dict(reply=f"toy endpoint {r['mean']:.4f}", out_tokens=24, toy_end=r['mean'])
    return one

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--backend', required=True); a.add_argument('--n', type=int, default=30)
    a.add_argument('--temperature', type=float); a.add_argument('--top-p', type=float, dest='top_p')
    a.add_argument('--max-tokens', type=int, default=16000); a.add_argument('--prompts'); a.add_argument('--out', required=True)
    a.add_argument('--workers', type=int, default=6); a.add_argument('--raw-share', type=float, default=0.0,
                   help='hf only: share of extra unfiltered draws used to test the Z^n pass-share claim (e.g. 0.5)')
    args = a.parse_args()
    b = args.backend
    if b.startswith('claude:'):                     # this copy lives in the open-weight repository: no API sampling here
        sys.exit('The claude backend is switched off in this copy (bernierb-43/ai, open-weight models only). Use hf: or toy.')
    one = claude_sampler(b.split(':', 1)[1], args) if b.startswith('claude:') else hf_sampler(b.split(':', 1)[1], args) if b.startswith('hf:') else toy_sampler(args)
    prompts = load_prompts(args.prompts)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding='utf-8'):
            try: r = json.loads(line); done.add((r['pid'], r['rep'], r.get('raw', False)))
            except Exception: pass
    jobs = [(p, i, False) for p in prompts for i in range(args.n)]
    if b.startswith('hf:') and args.raw_share > 0: jobs += [(p, i, True) for p in prompts for i in range(int(args.n * args.raw_share))]
    jobs = [j for j in jobs if (j[0]['pid'], j[1], j[2]) not in done]
    print(f'{len(prompts)} prompts, {len(jobs)} samples to draw ({len(done)} already saved)', flush=True)
    lock = threading.Lock(); f = open(args.out, 'a', encoding='utf-8'); t0 = time.time()
    def work(job):
        p, i, raw = job
        if p.get('followup') and b.startswith('claude:'):
            r1 = one(p['text'])
            r2 = one(None, messages=[{'role': 'user', 'content': p['text']}, {'role': 'assistant', 'content': r1['reply'] or '(no reply)'},
                                     {'role': 'user', 'content': p['followup']}])
            res = dict(r2, first_reply=r1['reply'], first_out_tokens=r1['out_tokens'], first_thinking_tokens_est=r1['thinking_tokens_est'],
                       followup=p['followup'])
        else:
            res = one(p['text'], raw=True) if raw else one(p['text'])
        rec = dict(backend=b, temperature=args.temperature, top_p=args.top_p, rep=i, **{k: p[k] for k in ('pid', 'topic', 'level', 'long', 'chars', 'words', 'ttr', 'text')}, difficulty=p.get('difficulty', 0), answer=p.get('answer'), **res)
        with lock: f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
    workers = 1 if b.startswith('hf:') else args.workers
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(as_completed([ex.submit(work, j) for j in jobs]), 1):
            if k % 50 == 0 or k == len(jobs): print(f'  {k}/{len(jobs)}  {time.time() - t0:.0f}s', flush=True)
    print('saved to', args.out)

if __name__ == '__main__':
    main()
