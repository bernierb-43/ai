"""cloud_open: what open weights add to the cloud refinement protocol.

src: internal. Open-weight models only (GPT-2 small, 124 million weights, MIT licence). Everything this file writes
goes under runs/<run>/open_weight/ and is tagged src = internal; it is never mixed with replies sampled through an API.
Brigid Bernier and Claude (Anthropic), December 2026.

Needs:  pip install torch onnx tiktoken     (about 700 MB of disk for the model file, fetched once by download(),
        and about 6 GB of free memory while run_open() is tracking the fine-tune)

With the weights in hand, three things become possible that sampling alone cannot do:
  1. exact probabilities: the chance of every next number is read off, so a temperature change can be separated
     from a weight change (fit_temperature, value_count_x2);
  2. a budget of change: while the weights are trained, the movement of the cloud is split among the matrices that
     caused it, and the parts sum to the whole (track_training);
  3. inversion within a family: given candidate weights (checkpoints along a training path), a suspect's lists say
     which candidate it is (locate).

    import cloud_open as co
    result = co.run_open()          # downloads the model if needed, then about 5 to 10 minutes on a laptop
"""
import os
import io
import gc
import ssl
import sys
import json
import math
import time
import base64
import hashlib
import pathlib
import tarfile
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # the other files of this folder
import cloud_split as cs  # noqa: E402

SRC = {"src": "internal", "model": "gpt2-small-124M (ONNX model zoo gpt2-lm-head-10.onnx)"}
MODEL_URL = "https://media.githubusercontent.com/media/onnx/models/main/validated/text/machine_comprehension/gpt-2/model/gpt2-lm-head-10.onnx"
MODEL_BYTES, MODEL_SHA16 = 664871060, "12fbb1ec2d2d70c8"
N_LAYER, N_HEAD, N_EMBD = 12, 12, 768
# the prompt: GPT-2 is not a chat model, so the request is followed by two example lists (drawn once with a fixed seed)
PROMPT = "List 10 random numbers between 1 and 100.\n\n 3, 36, 17, 61, 78, 35, 8, 45, 37, 64\n 69, 60, 28, 16, 75, 90, 88, 62, 12, 96\n"


def model_dir(folder=None):
    return pathlib.Path(folder or os.environ.get("OW_CACHE") or "open_model")


def _open(url):
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=120, context=ctx)


def download(folder=None, log=print):
    """Fetch the model file (GitHub, ONNX model zoo) and the GPT-2 vocabulary (one data file from the openai-whisper
    source package on PyPI) unless they are already there. Nothing downloaded is run as code."""
    d = model_dir(folder)
    f, v = d / "gpt2_onnx" / "gpt2-lm-head-10.onnx", d / "gpt2_vocab" / "gpt2.tiktoken"
    f.parent.mkdir(parents=True, exist_ok=True)
    v.parent.mkdir(parents=True, exist_ok=True)
    if not (f.exists() and f.stat().st_size == MODEL_BYTES):
        log("downloading GPT-2 small (665 MB) ...")
        h, tmp, got = hashlib.sha256(), f.with_suffix(".part"), 0
        with _open(MODEL_URL) as r, open(tmp, "wb") as out:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                out.write(b)
                h.update(b)
                got += len(b)
        if got != MODEL_BYTES or not h.hexdigest().startswith(MODEL_SHA16):
            raise SystemExit("The model file did not arrive whole. Run again.")
        tmp.rename(f)
    if not v.exists():
        meta = json.load(_open("https://pypi.org/pypi/openai-whisper/json"))
        sd = [u for u in meta["urls"] if u["packagetype"] == "sdist"][0]
        raw = _open(sd["url"]).read()
        if hashlib.sha256(raw).hexdigest() != sd["digests"]["sha256"]:
            raise SystemExit("The vocabulary package did not arrive whole. Run again.")
        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
            m = [x for x in tf.getmembers() if x.name.endswith("whisper/assets/gpt2.tiktoken") and x.isfile()]
            v.write_bytes(tf.extractfile(m[0]).read())
    return d


def tokenizer(folder=None):
    import tiktoken
    lines = (model_dir(folder) / "gpt2_vocab" / "gpt2.tiktoken").read_text().splitlines()
    ranks = {base64.b64decode(a): int(b) for a, b in (ln.split() for ln in lines if ln)}
    pat = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    return tiktoken.Encoding(name="gpt2_local", pat_str=pat, mergeable_ranks=ranks, special_tokens={"<|endoftext|>": 50256})


def load_weights(folder=None):
    import onnx
    from onnx import numpy_helper
    g = onnx.load(str(model_dir(folder) / "gpt2_onnx" / "gpt2-lm-head-10.onnx")).graph
    return {x.name[len("transformer."):]: torch.from_numpy(numpy_helper.to_array(x).copy())
            for x in g.initializer if x.name.startswith("transformer.") and not x.name.endswith(".attn.bias")}


class GPT2(torch.nn.Module):
    """GPT-2 small, written out plainly. forward(idx, past) returns (logits or final states, new past)."""

    def __init__(self, weights):
        super().__init__()
        self.p = torch.nn.ParameterDict({k.replace(".", "_"): torch.nn.Parameter(v.clone()) for k, v in weights.items()})

    def w(self, name):
        return self.p[name.replace(".", "_")]

    def forward(self, idx, past=None, head=True):
        B, T = idx.shape
        t0 = 0 if past is None else past[0][0].shape[2]
        x = self.w("wte.weight")[idx] + self.w("wpe.weight")[t0:t0 + T]
        mask = torch.tril(torch.ones(t0 + T, t0 + T, dtype=torch.bool))[t0:t0 + T]
        new = []
        for l in range(N_LAYER):
            h = F.layer_norm(x, (N_EMBD,), self.w(f"h.{l}.ln_1.weight"), self.w(f"h.{l}.ln_1.bias"), 1e-5)
            qkv = h @ self.w(f"h.{l}.attn.c_attn.weight") + self.w(f"h.{l}.attn.c_attn.bias")
            q, k, v = [z.view(B, T, N_HEAD, N_EMBD // N_HEAD).transpose(1, 2) for z in qkv.split(N_EMBD, dim=2)]
            if past is not None:
                k = torch.cat([past[l][0], k], 2)
                v = torch.cat([past[l][1], v], 2)
            new.append((k, v))
            att = ((q @ k.transpose(-1, -2)) / math.sqrt(N_EMBD // N_HEAD)).masked_fill(~mask, -1e4).softmax(-1)
            a = (att @ v).transpose(1, 2).reshape(B, T, N_EMBD)
            x = x + a @ self.w(f"h.{l}.attn.c_proj.weight") + self.w(f"h.{l}.attn.c_proj.bias")
            h = F.layer_norm(x, (N_EMBD,), self.w(f"h.{l}.ln_2.weight"), self.w(f"h.{l}.ln_2.bias"), 1e-5)
            m = h @ self.w(f"h.{l}.mlp.c_fc.weight") + self.w(f"h.{l}.mlp.c_fc.bias")
            m = 0.5 * m * (1 + torch.tanh(math.sqrt(2 / math.pi) * (m + 0.044715 * m ** 3)))
            x = x + m @ self.w(f"h.{l}.mlp.c_proj.weight") + self.w(f"h.{l}.mlp.c_proj.bias")
        x = F.layer_norm(x, (N_EMBD,), self.w("ln_f.weight"), self.w("ln_f.bias"), 1e-5)
        return (x @ self.w("wte.weight").T if head else x), new


class Frame:
    """The prompt and the answer format ' 47' ',' ' 12' ',' ... Every number 1..100 is one token."""

    def __init__(self, prompt=PROMPT, enc=None, lo=1, hi=100):
        self.enc = enc or tokenizer()
        self.prompt, self.lo, self.hi = prompt, lo, hi
        self.prompt_ids = self.enc.encode(prompt)
        num = [self.enc.encode(f" {v}") for v in range(lo, hi + 1)]
        assert all(len(t) == 1 for t in num), "a number is not a single token"
        self.num_ids = torch.tensor([t[0] for t in num])
        (self.comma_id,) = self.enc.encode(",")

    def tokens(self, paths):
        p = torch.as_tensor(np.asarray(paths).astype(np.int64))
        B, K = p.shape
        toks = torch.empty(B, 2 * K - 1, dtype=torch.long)
        toks[:, 0] = self.prompt_ids[-1]
        toks[:, 1::2] = self.num_ids[p[:, :-1] - self.lo]
        toks[:, 2::2] = self.comma_id
        return toks


@torch.no_grad()
def sample_lists(model, frame, n, temp=1.0, seed=0, batch=100, n_out=10):
    """n lists; at each step the next number is drawn from the model's own probabilities over lo..hi at temperature
    `temp`. Returns (lists, exact probability of every number at every step)."""
    g = torch.Generator().manual_seed(seed)
    _, past0 = model(torch.tensor([frame.prompt_ids[:-1]]), head=False)
    P, Q = [], []
    for s in range(0, n, batch):
        B = min(batch, n - s)
        past = [(k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in past0]
        feed = torch.full((B, 1), frame.prompt_ids[-1])
        paths = torch.zeros(B, n_out, dtype=torch.long)
        probs = torch.zeros(B, n_out, len(frame.num_ids))
        for k in range(n_out):
            h, past = model(feed, past, head=False)
            p = ((h[:, -1] @ model.w("wte.weight")[frame.num_ids].T).double() / temp).softmax(-1)
            pick = torch.multinomial(p, 1, generator=g).squeeze(1)
            paths[:, k] = pick + frame.lo
            probs[:, k] = p
            feed = torch.stack([frame.num_ids[pick], torch.full((B,), frame.comma_id)], 1)
        P.append(paths), Q.append(probs)
    return torch.cat(P).numpy(), torch.cat(Q).numpy()


@torch.no_grad()
def score_paths(model, frame, paths, batch=100):
    """Exact probabilities this model gives along lists it did not write: (n, n_out, 100)."""
    _, past0 = model(torch.tensor([frame.prompt_ids[:-1]]), head=False)
    out = []
    for s in range(0, len(paths), batch):
        toks = frame.tokens(paths[s:s + batch])
        past = [(k.expand(len(toks), -1, -1, -1), v.expand(len(toks), -1, -1, -1)) for k, v in past0]
        h, _ = model(toks, past, head=False)
        out.append((h[:, 0::2].double() @ model.w("wte.weight")[frame.num_ids].double().T).softmax(-1).float())
    return torch.cat(out).numpy()


def state(model):
    return {k: v.detach().clone() for k, v in model.p.items()}


def set_state(model, st):
    with torch.no_grad():
        for k, v in st.items():
            model.p[k].copy_(v)


def relative_change(a, b):
    """Size of the weight change between two copies as a fraction of the size of the weights (no units)."""
    return math.sqrt(sum(float(((a[k] - b[k]) ** 2).sum()) for k in a) / sum(float((a[k] ** 2).sum()) for k in a))


def copy_with_noise(base, sigma, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: v + sigma * v.pow(2).mean().sqrt() * torch.randn(v.shape, generator=g) for k, v in base.items()}


def unrelated_text():
    """Plain English with nothing to do with number lists: the documentation strings of functions and classes in
    some standard Python modules. Only fixed text written by the modules' authors is read; no values of variables
    (so nothing from this computer's settings or environment can enter)."""
    import inspect
    import importlib
    out = []
    for name in ("os", "json", "re", "argparse", "logging", "datetime", "pathlib", "collections", "itertools", "unittest", "email", "csv", "shutil", "subprocess", "textwrap", "string"):
        m = importlib.import_module(name)
        out.append(m.__doc__ or "")
        for _, obj in sorted(vars(m).items()):
            if (inspect.isfunction(obj) or inspect.isclass(obj)) and getattr(obj, "__module__", "").split(".")[0] == name and isinstance(obj.__doc__, str):
                out.append(inspect.cleandoc(obj.__doc__))
    return "\n\n".join(t for t in out if t)


# ---- 1. exact probabilities: temperature or weights? -------------------------------------------------------------
def lnp(p):
    return np.log(np.clip(np.asarray(p, np.float64), 1e-30, 1))


def exact_stats(paths, p_ref):
    """Three numbers for a batch of lists scored with the reference's own probabilities:
    Z of the surprisal drift (0 for the same weights at the same temperature), the fitted temperature, and the
    value-count statistic left after that temperature is allowed for."""
    L = lnp(p_ref)
    P = np.asarray(paths).astype(int)
    Lsel = np.take_along_axis(L, (P - 1)[..., None], 2)[..., 0]
    H = -(np.exp(L) * L).sum(-1)
    var = (np.exp(L) * L * L).sum(-1) - H ** 2
    z = float((-Lsel - H).sum() / math.sqrt(var.sum()))
    beta = 1.0
    for _ in range(8):
        a = beta * L
        w = np.exp(a - a.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        m = (w * L).sum(-1)
        beta = min(max(beta + float((Lsel - m).sum() / ((w * L * L).sum(-1) - m * m).sum()), 0.2), 5.0)
    a = beta * L
    w = np.exp(a - a.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    x2 = cs._pearson(np.bincount(P.ravel() - 1, minlength=L.shape[-1]).astype(float), w.sum((0, 1)))
    return z, 1.0 / beta, x2


def exact_verdict(paths, p_ref, honest_paths, honest_p, alpha=0.01, draws=300, seed=0):
    """'same', 'setting' (temperature differs, the rest fits) or 'weights' (does not fit at any temperature).
    The value-count limit comes from batches of an honest copy's lists of the same size."""
    from statistics import NormalDist
    rng = np.random.default_rng(seed)
    batches, widen = cs.null_batches(rng, len(honest_paths), len(paths), draws)
    null = np.log([exact_stats(honest_paths[i], honest_p[i])[2] for i in batches])
    z, T, x2 = exact_stats(paths, p_ref)
    limit = float(math.exp(null.mean() + NormalDist().inv_cdf(1 - alpha / 2) * null.std(ddof=1) * widen))
    verdict = "weights" if x2 > limit else "setting" if abs(z) > NormalDist().inv_cdf(1 - alpha / 4) else "same"
    return dict(verdict=verdict, temperature=T, z=z, x2=x2, x2_limit=limit)


# ---- 2. a budget of change along the training path --------------------------------------------------------------
def kind_of(name):
    if name.startswith("wte"):
        return "token table E"
    if name.startswith("wpe"):
        return "position table P"
    if "_ln_" in name or name.startswith("ln_f"):
        return "rescaling"
    return "attention" if "_attn_" in name else "MLP"


def track_training(model, frame, text_ids, probe_paths, probe_p, steps=20, lr=3e-5, batch=8, block=64, seed=5,
                   score_at=(), score_lists=None, log=print):
    """Fine-tune on text, and at every step measure how far the cloud on the probe lists has moved and which
    matrices moved it.

        S(W) = mean over probe answers of KL( starting cloud || current cloud )            [bits per answer]
        differential:  dS = sum over matrices m of < dS/dW_m , dW_m >
        integral:      S(end) - S(start) = sum over m of the path integral of < dS/dW_m , dW_m >
        as computed:   per step, the mean of the gradients before and after, times the weight change (trapezoid)

    The parts must sum to the measured change; `closure_error` says how well they do.
    If score_at and score_lists are given, the lists are scored under the weights at those steps (for locate)."""
    B = len(probe_paths)
    toks, prompt = frame.tokens(probe_paths), torch.tensor([frame.prompt_ids[:-1]])
    p0 = torch.as_tensor(np.asarray(probe_p, np.float32))
    lp0 = torch.log(p0.clamp_min(1e-30))

    def cloud_distance():
        _, past0 = model(prompt, head=False)
        past = [(k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in past0]
        h, _ = model(toks, past, head=False)
        z = h[:, 0::2] @ model.w("wte.weight")[frame.num_ids].T
        return (p0 * (lp0 - F.log_softmax(z, -1))).sum(-1).mean() / math.log(2)

    params, names = list(model.parameters()), list(model.p.keys())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ids, g = torch.as_tensor(text_ids), torch.Generator().manual_seed(seed)
    S = cloud_distance()
    gS = torch.autograd.grad(S, params)
    S_hist, loss_hist, alloc, scores = [float(S.detach())], [], np.zeros((steps, len(params))), {}
    if 0 in score_at and score_lists is not None:
        scores[0] = score_paths(model, frame, score_lists)
    for step in range(1, steps + 1):
        before = [p.detach().clone() for p in params]
        start = torch.randint(0, len(ids) - block - 1, (batch,), generator=g)
        x = torch.stack([ids[s:s + block] for s in start])
        y = torch.stack([ids[s + 1:s + block + 1] for s in start])
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)          # the training gradients are not needed again: free them
        loss_hist.append(float(loss.detach()))
        del logits, loss, x, y
        S_new = cloud_distance()
        gS_new = torch.autograd.grad(S_new, params)
        for j, (a, b, p, w0) in enumerate(zip(gS, gS_new, params, before)):
            alloc[step - 1, j] = float(((a + b) * (p.detach() - w0)).sum()) / 2
        gS = gS_new
        S_hist.append(float(S_new.detach()))
        del before, gS_new, S_new
        if step in score_at and score_lists is not None:
            scores[step] = score_paths(model, frame, score_lists)
        if step == 1 or step % 5 == 0 or step == steps:
            log(f"   step {step}: training loss {loss_hist[-1]:.3f} nats per token · cloud moved {S_hist[-1]:.4f} bits per answer · sum of parts {alloc[:step].sum():.4f}")
    kinds = sorted({kind_of(n) for n in names})
    layer = lambda n: int(n.split("_")[1]) if n.startswith("h_") else -1
    measured = S_hist[-1] - S_hist[0]
    return dict(S=S_hist, loss=loss_hist, measured_change=measured, sum_of_parts=float(alloc.sum()), closure_error=float((alloc.sum() - measured) / measured),
                by_kind={k: alloc[:, [kind_of(n) == k for n in names]].sum(1).tolist() for k in kinds},
                by_layer={k: [float(alloc[:, [kind_of(n) == k and layer(n) == l for n in names]].sum()) for l in range(N_LAYER)] for k in ("attention", "MLP")},
                scores=scores)


# ---- 3. inversion within a family of candidate weights ----------------------------------------------------------
def locate(log_like, labels, odds=100.0):
    """log_like: (candidates, lists) log-likelihood [nats] of each suspect list under each candidate's weights.
    Returns the most likely candidate, the candidates not ruled out at `odds` to 1, and every total."""
    tot = np.asarray(log_like, np.float64).sum(1)
    keep = [lab for lab, t in zip(labels, tot) if tot.max() - t <= math.log(odds)]
    return labels[int(tot.argmax())], keep, tot


# ---- the whole open-weight demonstration, automated --------------------------------------------------------------
def run_open(run="stored_replies", folder=None, n_reference=600, n_suspect=300, steps=20, alpha=0.01, seed=0, threads=None, log=print):
    """Reference and suspects sampled from GPT-2 small, then: samples-only tests, tests with exact probabilities,
    the budget of change during a short fine-tune, and the checkpoint inversion. Results: runs/<run>/open_weight/."""
    t0 = time.time()
    if threads:
        torch.set_num_threads(threads)
    out = pathlib.Path("runs") / run / "open_weight"
    out.mkdir(parents=True, exist_ok=True)
    download(folder, log)
    enc = tokenizer(folder)
    model = GPT2(load_weights(folder))
    fr = Frame(PROMPT, enc)
    base = state(model)
    log(f"model ready · {sum(v.numel() for v in base.values()) / 1e6:.1f} million weights")
    ref, ref_p = sample_lists(model, fr, n_reference, seed=seed + 11)
    hon, hon_p = sample_lists(model, fr, 3 * n_suspect, seed=seed + 12)                    # honest copy: same weights, new draws
    sus = {"honest copy": (hon[:n_suspect], hon_p[:n_suspect])}
    P, _ = sample_lists(model, fr, n_suspect, temp=0.9, seed=seed + 13)
    sus["temperature 0.90"] = (P, score_paths(model, fr, P))
    set_state(model, copy_with_noise(base, 0.01, seed=seed + 14))
    P, _ = sample_lists(model, fr, n_suspect, seed=seed + 15)
    set_state(model, base)
    sus["weight noise 1%"] = (P, score_paths(model, fr, P))
    log(f"reference and first suspects sampled · {time.time() - t0:.0f} s")
    # fine-tune with the budget; the model after `steps` steps is the last suspect, and checkpoints are kept for locate
    marks = sorted({s for s in (0, 1, 2, 5, 10, 20, 40, 80) if s < steps} | {steps})
    text_ids = enc.encode(unrelated_text(), disallowed_special=())
    half = max(1, steps // 2)
    # first pass: reach the half-way and final weights, sampling a suspect at each
    tuned = {}
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.0)
    ids, g = torch.as_tensor(text_ids), torch.Generator().manual_seed(5)
    for step in range(1, steps + 1):
        start = torch.randint(0, len(ids) - 65, (8,), generator=g)
        logits, _ = model(torch.stack([ids[s:s + 64] for s in start]))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.stack([ids[s + 1:s + 65] for s in start]).reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (half, steps):
            tuned[step] = (sample_lists(model, fr, n_suspect, seed=seed + 20 + step)[0], relative_change(base, state(model)))
    del opt, logits, loss
    for p in model.parameters():
        p.grad = None
    set_state(model, base)
    del base                                   # memory: the tracking pass below needs room for four copies of the weights
    gc.collect()
    for step, (P, moved) in tuned.items():
        sus[f"fine-tuned {step} steps"] = (P, score_paths(model, fr, P))
    log(f"fine-tuned suspects sampled · {time.time() - t0:.0f} s")
    # second pass, same path: the budget, and every suspect's lists scored at each checkpoint
    everything = np.concatenate([v[0] for v in sus.values()])
    track = track_training(model, fr, text_ids, ref[:32], ref_p[:32], steps=steps, score_at=marks, score_lists=everything, log=log)
    scores = track.pop("scores")
    res = {**SRC, "prompt": PROMPT, "n_reference": n_reference, "n_suspect": n_suspect, "steps": steps, "checkpoints": marks,
           "weights_moved": {f"fine-tuned {s} steps": m for s, (_, m) in tuned.items()}, "budget": track, "suspects": {}}
    idx = (everything.astype(int) - 1)[..., None]
    ll = np.stack([np.log(np.clip(np.take_along_axis(scores[s], idx, 2)[..., 0], 1e-30, 1)).sum(1) for s in marks])
    at = 0
    for name, (P, pr) in sus.items():
        rows = slice(at, at + len(P))
        at += len(P)
        best, keep, tot = locate(ll[:, rows], marks)
        end = cs.compare_batches(P, ref, alpha=alpha / 2)
        res["suspects"][name] = dict(
            samples_only=dict(end_excess=end["excess"], end_verdict=end["verdict"], surprisal_z=cs.surprisal_test(P, ref, alpha=alpha / 2)["z"],
                              **{"split_" + k: v for k, v in cs.setting_or_source(P, ref, alpha=alpha).items()}),
            with_probabilities=exact_verdict(P, pr, hon[n_suspect:], hon_p[n_suspect:], alpha=alpha, draws=150, seed=seed),
            located_at_step=int(best), steps_not_ruled_out=[int(k) for k in keep], log_likelihood_per_list=(tot / len(P)).tolist())
        r = res["suspects"][name]
        log(f"   {name:22s} samples only: end {r['samples_only']['end_verdict']}, split {r['samples_only']['split_verdict']} · with probabilities: {r['with_probabilities']['verdict']} (T = {r['with_probabilities']['temperature']:.2f}) · located at step {best}, not ruled out: {keep}")
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(out / "results.json", "w"), indent=1, default=float)
    _figure(res, out / "open_weight.png")
    log(f"open-weight section done in {res['seconds']} s · {out / 'results.json'}")
    return res


def _figure(res, path):
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"token table E": "#0072B2", "MLP": "#D55E00", "attention": "#009E73", "rescaling": "#CC79A7", "position table P": "#999999"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    steps = np.arange(len(res["budget"]["S"]))
    for k, v in res["budget"]["by_kind"].items():
        a.plot(steps, np.concatenate([[0], np.cumsum(v)]), color=colours[k], label=k)
    a.plot(steps, np.concatenate([[0], np.cumsum(np.sum(list(res["budget"]["by_kind"].values()), 0))]), color="black", lw=1, label="sum of the parts")
    a.plot(steps, np.array(res["budget"]["S"]) - res["budget"]["S"][0], "o", ms=3, color="black", label="measured")
    a.set_xlabel("fine-tune step")
    a.set_ylabel("cloud moved from the start (bits per answer)")
    a.set_title("Which matrices moved the cloud", loc="left")
    a.legend(frameon=False, fontsize=8)
    for i, (name, r) in enumerate(res["suspects"].items()):
        v = np.array(r["log_likelihood_per_list"])
        b.plot(range(len(res["checkpoints"])), v - v.max(), marker="o", ms=3, label=name)
    b.set_xticks(range(len(res["checkpoints"])))
    b.set_xticklabels(res["checkpoints"])
    b.set_xlabel("candidate: reference after this many fine-tune steps")
    b.set_ylabel("log-likelihood per list, below the best (nats)")
    b.set_title("Which candidate each suspect's lists point to", loc="left")
    b.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
