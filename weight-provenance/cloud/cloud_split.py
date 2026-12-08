"""cloud_split: split a pool of reply paths into clouds (clades) and trace how they diverge.

A path is one reply: a list of numbers in [lo, hi]. No model labels are used anywhere in this file.
Brigid Bernier and Claude (Anthropic), December 2026.

Terms
  code      how a path is turned into symbols for the tree:
              'direction'  first answer L/H (below or above mid-range), then U/D for every move up or down
              'value'      the answers themselves
  node      a point where paths that agreed so far stop agreeing (a change of direction, or a different value)
  cloud     a branch that (1) holds at least `min_share` of the pool and (2) ends up somewhere different from
            its sister branches: its divergence at the last sampled points exceeds both `min_bits` and what
            random re-division of the same paths gives (the 1 − alpha quantile of a permutation null)
  subpopulation   a branch that fails either test; it stays inside its parent cloud
  batch     a set of paths known to share one source. Comparing whole batches (compare_batches, group_batches,
            classify_batch) is the test that separates sources; splitting one pooled bag by its tree separates
            lineages (shared openings), which is a different thing.
"""
import math
import collections
import numpy as np


def encode(path, code="direction", lo=1, hi=100):
    path = [int(v) for v in path]
    if code == "value":
        return tuple(path)
    mid = (lo + hi) / 2
    return ("L" if path[0] < mid else "H",) + tuple("U" if b > a else "D" for a, b in zip(path[:-1], path[1:]))


class Node:
    def __init__(self, key=(), parent=None):
        self.key, self.parent, self.children, self.idx = key, parent, {}, []

    @property
    def depth(self):
        return len(self.key)


def build_tree(seqs):
    """Prefix tree of the coded paths. Every node keeps the indices of the paths that pass through it."""
    root = Node()
    for i, s in enumerate(seqs):
        node = root
        node.idx.append(i)
        for sym in s:
            if sym not in node.children:
                node.children[sym] = Node(node.key + (sym,), node)
            node = node.children[sym]
            node.idx.append(i)
    return root


def _hist(values, lo, hi, bins):
    h = np.bincount(np.minimum(bins - 1, ((np.asarray(values) - lo) * bins) // (hi - lo + 1)).astype(int), minlength=bins).astype(float)
    return h / h.sum()


def js_bits(p, q):
    """Jensen–Shannon divergence between two distributions, in bits (0 = identical, 1 = no overlap)."""
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(a[a > 0] * np.log2(a[a > 0] / b[a > 0])))
    return (kl(p, m) + kl(q, m)) / 2


def end_divergence(P, ia, ib, lo=1, hi=100, last=3, bins=10):
    """How differently two groups of paths end: mean JS divergence (bits) of their answers at the last `last`
    positions, with answers binned into `bins` equal parts of the range."""
    P = np.asarray(P)
    return float(np.mean([js_bits(_hist(P[ia, k], lo, hi, bins), _hist(P[ib, k], lo, hi, bins)) for k in range(P.shape[1] - last, P.shape[1])]))


def split_test(P, ia, ib, rng, n_perm=300, alpha=0.01, **kw):
    """Observed end divergence of two groups, and the (1 − alpha) quantile it would reach if the same paths were
    divided at random into groups of the same sizes."""
    ia, ib = np.asarray(ia), np.asarray(ib)
    obs = end_divergence(P, ia, ib, **kw)
    both = np.concatenate([ia, ib])
    null = []
    for _ in range(n_perm):
        o = rng.permutation(both)
        null.append(end_divergence(P, o[:len(ia)], o[len(ia):], **kw))
    return obs, float(np.quantile(null, 1 - alpha))


def find_clouds(P, code="direction", lo=1, hi=100, min_share=0.05, min_bits=0.10, alpha=0.01, min_group=12, seed=0, **kw):
    """Walk the tree from the root. At every node, a child branch becomes a new cloud if it is big enough and ends
    differently enough from the rest of the node (see the module text); otherwise it stays in its parent's cloud.
    Returns (cloud label per path, table of every test made, tree root, coded paths)."""
    rng = np.random.default_rng(seed)
    P = np.asarray(P)
    seqs = [encode(p, code, lo, hi) for p in P]
    root = build_tree(seqs)
    N = len(P)
    label = np.array(["0"] * N, dtype=object)
    tests, counter = [], [0]

    def walk(node, cloud):
        kids = sorted(node.children.values(), key=lambda c: -len(c.idx))
        for c in kids:
            rest = np.setdiff1d(node.idx, c.idx)
            new = cloud
            if len(c.idx) >= max(min_group, min_share * N) and len(rest) >= min_group:
                obs, thr = split_test(P, c.idx, rest, rng, alpha=alpha, lo=lo, hi=hi, **kw)
                is_new = obs > max(min_bits, thr)
                tests.append(dict(node=c.key, n=len(c.idx), rest=len(rest), share=len(c.idx) / N, end_divergence=obs, null=thr, new_cloud=bool(is_new)))
                if is_new:
                    counter[0] += 1
                    new = f"{cloud}.{counter[0]}"
                    label[c.idx] = new
            walk(c, new)

    walk(root, "0")
    return label, tests, root, seqs


# ----------------------------------------------------------------------------------------------------------------
# Batch against batch. A batch is a set of paths known to come from ONE source (one model, one copy, one setting).
# This is the form of the test that works: two batches are compared by where they end, against what one source
# gives by chance for batches of that size.
# ----------------------------------------------------------------------------------------------------------------

def same_source_level(n1, n2, bins=10, alpha=0.01):
    """Closed form: how far apart two batches of n1 and n2 paths from ONE source end by chance, at one position.

        D = (1 / (8 ln 2)) * (1/n1 + 1/n2) * X   [bits],   X ~ chi-square with (bins - 1) degrees of freedom

    Returns (mean, 1 - alpha quantile) in bits. For n1 = n2 = n the mean is (bins - 1) / (4 n ln 2)."""
    from statistics import NormalDist
    k = bins - 1
    z = NormalDist().inv_cdf(1 - alpha)
    chi_q = k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3          # Wilson–Hilferty quantile of chi-square
    c = (1 / n1 + 1 / n2) / (8 * math.log(2))
    return c * k, c * chi_q


def batch_size_needed(true_bits, bins=10, alpha=0.01):
    """Paths per batch at which a real end divergence of `true_bits` reaches the chance level (about even odds of
    detection); use two to three times this for reliable detection."""
    return same_source_level(1, 1, bins, alpha)[1] / (2 * true_bits)


def compare_batches(A, B, lo=1, hi=100, last=3, bins=10, n_perm=300, alpha=0.01, min_bits=0.10, seed=0):
    """Verdict for two batches of paths.
        'same'           their end divergence is within what one source gives by chance (1 - alpha level)
        'subpopulation'  above chance, but the excess over chance stays under the defined value `min_bits`
        'new cloud'      above chance, and the excess over chance is more than `min_bits`
    The excess is the observed end divergence minus the mean reached when the same paths are divided at random."""
    A, B = np.asarray(A), np.asarray(B)
    P = np.vstack([A, B])
    ia, ib = np.arange(len(A)), len(A) + np.arange(len(B))
    rng = np.random.default_rng(seed)
    kw = dict(lo=lo, hi=hi, last=last, bins=bins)
    obs = end_divergence(P, ia, ib, **kw)
    null = []
    for _ in range(n_perm):
        o = rng.permutation(len(P))
        null.append(end_divergence(P, o[:len(A)], o[len(A):], **kw))
    chance_mean, chance_q = float(np.mean(null)), float(np.quantile(null, 1 - alpha))
    excess = obs - chance_mean
    verdict = "same" if obs <= chance_q else ("subpopulation" if excess <= min_bits else "new cloud")
    return dict(end_divergence=obs, chance_mean=chance_mean, chance_level=chance_q, excess=excess, verdict=verdict,
                n=(len(A), len(B)))


def group_batches(batches, **kw):
    """Unlabelled batches -> sources. Start with every batch alone; keep joining the two groups that end most alike
    for as long as the pair's verdict is 'same' (joined groups are compared with all their paths, so the test
    sharpens as groups grow). Returns (group number per batch, verdicts between the final groups)."""
    groups = [[i] for i in range(len(batches))]
    paths = lambda g: np.vstack([np.asarray(batches[i]) for i in g])
    done = {}

    def pair(ga, gb):
        key = (tuple(sorted(ga)), tuple(sorted(gb)))
        if key not in done:
            done[key] = compare_batches(paths(ga), paths(gb), **kw)
        return done[key]

    while len(groups) > 1:
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                r = pair(groups[a], groups[b])
                if r["verdict"] == "same" and (best is None or r["excess"] < best[0]):
                    best = (r["excess"], a, b)
        if best is None:
            break
        _, a, b = best
        groups[a] += groups[b]
        del groups[b]
    label = np.zeros(len(batches), int)
    for g, members in enumerate(groups):
        label[members] = g
    between = [dict(groups=(a, b), **pair(groups[a], groups[b]))
               for a in range(len(groups)) for b in range(a + 1, len(groups))]
    return label, between


def classify_batch(batch, references, **kw):
    """One batch against named reference batches (dict name -> paths). Returns the reference it ends most like, the
    verdict against that reference, and the full table. A verdict other than 'same' against every reference means
    the batch is not one of the references as sampled: a modified copy, another setting, or another model."""
    table = {name: compare_batches(batch, ref, **kw) for name, ref in references.items()}
    nearest = min(table, key=lambda name: table[name]["excess"])
    return nearest, table[nearest]["verdict"], table


# ----------------------------------------------------------------------------------------------------------------
# A fitted cloud and the surprisal test. Still samples only, but it uses every answer in a list, not only where the
# list ends. The cloud here is the simplest one with memory: the chance of each next number given the number before.
#
#   bits of one list   b = -log2 p1(v_1) - sum_{k>=2} log2 p(v_k | v_{k-1})                      [bits per list]
#   drift              d = mean b over the suspect batch - mean b over held-back reference lists  [bits per list]
#   test               Z = d / ( s0 * sqrt(1/n + 1/n0) ),  s0 = spread of b over the n0 held-back reference lists
# ----------------------------------------------------------------------------------------------------------------

def choose_a(paths, lo=1, hi=100, grid=(1, 3, 10, 30, 100, 300, 1000, 1e4, 1e6), seed=0):
    """The pseudo-count weight that predicts held-back lists best: the lists are halved and each half is scored by a
    cloud fitted to the other. Small for a source with strong habits, large for a source spread over the range."""
    P = np.asarray(paths)
    o = np.random.default_rng(seed).permutation(len(P))
    A, B = P[o[::2]], P[o[1::2]]
    score = [cloud_bits(B, fit_cloud(A, lo, hi, a), lo).mean() + cloud_bits(A, fit_cloud(B, lo, hi, a), lo).mean() for a in grid]
    return float(grid[int(np.argmin(score))])


def fit_cloud(paths, lo=1, hi=100, a=5.0):
    """Cloud fitted to sampled paths: (probabilities of the first answer, table of next answer given the previous).
    `a` is the weight, in pseudo-counts, of the overall answer frequencies used where a transition was rarely seen;
    a = "auto" picks it by how well held-back lists are predicted (choose_a)."""
    if a == "auto":
        a = choose_a(paths, lo, hi)
    P = np.asarray(paths).astype(int) - lo
    V = hi - lo + 1
    m = np.bincount(P.ravel(), minlength=V) + 0.5
    m = m / m.sum()
    first = np.bincount(P[:, 0], minlength=V) + a * m
    C = np.zeros((V, V))
    np.add.at(C, (P[:, :-1].ravel(), P[:, 1:].ravel()), 1)
    return first / first.sum(), (C + a * m[None, :]) / (C.sum(1, keepdims=True) + a)


def cloud_bits(paths, cloud, lo=1):
    """Surprisal of each path under a fitted cloud, in bits per list."""
    first, table = cloud
    P = np.asarray(paths).astype(int) - lo
    return -np.log2(first[P[:, 0]]) - np.log2(table[P[:, :-1], P[:, 1:]]).sum(1)


def surprisal_test(suspect, reference, lo=1, hi=100, alpha=0.01, a="auto", seed=0):
    """Are the suspect's lists as surprising, under a cloud fitted to the reference, as the reference's own lists?
    The reference is divided at random: one half fits the cloud, the other half says how surprising the source's
    own unseen lists are. Returns the drift in bits per list, Z, and the verdict."""
    from statistics import NormalDist
    R = np.asarray(reference)
    o = np.random.default_rng(seed).permutation(len(R))
    fit, held = R[o[: len(R) // 2]], R[o[len(R) // 2:]]
    cloud = fit_cloud(fit, lo, hi, a)
    b0, b = cloud_bits(held, cloud, lo), cloud_bits(suspect, cloud, lo)
    drift = float(b.mean() - b0.mean())
    z = drift / (float(b0.std(ddof=1)) * math.sqrt(1 / len(b) + 1 / len(b0)))
    return dict(drift_bits_per_list=drift, z=float(z), same_source=bool(abs(z) <= NormalDist().inv_cdf(1 - alpha / 2)),
                n=(len(b), len(b0)))


# ----------------------------------------------------------------------------------------------------------------
# Setting or source, from samples alone. A temperature-like setting changes a cloud in one known way:
#     p_beta(v) = p(v)^beta / sum_u p(u)^beta,   beta = 1 / T          (beta has no units)
# So: fit a cloud to half of the reference, find the beta that best explains the suspect's lists, then ask whether
# the suspect's use of each value fits that tempered cloud. Both answers are judged against batches of the
# reference's own held-back lists put through the same steps.
#     'same'     beta and the value counts are both within what the reference's own batches give
#     'setting'  beta differs; once it is allowed for, the value counts fit
#     'source'   the value counts do not fit at any beta: other weights, or a change that is not temperature-like
# ----------------------------------------------------------------------------------------------------------------

def _counts(paths, lo, V):
    P = np.asarray(paths).astype(int) - lo
    c1 = np.bincount(P[:, 0], minlength=V).astype(float)
    C = np.zeros((V, V))
    np.add.at(C, (P[:, :-1].ravel(), P[:, 1:].ravel()), 1)
    return c1, C


def _pearson(O, E, min_expected=5.0):
    """Observed against expected use of each value, values with small expectation pooled; X2 per degree of freedom."""
    x2, df, o, e = 0.0, 0, 0.0, 0.0
    for j in np.argsort(-E):
        o, e = o + O[j], e + E[j]
        if e >= min_expected:
            x2, df, o, e = x2 + (o - e) ** 2 / e, df + 1, 0.0, 0.0
    if e > 0 and df > 0:
        x2 += (o - e) ** 2 / e
    return x2 / max(df - 1, 1)


def fit_beta(paths, cloud, lo=1, iters=25):
    """The exponent beta at which a fitted cloud best explains these paths (maximum likelihood; Newton steps, the
    likelihood is concave in beta). Returns (beta, observed use of each value, use expected at that beta)."""
    first, table = cloud
    V = len(first)
    L1, LT = np.log(first), np.log(table)
    c1, C = _counts(paths, lo, V)
    rows, n, beta = C.sum(1), c1.sum(), 1.0

    def tempered(b):
        f = np.exp(b * L1 - (b * L1).max())
        T = np.exp(b * LT - (b * LT).max(1, keepdims=True))
        return f / f.sum(), T / T.sum(1, keepdims=True)

    for _ in range(iters):
        f, T = tempered(beta)
        m1, mp = f @ L1, (T * LT).sum(1)
        grad = c1 @ L1 - n * m1 + (C * LT).sum() - rows @ mp
        curv = n * (f @ L1 ** 2 - m1 ** 2) + rows @ ((T * LT ** 2).sum(1) - mp ** 2)
        step = grad / curv
        beta = float(np.clip(beta + step, 0.2, 5.0))
        if abs(step) < 1e-7:
            break
    f, T = tempered(beta)
    return beta, c1 + C.sum(0), n * f + rows @ T


def null_batches(rng, N, n, draws):
    """Batches of n drawn from N held-back lists, and the factor by which their spread understates the spread of a
    fresh batch measured against them. The held-back lists are themselves only a sample of the source: batches drawn
    from them without repeats vary too little, by (1 - n/N) in variance, and are centred on the held-back lists'
    own mean, which is off by 1/N in variance. Without repeats when n <= N/2, otherwise with repeats."""
    if n <= N // 2:
        return [rng.choice(N, n, replace=False) for _ in range(draws)], math.sqrt((1 + n / N) / (1 - n / N))
    return [rng.integers(0, N, n) for _ in range(draws)], math.sqrt(1 + n / N)


def split_null(reference, n, lo=1, hi=100, a="auto", draws=400, seed=0):
    """What batches of n of the reference's own held-back lists give for beta and for the value-count statistic."""
    rng = np.random.default_rng(seed)
    R = np.asarray(reference)
    o = rng.permutation(len(R))
    fit, held = R[o[: len(R) // 2]], R[o[len(R) // 2:]]
    cloud = fit_cloud(fit, lo, hi, a)
    B, X = [], []
    batches, widen = null_batches(rng, len(held), n, draws)
    for i in batches:
        b, O, E = fit_beta(held[i], cloud, lo)
        B.append(b), X.append(math.log(_pearson(O, E)))
    return dict(cloud=cloud, lo=lo, n=n, beta_mean=float(np.mean(B)), beta_sd=float(np.std(B, ddof=1)) * widen,
                logx_mean=float(np.mean(X)), logx_sd=float(np.std(X, ddof=1)) * widen, held=len(held))


def split_verdict(suspect, null, alpha=0.01):
    """Verdict for one suspect batch (same size as the null's batches). alpha is shared between the two questions."""
    from statistics import NormalDist
    b, O, E = fit_beta(suspect, null["cloud"], null["lo"])
    zb = (b - null["beta_mean"]) / null["beta_sd"]
    zx = (math.log(_pearson(O, E)) - null["logx_mean"]) / null["logx_sd"]
    verdict = ("source" if zx > NormalDist().inv_cdf(1 - alpha / 2)
               else "setting" if abs(zb) > NormalDist().inv_cdf(1 - alpha / 4) else "same")
    return dict(verdict=verdict, relative_temperature=null["beta_mean"] / b, z_beta=float(zb), z_counts=float(zx))


def setting_or_source(suspect, reference, lo=1, hi=100, alpha=0.01, a="auto", draws=400, seed=0):
    """Samples only: is the suspect batch the reference as sampled, the reference at another temperature-like
    setting, or another source? See the block comment above."""
    return split_verdict(suspect, split_null(reference, len(suspect), lo, hi, a, draws, seed), alpha)


def cascade(P, members):
    """Dispersion step by step inside one cloud: bits of new spread added at each position, given the answers before
    it (0 bits = every path that agreed so far gives the same next answer)."""
    P = np.asarray(P)[members]
    out = []
    for k in range(P.shape[1]):
        groups = collections.defaultdict(list)
        for row in P:
            groups[tuple(row[:k])].append(int(row[k]))
        h = 0.0
        for vals in groups.values():
            c = np.array(list(collections.Counter(vals).values()), float)
            p = c / c.sum()
            h += len(vals) / len(P) * float(-(p * np.log2(p)).sum())
        out.append(h)
    return out


def layout(root, n_total, min_share=0.015):
    """Coordinates for drawing the tree as a cladogram: branches holding less than `min_share` of the pool are
    dropped. Returns (segments, tips): segments are (x0, y0, x1, y1, share); tips are (x, depth, node)."""
    keep = lambda n: len(n.idx) >= min_share * n_total
    tips, segs, xpos = [], [], {}

    def place(node):
        kids = [c for c in sorted(node.children.values(), key=lambda c: c.key) if keep(c)]
        if not kids:
            xpos[node.key] = len(tips)
            tips.append((len(tips), node.depth, node))
            return xpos[node.key]
        xs = [place(c) for c in kids]
        xpos[node.key] = sum(xs) / len(xs)
        for c, x in zip(kids, xs):
            segs.append((xpos[node.key], node.depth, x, node.depth, len(c.idx) / n_total))      # across, at the split
            segs.append((x, node.depth, x, c.depth, len(c.idx) / n_total))                      # up, one step
        return xpos[node.key]

    place(root)
    return segs, tips, xpos
