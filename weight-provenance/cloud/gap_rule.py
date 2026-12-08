"""gap_rule: the gap rule with walls, as an exact probability for the next answer in a list of numbers.

Brigid Bernier and Claude (Anthropic), December 2026.

For a list of whole numbers in [lo, hi] with answers v_1..v_k so far, and u = 2(v - lo)/(hi - lo) - 1 in [-1, 1]:

    p(v | history) = exp(-beta V) / Z                      over the values not yet given
    V(u) = - gamma ln(|u - u_k| + delta)                   stay away from the last answer
           - sum_j ln(1 - kappa_s g_j(u))                  a hole round every earlier answer
           - [tenth of the range already used] ln(1 - kappa)
           - sum_{w = -1, +1} ln(1 - kappa_w h_w(u))        a hole at each end of the range        [nats]
    g_j(u) = exp(-(u - u_j)^2 / 2 d^2),   h_w(u) = exp(-(u - w)^2 / 2 d_w^2)
    force:  F = -dV/du ;  V(u) - V(u0) = - integral of F du from u0 to u

Six settings: gamma, kappa, kappa_s, d, kappa_w, d_w (no units; d and d_w are in units of u, half the range = 1).
beta = 1/T is 1 unless a temperature-like exponent is being fitted for a suspect batch.
Solving for the settings from sampled lists is the inversion: maximum likelihood, scored in bits per answer.
"""
import math
import numpy as np
from scipy.optimize import minimize, minimize_scalar

DELTA = 0.005
NAMES = ["gamma", "kappa", "kappa_s", "d", "kappa_w", "d_w"]
LIMITS = {"gamma": (0.0, 6.0), "kappa": (0.0, 0.9995), "kappa_s": (0.0, 0.9995), "d": (0.02, 0.6),
          "kappa_w": (0.0, 0.9995), "d_w": (0.01, 0.6)}
# one setting for three models (Haiku, Sonnet, Opus 5.5), lists of ten from 1 to 100, fitted 5 Dec 2026
SHARED = {"gamma": 2.6849424671970046, "kappa": 0.8689390192116858, "kappa_s": 0.9995, "d": 0.26789768816683235,
          "kappa_w": 0.9985407044150336, "d_w": 0.0764645955663063}


def distinct(lists):
    """Each different list once (the settings are fitted to distinct lists, as in the report)."""
    return np.array(sorted(set(tuple(int(x) for x in v) for v in lists)))


class Rows:
    """One row per (list, position >= first): the history and the answer given. Everything that does not depend on
    the settings is computed once here."""

    def __init__(self, lists, lo=1, hi=100, first=5, forbid_repeats="auto"):
        L = np.asarray(lists).astype(int)
        n, T = L.shape
        v = np.arange(lo, hi + 1)
        self.lo, self.hi, self.V = lo, hi, len(v)
        self.u = 2 * (v - lo) / (hi - lo) - 1
        tenth = np.minimum(9, ((v - lo) * 10) // (hi - lo + 1))
        U = 2 * (L - lo) / (hi - lo) - 1
        Dc = np.minimum(9, ((L - lo) * 10) // (hi - lo + 1))
        rows = [(i, t) for i in range(n) for t in range(first - 1, T)]
        self.li = np.array([r[0] for r in rows])
        self.t = np.array([r[1] for r in rows])
        self.N = N = len(rows)
        H = np.zeros((N, T - 1))
        self.Hm = np.zeros((N, T - 1), bool)
        self.y = np.zeros(N, int)
        used = np.zeros((N, self.V), bool)
        self.used_tenth = np.zeros((N, self.V), bool)
        for r, (i, t) in enumerate(rows):
            H[r, :t] = U[i, :t]
            self.Hm[r, :t] = True
            self.y[r] = L[i, t] - lo
            used[r, L[i, :t] - lo] = True
            self.used_tenth[r] = np.isin(tenth, Dc[i, :t])
        last = H[np.arange(N), self.t - 1]
        self.log_gap = np.log(np.abs(self.u[None, :] - last[:, None]) + DELTA)
        self.sq = (self.u[None, None, :] - H[:, :, None]) ** 2
        self.wall_sq = np.stack([(self.u + 1) ** 2, (self.u - 1) ** 2])
        repeats = any(len(set(row)) < len(row) for row in L.tolist())
        self.repeats_seen = repeats
        forbid = forbid_repeats is True or (forbid_repeats == "auto" and not repeats)
        self.used = used if forbid else np.zeros_like(used)

    def die_bits(self):
        """A fair die over the values not yet given: the score of knowing nothing, bits per answer."""
        return float(np.mean(np.log2(self.V - self.t))) if self.used.any() else math.log2(self.V)


def logp(S, R, beta=1.0, full=False):
    """Natural log of the probability of every value (full) or of the answer given, for every row."""
    z = S["gamma"] * R.log_gap
    if S["kappa"] > 0:
        z = z + np.where(R.used_tenth, math.log(max(1 - S["kappa"], 1e-12)), 0.0)
    if S["kappa_s"] > 0:
        z = z + (np.log(np.maximum(1 - S["kappa_s"] * np.exp(-R.sq / (2 * S["d"] ** 2)), 1e-12)) * R.Hm[:, :, None]).sum(1)
    if S["kappa_w"] > 0:
        z = z + np.log(np.maximum(1 - S["kappa_w"] * np.exp(-R.wall_sq / (2 * S["d_w"] ** 2)), 1e-12)).sum(0)[None, :]
    z = np.where(R.used, -np.inf, beta * z)
    z = z - z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return lp if full else lp[np.arange(R.N), R.y]


def bits(S, R, beta=1.0):
    """Bits per answer the rule needs for these lists (lower is better; compare with R.die_bits())."""
    return float(-logp(S, R, beta).mean() / math.log(2))


def fit(R, start=None, free=NAMES):
    """Solve for the settings that make the observed lists most likely. Returns (settings, bits per answer)."""
    S0 = dict(SHARED)
    S0.update(start or {})
    unpack = lambda x: {**S0, **{k: float(v) for k, v in zip(free, x)}}
    r = minimize(lambda x: bits(unpack(x), R), [S0[k] for k in free], method="L-BFGS-B",
                 bounds=[LIMITS[k] for k in free], options={"maxiter": 200})
    return unpack(r.x), float(r.fun)


def held_out_bits(lists, lo=1, hi=100, first=5, folds=5, seed=0, start=None):
    """Bits per answer on lists the fit never saw (mean, standard error over lists)."""
    L = np.asarray(lists)
    idx = np.random.default_rng(seed).permutation(len(L))
    per = np.zeros(len(L))
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        S, _ = fit(Rows(L[tr], lo, hi, first), start)
        Rt = Rows(L[te], lo, hi, first)
        lp = -logp(S, Rt) / math.log(2)
        for j, i in enumerate(te):
            per[i] = lp[Rt.li == j].mean()
    return float(per.mean()), float(per.std() / math.sqrt(len(per)))


def bounds(lists, lo=1, hi=100, first=5, B=20, seed=0, start=None):
    """5% to 95% range of each setting when the lists are re-drawn with replacement and the fit repeated."""
    L = np.asarray(lists)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        S, _ = fit(Rows(L[rng.integers(0, len(L), len(L))], lo, hi, first), start)
        out.append([S[k] for k in NAMES])
    q = np.percentile(np.array(out), [5, 95], axis=0)
    return {k: (float(q[0, j]), float(q[1, j])) for j, k in enumerate(NAMES)}


def fit_beta(S, R):
    """Temperature-like exponent for a suspect batch under fixed settings: the beta that makes its lists most
    likely. beta > 1: sharper than the rule (cooler); beta < 1: flatter (warmer)."""
    r = minimize_scalar(lambda lb: bits(S, R, math.exp(lb)), bounds=(-1.6, 1.6), method="bounded")
    return float(math.exp(r.x)), float(r.fun)


def expected_use(S, R, beta=1.0):
    """How often the rule expects each value over these rows, and how often it was given."""
    return np.exp(logp(S, R, beta, full=True)).sum(0), np.bincount(R.y, minlength=R.V).astype(float)
