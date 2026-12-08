"""Python port of the Conversation Cloud core (index.html CORE block), vectorised for many draws."""
import numpy as np
V, GAMMA = 41, 0.18
U = -1 + 2 * np.arange(V) / (V - 1)

def dist(m, kappa, T):            # m: array of centres -> (len(m), V) probabilities
    z = -kappa * (U[None, :] - np.asarray(m)[:, None]) ** 2 / (2 * T)
    z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)

def nucleus(p, topP):             # contiguous grow-from-mode, as in the artifact (works because p is unimodal on the axis)
    n = p.shape[0]; lo = p.argmax(1); hi = lo.copy(); cum = p[np.arange(n), lo].copy()
    for _ in range(V):
        need = cum < topP - 1e-12
        if not need.any(): break
        l = np.where(lo > 0, p[np.arange(n), np.maximum(lo - 1, 0)], -1.0)
        r = np.where(hi < V - 1, p[np.arange(n), np.minimum(hi + 1, V - 1)], -1.0)
        left = need & (l >= r); right = need & ~(l >= r) & (r >= 0)
        lo = np.where(left, lo - 1, lo); cum = np.where(left, cum + l, cum)
        hi = np.where(right, hi + 1, hi); cum = np.where(right, cum + r, cum)
    return lo, hi, cum

def run(c=0.45, kappa=60, T=1.0, topP=0.9, alpha=0.6, n=24, M=2000, s0=0.0, seed=0):
    rng = np.random.default_rng(seed); s = np.full(M, s0, float); s_raw = s.copy(); out = np.zeros(M, bool)
    lnK = H = Zs = 0.0
    for i in range(n):
        m = (1 - alpha) * c + alpha * s; p = dist(m, kappa, T); lo, hi, cum = nucleus(p, topP)
        mask = (np.arange(V)[None, :] >= lo[:, None]) & (np.arange(V)[None, :] <= hi[:, None])
        q = p * mask; q /= q.sum(1, keepdims=True)
        k = (q.cumsum(1) < rng.random(M)[:, None]).sum(1).clip(0, V - 1)
        s += GAMMA * (U[k] - s)
        # raw draws (no top-p) to measure the pass share
        mr = (1 - alpha) * c + alpha * s_raw; pr = dist(mr, kappa, T); lr, hr, _ = nucleus(pr, topP)
        kr = (pr.cumsum(1) < rng.random(M)[:, None]).sum(1).clip(0, V - 1)
        out |= (kr < lr) | (kr > hr); s_raw += GAMMA * (U[kr] - s_raw)
        lnK += np.log(hi - lo + 1).mean(); H += (-(q * np.log(q + 1e-300)).sum(1)).mean(); Zs += cum.mean()
    return dict(spread=s.std(), mean=s.mean(), lnK=lnK, H=H, Z=Zs / n, passed=(~out).mean())

def envelope(c=0.45, kappa=60, T=1.0, topP=0.9, alpha=0.6, n=600):
    hiE = loE = 0.0
    for _ in range(n):
        for side in (1, -1):
            e = hiE if side > 0 else loE; m = (1 - alpha) * c + alpha * e
            lo, hi, _ = nucleus(dist([m], kappa, T), topP); edge = U[hi[0]] if side > 0 else U[lo[0]]
            e = e + GAMMA * (edge - e)
            if side > 0: hiE = e
            else: loE = e
    pc = dist([c], kappa, T); lo, hi, _ = nucleus(pc, topP); h = max(U[hi[0]] - c, c - U[lo[0]])
    ms = (1 - alpha) * c + alpha * hiE; lo2, hi2, _ = nucleus(dist([ms], kappa, T), topP); heff = U[hi2[0]] - ms
    return dict(sim=hiE - c, formula_c=h / (1 - alpha), formula_settled=heff / (1 - alpha), h=h)
