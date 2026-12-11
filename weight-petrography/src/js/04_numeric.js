// ---- numeric: summaries that do not depend on how the units happen to be stored, and tests of whether order means anything
const Num = (() => {
  function stats(a) {
    let min = Infinity, max = -Infinity, sum = 0, sq = 0, zeros = 0; const n = a.length;
    for (let i = 0; i < n; i++) { const v = a[i]; if (v < min) min = v; if (v > max) max = v; sum += v; sq += v * v; if (v === 0) zeros++; }
    const mean = sum / n, sd = Math.sqrt(Math.max(0, sq / n - mean * mean));
    const m = Math.min(n, 120000), step = n / m, abs = new Float32Array(m); let q4 = 0;
    for (let i = 0; i < m; i++) { const v = a[Math.floor(i * step)]; abs[i] = Math.abs(v); const d = (v - mean) / (sd || 1); q4 += d * d * d * d; }
    abs.sort();
    let z = 0; while (z < m && abs[z] === 0) z++;                                    // typical size: 1.4826 x median of the non-zero sizes
    const scale = z < m ? 1.4826 * abs[z + Math.floor((m - z) / 2)] : (sd || 1);
    return { n, min, max, mean, sd, zeros, rms: Math.sqrt(sq / n), sq, abs, scale: scale > 0 ? scale : (sd || 1), kurt: q4 / m, absmax: Math.max(Math.abs(min), Math.abs(max)) };
  }
  const quant = (sortedAbs, p) => sortedAbs[clamp(Math.floor(p * (sortedAbs.length - 1)), 0, sortedAbs.length - 1)];
  function rank(sortedAbs, v) { let lo = 0, hi = sortedAbs.length; while (lo < hi) { const m = (lo + hi) >> 1; if (sortedAbs[m] < v) lo = m + 1; else hi = m; } return lo / sortedAbs.length; }
  function norms(a, rows, cols) {
    const r = new Float64Array(rows), c = new Float64Array(cols);
    for (let i = 0; i < rows; i++) { let s = 0; const b = i * cols; for (let j = 0; j < cols; j++) { const q = a[b + j] * a[b + j]; s += q; c[j] += q; } r[i] = Math.sqrt(s); }
    for (let j = 0; j < cols; j++) c[j] = Math.sqrt(c[j]);
    return { r, c };
  }
  // Is an axis ordered? Take lines running along the axis, remove what each line's positions share, and compare neighbours.
  // Returns the correlation one step apart and a variogram: half the mean squared difference at each lag, over the variance.
  const LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512];
  function texture(a, rows, cols, pr, pc, axis) {
    const len = axis === 0 ? rows : cols, other = axis === 0 ? cols : rows;
    if (len < 4 || other < 1) return null;
    const L = Math.min(len, 4096), M = Math.min(other, Math.max(1, Math.floor(1.6e6 / L))), st = other / M, X = new Float64Array(L * M);
    for (let k = 0; k < M; k++) {
      const o = Math.floor(k * st);
      for (let p = 0; p < L; p++) { const i = axis === 0 ? (pr ? pr[p] : p) : (pr ? pr[o] : o), j = axis === 0 ? (pc ? pc[o] : o) : (pc ? pc[p] : p); X[p * M + k] = a[i * cols + j]; }
    }
    for (let p = 0; p < L; p++) { let s = 0; for (let k = 0; k < M; k++) s += X[p * M + k]; s /= M; for (let k = 0; k < M; k++) X[p * M + k] -= s; }   // remove what a position shares across lines
    let v = 0; for (let i = 0; i < X.length; i++) v += X[i] * X[i]; v /= X.length;
    if (!(v > 0)) return null;
    let ab = 0, aa = 0, bb = 0;
    for (let p = 0; p + 1 < L; p++) for (let k = 0; k < M; k++) { const x = X[p * M + k], y = X[(p + 1) * M + k]; ab += x * y; aa += x * x; bb += y * y; }
    const lags = LAGS.filter(h => h <= L / 2), gam = lags.map(h => { let s = 0, n = 0; for (let p = 0; p + h < L; p++) for (let k = 0; k < M; k++) { const e = X[(p + h) * M + k] - X[p * M + k]; s += e * e; n++; } return 0.5 * s / n / v; });
    return { r1: ab / Math.sqrt(aa * bb), lags, gam, noise: 2 / Math.sqrt(Math.max(1, (L - 1) * M)), lines: M, len: L };
  }
  // leading principal directions by subspace iteration: W ~ sum_k s_k u_k v_k'
  function topDirs(a, rows, cols, k, iters) {
    const m = Math.max(1, Math.min(rows, Math.floor(9e6 / cols))), rs = rows / m;                 // long tables: an even subset of rows
    const V = []; let seed = 12345; const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x3fffffff - 1);
    for (let q = 0; q < k; q++) { const v = new Float64Array(cols); for (let j = 0; j < cols; j++) v[j] = rnd(); V.push(v); }
    const orth = () => { for (let q = 0; q < k; q++) { for (let p = 0; p < q; p++) { let d = 0; for (let j = 0; j < cols; j++) d += V[q][j] * V[p][j]; for (let j = 0; j < cols; j++) V[q][j] -= d * V[p][j]; } let nn = 0; for (let j = 0; j < cols; j++) nn += V[q][j] * V[q][j]; nn = Math.sqrt(nn) || 1; for (let j = 0; j < cols; j++) V[q][j] /= nn; } };
    orth();
    const y = new Float64Array(k);
    for (let it = 0; it < iters; it++) {
      const Z = V.map(() => new Float64Array(cols));
      for (let r = 0; r < m; r++) {
        const b = Math.floor(r * rs) * cols; y.fill(0);
        for (let j = 0; j < cols; j++) { const w = a[b + j]; if (w !== 0) for (let q = 0; q < k; q++) y[q] += w * V[q][j]; }
        for (let j = 0; j < cols; j++) { const w = a[b + j]; if (w !== 0) for (let q = 0; q < k; q++) Z[q][j] += w * y[q]; }
      }
      for (let q = 0; q < k; q++) V[q] = Z[q];
      orth();
    }
    const U = V.map(() => new Float64Array(rows)), s = new Float64Array(k);
    for (let r = 0; r < rows; r++) { const b = r * cols; for (let q = 0; q < k; q++) { let d = 0; for (let j = 0; j < cols; j++) d += a[b + j] * V[q][j]; U[q][r] = d; s[q] += d * d; } }
    for (let q = 0; q < k; q++) s[q] = Math.sqrt(s[q]);
    return { s, V, U, sub: m < rows };                    // U[q][r] is the coordinate of row r along direction q
  }
  // all principal stretches: eigenvalues of the smaller Gram matrix (Householder reduction, then implicit QL)
  function eigSym(A, n) {
    const d = new Float64Array(n), e = new Float64Array(n), at = (i, j) => i * n + j;
    for (let i = n - 1; i >= 1; i--) {
      const l = i - 1; let h = 0, scale = 0;
      if (l > 0) {
        for (let k = 0; k <= l; k++) scale += Math.abs(A[at(i, k)]);
        if (scale === 0) e[i] = A[at(i, l)];
        else {
          for (let k = 0; k <= l; k++) { A[at(i, k)] /= scale; h += A[at(i, k)] * A[at(i, k)]; }
          let f = A[at(i, l)], g = f >= 0 ? -Math.sqrt(h) : Math.sqrt(h);
          e[i] = scale * g; h -= f * g; A[at(i, l)] = f - g; f = 0;
          for (let j = 0; j <= l; j++) { g = 0; for (let k = 0; k <= j; k++) g += A[at(j, k)] * A[at(i, k)]; for (let k = j + 1; k <= l; k++) g += A[at(k, j)] * A[at(i, k)]; e[j] = g / h; f += e[j] * A[at(i, j)]; }
          const hh = f / (h + h);
          for (let j = 0; j <= l; j++) { f = A[at(i, j)]; e[j] = g = e[j] - hh * f; for (let k = 0; k <= j; k++) A[at(j, k)] -= f * e[k] + g * A[at(i, k)]; }
        }
      } else e[i] = A[at(i, l)];
    }
    for (let i = 0; i < n; i++) d[i] = A[at(i, i)];
    for (let i = 1; i < n; i++) e[i - 1] = e[i]; e[n - 1] = 0;
    for (let l = 0; l < n; l++) {
      let iter = 0, m;
      do {
        for (m = l; m < n - 1; m++) { const dd = Math.abs(d[m]) + Math.abs(d[m + 1]); if (Math.abs(e[m]) <= 2.3e-16 * dd) break; }
        if (m !== l) {
          if (iter++ === 80) throw new Error('The stretches did not converge.');
          let g = (d[l + 1] - d[l]) / (2 * e[l]), r = Math.hypot(g, 1);
          g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r));
          let s = 1, c = 1, p = 0, i;
          for (i = m - 1; i >= l; i--) {
            let f = s * e[i]; const b = c * e[i];
            e[i + 1] = r = Math.hypot(f, g);
            if (r === 0) { d[i + 1] -= p; e[m] = 0; break; }
            s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2 * c * b; d[i + 1] = g + (p = s * r); g = c * r - b;
          }
          if (r === 0 && i >= l) continue;
          d[l] -= p; e[l] = g; e[m] = 0;
        }
      } while (m !== l);
    }
    return d;
  }
  function stretches(a, rows, cols) {
    const byCols = cols <= rows, p = byCols ? cols : rows, G = new Float64Array(p * p);
    if (byCols) { for (let r = 0; r < rows; r++) { const b = r * cols; for (let i = 0; i < p; i++) { const w = a[b + i]; if (w === 0) continue; const gi = i * p; for (let j = 0; j <= i; j++) G[gi + j] += w * a[b + j]; } } }
    else { for (let i = 0; i < p; i++) for (let j = 0; j <= i; j++) { let s = 0; const bi = i * cols, bj = j * cols; for (let c = 0; c < cols; c++) s += a[bi + c] * a[bj + c]; G[i * p + j] = s; } }
    for (let i = 0; i < p; i++) for (let j = 0; j < i; j++) G[j * p + i] = G[i * p + j];
    const ev = eigSym(G, p), s = new Float32Array(p);
    for (let i = 0; i < p; i++) s[i] = Math.sqrt(Math.max(0, ev[i]));
    s.sort(); s.reverse();
    return s;
  }
  const canStretch = (rows, cols) => { const p = Math.min(rows, cols), q = Math.max(rows, cols); return p >= 2 && p <= 1700 && q * p * p <= 8e9; };
  // a section through the right Cauchy-Green tensor C = W'W on two axes: principal values and the angle of the long axis
  function mohr(caa, cbb, cab) { const c = (caa + cbb) / 2, r = Math.hypot((caa - cbb) / 2, cab); return { l1: c + r, l2: Math.max(0, c - r), centre: c, radius: r, theta: 0.5 * Math.atan2(2 * cab, caa - cbb) }; }
  return { stats, quant, rank, norms, texture, topDirs, stretches, canStretch, mohr, LAGS };
})();
