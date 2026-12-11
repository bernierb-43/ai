// ---- paint: a value becomes a colour, by one of the lights ---------------------------------------------------
const Paint = (() => {
  const GLASS = 0xff28201b;                               // bare slide (#1b2028): hidden or unchanged cells
  const px = (r, g, b) => (0xff000000 | (b << 16) | (g << 8) | r) >>> 0;
  // st.ref is the size below which 99% of the values lie; at thickness 1 it sits at 1,100 nm, the top of the second order
  // scan resolution: fewer colour tones, as a faster, coarser scan. Plane light keeps the sign and rounds the size up to
  // one of n steps per sign; the optical lights put the retardation at the centre of its bin (bins 2200 / tones nm wide,
  // 3300 / tones for strain light).
  const qT = (t, res) => { if (res === 'full' || !(t > 0)) return t; const n = Number(res) / 2; return Math.ceil(t * n - 1e-9) / n; };
  const qG = (G, res, span) => { if (res === 'full') return G; const w = span / Number(res); return Math.min(span, (Math.floor(G / w) + 0.5) * w); };
  function mapper(S, st, opt = {}) {
    const ref = (opt.ref || st.ref) / S.thick, hidden = opt.clear ? 0 : GLASS, thr = S.hide > 0 ? Num.quant(st.abs, S.hide / 100) : 0;
    const X = Optics.XPL, P = Optics.PPL, GM = Optics.GMAX, light = S.light === 'strain' ? 'xpl' : S.light;
    if (light === 'bits') return v => { const a = v < 0 ? -v : v; if (!(a > thr)) return hidden; const u = bitsOf(v); return px(u >>> 24, (u >>> 16) & 255, (u >>> 8) & 255); };
    const R = S.res || 'full';
    if (light === 'xpl') return v => { const a = v < 0 ? -v : v; if (!(a > thr)) return hidden; let G = qG(1100 * a / ref, R, 2200); if (G > GM) G = GM; G = (G | 0) * 3; return px(X[G], X[G + 1], X[G + 2]); };
    if (light === 'plate') return v => { const a = v < 0 ? -v : v; if (!(a > thr)) return hidden; let G = 550 + 1100 * v / ref; if (G < 0) G = -G; G = qG(G, R, 2200); if (G > GM) G = GM; G = (G | 0) * 3; return px(X[G], X[G + 1], X[G + 2]); };
    const scale = S.scale, top = Math.log1p(st.absmax / (ref * 0.02)) || 1;
    return v => {
      const a = v < 0 ? -v : v; if (!(a > thr)) return hidden;
      let t = scale === 'rank' ? Num.rank(st.abs, a) : scale === 'log' ? Math.log1p(a / (ref * 0.02)) / top : a / ref; if (t > 1) t = 1; t = qT(t, R);
      const i = ((v < 0 ? 511.5 - 511.5 * t : 511.5 + 511.5 * t) + 0.5 | 0) * 3; return px(P[i], P[i + 1], P[i + 2]);
    };
  }
  // strain light. The values lift a flat sheet of unit cells: slope p = grad(u) / a. The sheet's long stretch is
  // sqrt(1 + |p|^2), its short stretch 1. Retardation = 550 nm per unit of stretch difference; slow axis along the slope.
  function strain(S, st) {
    const L = Optics.LIN, T = Optics.GAM, GM = Optics.GMAX, a = st.ref / (S.thick * 6), psi = S.rot * Math.PI / 180, circ = S.circular, R = S.res || 'full';
    return (gx, gy) => {
      const p2 = (gx * gx + gy * gy) / (a * a); let G = qG(550 * (Math.sqrt(1 + p2) - 1), R, 3300); if (!(G < GM)) G = GM; G = (G | 0) * 3;
      let f = 1; if (!circ) { const s = Math.sin(2 * (Math.atan2(gy, gx) - psi)); f = s * s; }
      return px(T[(L[G] * f * 4096) | 0], T[(L[G + 1] * f * 4096) | 0], T[(L[G + 2] * f * 4096) | 0]);
    };
  }
  function retard(S, st, v) { const ref = st.ref / S.thick; return S.light === 'plate' ? Math.abs(550 + 1100 * v / ref) : 1100 * Math.abs(v) / ref; }
  const css = u => 'rgb(' + (u & 255) + ',' + ((u >>> 8) & 255) + ',' + ((u >>> 16) & 255) + ')';
  return { mapper, strain, retard, css, GLASS, qT, qG };
})();

// ---- thin section: one tensor on the stage, one weight per cell ----------------------------------------------
const Section = (() => {
  const M = { l: 58, t: 30, r: 10, b: 12 }, FONT = '11px "IBM Plex Mono", ui-monospace, Menlo, monospace';
  let cv, ctx, ov, octx, dpr = 1, W = 0, H = 0, img = null, img32 = null, cur = null, S = null, hoverCb = null, raf = 0, hov = null, down = null;
  const hooks = { note: null, drawn: null, overlay: null };
  const view = { k: 1, x: 0, y: 0 }, ptrs = new Map();
  const plot = () => ({ x: M.l, y: M.t, w: Math.max(40, W - M.l - M.r), h: Math.max(40, H - M.t - M.b) });
  const one = () => cur && cur.slab.rows === 1;
  const stripH = () => Math.round(Math.min(64, plot().h * 0.28));
  function resize() {
    const r = cv.parentElement.getBoundingClientRect(); dpr = Math.min(2, window.devicePixelRatio || 1); W = Math.max(220, Math.floor(r.width)); H = Math.max(180, Math.floor(r.height));
    for (const c of [cv, ov]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.width = W + 'px'; c.style.height = H + 'px'; }
  }
  function fitK() { const p = plot(), s = cur.slab; return s.rows === 1 ? p.w / s.cols : Math.min(p.w / s.cols, p.h / s.rows); }
  function fit() { if (!cur) return; const p = plot(), s = cur.slab; view.k = fitK(); view.x = -(p.w / view.k - s.cols) / 2; view.y = s.rows === 1 ? 0 : -(p.h / view.k - s.rows) / 2; }
  function set(slab, T, pr, pc, permKey, refit) { const same = cur && cur.T === T && cur.slab.rows === slab.rows && cur.slab.cols === slab.cols; cur = { slab, T, pr, pc, permKey, pyr: null, pyrKey: '' }; if (!same || refit) fit(); }
  const maxLevel = (rows, cols) => { let L = 0, m = Math.max(rows, cols); while (m > 256) { m = Math.ceil(m / 2); L++; } return L; };
  function ensurePyr() {
    const key = S.agg + '|' + cur.permKey; if (cur.pyr && cur.pyrKey === key) return;
    const s = cur.slab, pr = cur.pr, pc = cur.pc, agg = S.agg, pyr = [null], nL = maxLevel(s.rows, s.cols); let rows = s.rows, cols = s.cols, sum = null, cnt = null, prev = null;
    for (let L = 1; L <= nL; L++) {
      const nr = Math.ceil(rows / 2), nc = Math.ceil(cols / 2), out = new Float32Array(nr * nc), ns = agg === 'max' ? null : new Float64Array(nr * nc), ncnt = agg === 'max' ? null : new Float32Array(nr * nc);
      for (let i = 0; i < rows; i++) {
        const oi = (i >> 1) * nc, base = L === 1 ? (pr ? pr[i] : i) * cols : i * cols;
        for (let j = 0; j < cols; j++) {
          const k = oi + (j >> 1);
          if (agg === 'max') { const v = L === 1 ? s.data[base + (pc ? pc[j] : j)] : prev[base + j]; if (Math.abs(v) > Math.abs(out[k])) out[k] = v; }
          else if (L === 1) { const v = s.data[base + (pc ? pc[j] : j)]; ns[k] += agg === 'rms' ? v * v : v; ncnt[k] += 1; }
          else { ns[k] += sum[base + j]; ncnt[k] += cnt[base + j]; }
        }
      }
      if (agg !== 'max') { for (let k = 0; k < out.length; k++) out[k] = agg === 'rms' ? Math.sqrt(ns[k] / ncnt[k]) : ns[k] / ncnt[k]; sum = ns; cnt = ncnt; }
      pyr.push({ data: out, rows: nr, cols: nc }); prev = out; rows = nr; cols = nc;
    }
    cur.pyr = pyr; cur.pyrKey = key;
  }
  function draw() {
    raf = 0; if (!cur || !S) return;
    const s = cur.slab, st = s.st, p = plot(), pw = Math.max(1, Math.round(p.w * dpr)), ph = Math.max(1, Math.round(p.h * dpr)), kd = view.k * dpr, single = s.rows === 1;
    if (!img || img.width !== pw || img.height !== ph) { img = ctx.createImageData(pw, ph); img32 = new Uint32Array(img.data.buffer); }
    const strain = S.light === 'strain', top = maxLevel(s.rows, s.cols);
    // zoomed out: strain light samples cells at least a pixel wide; the other lights use cells of half to one pixel and
    // combine the one or two that each pixel covers along each axis, so that no cell is ever skipped
    let L = kd < 1 ? Math.min(strain ? Math.ceil(Math.log2(1 / kd) - 1e-9) : Math.floor(Math.log2(1 / kd) + 1e-9), top) : 0, lev = null;
    if (L > 0) { ensurePyr(); L = Math.min(L, cur.pyr.length - 1); lev = cur.pyr[L]; }
    const f = 1 << L, lr = lev ? lev.rows : s.rows, lc = lev ? lev.cols : s.cols, src = lev ? lev.data : s.data, pr = lev ? null : cur.pr, pc = lev ? null : cur.pc, pair = kd < 1 && !strain, agg = S.agg;
    const colA = new Int32Array(pw), colB = new Int32Array(pw), rowA = new Int32Array(ph), rowB = new Int32Array(ph), sh = Math.round(stripH() * dpr);
    for (let x = 0; x < pw; x++) {
      const j = Math.floor((view.x + (x + 0.5) / kd) / f);
      if (j < 0 || j >= lc) { colA[x] = -1; continue; }
      if (!pair) { colA[x] = colB[x] = j; continue; }
      colA[x] = clamp(Math.floor((view.x + x / kd) / f), 0, lc - 1); colB[x] = clamp(Math.floor((view.x + (x + 1) / kd) / f - 1e-9), colA[x], lc - 1);
    }
    for (let y = 0; y < ph; y++) {
      if (single) { rowA[y] = rowB[y] = y < sh ? 0 : -1; continue; }
      const i = Math.floor((view.y + (y + 0.5) / kd) / f);
      if (i < 0 || i >= lr) { rowA[y] = -1; continue; }
      if (!pair) { rowA[y] = rowB[y] = i; continue; }
      rowA[y] = clamp(Math.floor((view.y + y / kd) / f), 0, lr - 1); rowB[y] = clamp(Math.floor((view.y + (y + 1) / kd) / f - 1e-9), rowA[y], lr - 1);
    }
    img32.fill(0);
    if (strain) {
      const sf = Paint.strain(S, st), at = (i, j) => { i = i < 0 ? 0 : i >= lr ? lr - 1 : i; j = j < 0 ? 0 : j >= lc ? lc - 1 : j; return src[(pr ? pr[i] : i) * lc + (pc ? pc[j] : j)]; };
      const ux = S.strainAxis !== 'rows', uy = S.strainAxis !== 'cols' && !single;
      for (let y = 0; y < ph; y++) { const i = rowA[y]; if (i < 0) continue; for (let x = 0; x < pw; x++) { const j = colA[x]; if (j < 0) continue; img32[y * pw + x] = sf(ux ? (at(i, j + 1) - at(i, j - 1)) / 2 : 0, uy ? (at(i + 1, j) - at(i - 1, j)) / 2 : 0); } }
    } else {
      const map = Paint.mapper(S, st);
      const mix = (a, b) => (agg === 'max' ? (Math.abs(b) > Math.abs(a) ? b : a) : agg === 'rms' ? Math.sqrt((a * a + b * b) / 2) : (a + b) / 2);
      for (let y = 0; y < ph; y++) {
        const ia = rowA[y]; if (ia < 0) continue; const ib = rowB[y];
        if (y > 0 && rowA[y - 1] === ia && rowB[y - 1] === ib) { img32.copyWithin(y * pw, (y - 1) * pw, y * pw); continue; }
        const ba = (pr ? pr[ia] : ia) * lc, bb = (pr ? pr[ib] : ib) * lc; let la = -2, lb = -2, c = 0;
        for (let x = 0; x < pw; x++) {
          const ja = colA[x]; if (ja < 0) continue; const jb = colB[x];
          if (ja !== la || jb !== lb) {
            const ca = pc ? pc[ja] : ja; let v = src[ba + ca];
            if (jb !== ja) v = mix(v, src[ba + (pc ? pc[jb] : jb)]);
            if (ib !== ia) { let w = src[bb + ca]; if (jb !== ja) w = mix(w, src[bb + (pc ? pc[jb] : jb)]); v = mix(v, w); }
            c = map(v); la = ja; lb = jb;
          }
          img32[y * pw + x] = c;
        }
      }
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height); ctx.putImageData(img, Math.round(p.x * dpr), Math.round(p.y * dpr));
    furniture(p); extras(p);
    if (hooks.drawn) hooks.drawn();
  }
  // what sits on the glass: the aperture, the scale bar and the viewer's notes. They are drawn into the picture, so a
  // saved PNG or PDF carries them.
  const aperture = p => ({ cx: p.x + p.w / 2, cy: p.y + p.h / 2, r: Math.min(p.w, p.h) / 2 - 6 });
  function extras(p) {
    const s = cur.slab, k = view.k, X = j => p.x + (j - view.x) * k, Y = i => p.y + (i - view.y) * k, circ = S.aperture === 'circle' && s.rows > 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.font = FONT;
    if (circ) {
      const a = aperture(p); ctx.save(); ctx.beginPath(); ctx.rect(p.x - 1, p.y - 1, p.w + 2, p.h + 2); ctx.arc(a.cx, a.cy, a.r, 0, Math.PI * 2, true); ctx.fillStyle = '#0B0A0C'; ctx.fill('evenodd');
      const g = ctx.createRadialGradient(a.cx, a.cy, a.r * 0.82, a.cx, a.cy, a.r); g.addColorStop(0, 'rgba(0,0,0,0)'); g.addColorStop(1, 'rgba(0,0,0,0.55)'); ctx.beginPath(); ctx.arc(a.cx, a.cy, a.r, 0, Math.PI * 2); ctx.fillStyle = g; ctx.fill();
      ctx.strokeStyle = 'rgba(233,228,216,0.22)'; ctx.lineWidth = 1.5; ctx.stroke(); ctx.lineWidth = 1; ctx.restore();
    }
    if (S.scalebar && s.rows > 1) {
      const fc = s.red ? s.red.fc : 1, want = 110 / k * fc, n = niceStep(want, 1), len = n / fc * k;
      if (len >= 12 && len <= p.w * 0.6) {
        const a = circ ? aperture(p) : null, x0 = circ ? a.cx - len / 2 : p.x + 14, y0 = circ ? a.cy + a.r - 22 : p.y + p.h - 16;
        ctx.fillStyle = 'rgba(0,0,0,0.55)'; ctx.fillRect(x0 - 6, y0 - 15, Math.max(len, 70) + 12, 24);
        ctx.fillStyle = '#F1ECF2'; ctx.fillRect(Math.round(x0), Math.round(y0), Math.round(len), 3);
        ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText(fmtInt(n) + (n === 1 ? ' cell' : ' cells'), x0, y0 - 2);
      }
    }
    if (hooks.overlay) { ctx.save(); ctx.beginPath(); if (circ) { const a = aperture(p); ctx.arc(a.cx, a.cy, a.r, 0, Math.PI * 2); } else ctx.rect(p.x, p.y, p.w, p.h); ctx.clip(); hooks.overlay(ctx, p, view, cur); ctx.restore(); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); }
    const notes = (S.notes || []).filter(q => q.key === noteKey());
    notes.forEach((q, n) => {
      const x = X(q.j + 0.5), y = Y(q.i + 0.5); if (x < p.x || y < p.y || x > p.x + p.w || y > p.y + p.h) return;
      ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI * 2); ctx.fillStyle = '#944284'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke(); ctx.lineWidth = 1;
      ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.font = '600 11px "IBM Plex Sans", system-ui, sans-serif'; ctx.fillText(String(n + 1), x, y + 0.5);
      if (q.text) { ctx.font = '12px "IBM Plex Sans", system-ui, sans-serif'; const w = ctx.measureText(q.text).width + 14, lx = Math.min(x + 14, p.x + p.w - w - 4); ctx.fillStyle = 'rgba(20,17,22,0.86)'; ctx.fillRect(lx, y - 11, w, 22); ctx.fillStyle = '#F1ECF2'; ctx.textAlign = 'left'; ctx.fillText(q.text, lx + 7, y + 0.5); }
      ctx.font = FONT;
    });
  }
  const noteKey = () => cur ? cur.T.name + '|' + (cur.slab.simOf || 'w') + '|' + (cur.pr ? 'r' : '') + (cur.pc ? 'c' : '') : '';
  function furniture(p) {
    const s = cur.slab, T = cur.T, k = view.k, single = s.rows === 1, fr = s.red ? s.red.fr : 1, fc = s.red ? s.red.fc : 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.font = FONT; ctx.lineWidth = 1;
    const X = j => p.x + (j - view.x) * k, Y = i => p.y + (i - view.y) * k;
    const j0 = Math.max(0, Math.floor(view.x)), j1 = Math.min(s.cols, Math.ceil(view.x + p.w / k)), i0 = single ? 0 : Math.max(0, Math.floor(view.y)), i1 = single ? 1 : Math.min(s.rows, Math.ceil(view.y + p.h / k));
    ctx.save(); ctx.beginPath(); ctx.rect(p.x, p.y, p.w, p.h); ctx.clip();
    const guide = (ax, isCol) => {                         // block guides: heads, and the query | key | value parts
      if (!S.guides || !ax || s.red || (isCol ? cur.pc : cur.pr)) return;
      for (const [size, alpha] of [[ax.group, 0.16], [ax.part, 0.5]]) {
        if (!size || size * k < 5) continue; ctx.strokeStyle = 'rgba(233,228,216,' + alpha + ')'; ctx.beginPath();
        const a = isCol ? j0 : i0, b = isCol ? j1 : i1;
        for (let q = Math.ceil(a / size) * size; q <= b; q += size) { if (q === 0) continue; if (isCol) { const x = Math.round(X(q)) + 0.5; ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); } else { const y = Math.round(Y(q)) + 0.5; ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); } }
        ctx.stroke();
      }
      if (ax.parts && isCol && ax.part * k > 60) { ctx.fillStyle = 'rgba(233,228,216,0.85)'; ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ax.parts.forEach((nm, q) => ctx.fillText(nm, X((q + 0.5) * ax.part), p.y + 4)); }
    };
    guide(T.axisC, true); if (!single) guide(T.axisR, false);
    if (k >= 9 && !single) {                               // the lattice itself
      ctx.strokeStyle = 'rgba(0,0,0,0.35)'; ctx.beginPath();
      for (let j = j0; j <= j1; j++) { const x = Math.round(X(j)) + 0.5; ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); }
      for (let i = i0; i <= i1; i++) { const y = Math.round(Y(i)) + 0.5; ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); }
      ctx.stroke();
    }
    if (k >= 56 && !single) {                              // at the highest power each cell shows its number
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; const map = Paint.mapper(S, s.st);
      for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) {
        const v = s.data[(cur.pr ? cur.pr[i] : i) * s.cols + (cur.pc ? cur.pc[j] : j)], c = S.light === 'strain' ? 0 : map(v), lum = 0.299 * (c & 255) + 0.587 * ((c >>> 8) & 255) + 0.114 * ((c >>> 16) & 255);
        ctx.fillStyle = lum > 140 ? 'rgba(0,0,0,0.85)' : 'rgba(255,255,255,0.9)'; ctx.fillText(S.light === 'bits' ? hexBits(bitsOf(v)).slice(2) : fmtNum(v, 3), X(j + 0.5), Y(i + 0.5));
      }
    }
    ctx.restore();
    if (single) profile(p, j0, j1, X);
    // rulers
    ctx.fillStyle = '#9c988d'; ctx.strokeStyle = '#4a4f57'; ctx.textBaseline = 'middle'; ctx.textAlign = 'right';
    if (!single) { const st = Math.max(1, Math.round(niceStep((i1 - i0) * fr, Math.min(p.h, (i1 - i0) * k) / 44) / fr)); for (let i = Math.ceil(i0 / st) * st; i < i1; i += st) { const y = Y(i + 0.5); if (y < p.y || y > p.y + p.h) continue; ctx.fillText(String(Math.round(i * fr)), p.x - 7, y); ctx.beginPath(); ctx.moveTo(p.x - 4, Math.round(y) + 0.5); ctx.lineTo(p.x, Math.round(y) + 0.5); ctx.stroke(); } }
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    const sc = Math.max(1, Math.round(niceStep((j1 - j0) * fc, Math.min(p.w, (j1 - j0) * k) / 64) / fc));
    for (let j = Math.ceil(j0 / sc) * sc; j < j1; j += sc) { const x = X(j + 0.5); if (x < p.x || x > p.x + p.w) continue; ctx.fillText(String(Math.round(j * fc)), x, p.y - 6); ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, p.y - 4); ctx.lineTo(Math.round(x) + 0.5, p.y); ctx.stroke(); }
    ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillStyle = '#6f6c64';
    const an = (ax, d) => (ax && ax.name ? ax.name : d) + (s.red ? ' (blocks)' : '');
    ctx.fillText((single ? '' : '↓ ' + an(T.axisR, 'axis 0') + (cur.pr ? ', reordered' : '') + '   ') + '→ ' + an(T.axisC, single ? 'index' : 'axis 1') + (cur.pc ? ', reordered' : ''), 4, 3);
    if (view.k * dpr < 1 && W > 620) { ctx.textAlign = 'right'; ctx.fillText('1 pixel covers ' + fmtNum(1 / (view.k * dpr), 2) + ' × ' + fmtNum(1 / (view.k * dpr), 2) + ' cells: ' + (S.light === 'strain' ? 'sampled' : S.agg === 'max' ? 'the strongest shows' : 'their ' + S.agg + ' shows'), W - M.r, 3); }
  }
  function profile(p, j0, j1, X) {                         // a vector: strip above, the same numbers as a log below
    const s = cur.slab, st = s.st, top = p.y + stripH() + 14, bot = p.y + p.h - 4, k = view.k, lo = Math.min(0, st.min), hi = Math.max(0, st.max), span = hi - lo || 1, Yv = v => bot - (v - lo) / span * (bot - top);
    ctx.strokeStyle = '#2d3239'; ctx.beginPath(); ctx.moveTo(p.x, Math.round(Yv(0)) + 0.5); ctx.lineTo(p.x + p.w, Math.round(Yv(0)) + 0.5); ctx.stroke();
    ctx.fillStyle = '#9c988d'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText(fmtNum(hi, 3), p.x - 7, top); ctx.fillText(fmtNum(lo, 3), p.x - 7, bot); if (lo < 0 && hi > 0) ctx.fillText('0', p.x - 7, Yv(0));
    ctx.save(); ctx.beginPath(); ctx.rect(p.x, top - 2, p.w, bot - top + 4); ctx.clip(); ctx.strokeStyle = k >= 1 ? '#e9e4d8' : 'rgba(233,228,216,0.6)'; ctx.lineWidth = 1; ctx.beginPath();
    if (k >= 1) { for (let j = j0; j < j1; j++) { const v = s.data[cur.pc ? cur.pc[j] : j], x = X(j + 0.5); if (j === j0) ctx.moveTo(x, Yv(v)); else ctx.lineTo(x, Yv(v)); } }
    else { for (let x = 0; x < p.w; x++) { const a = Math.max(0, Math.floor(view.x + x / k)), b = Math.min(s.cols, Math.ceil(view.x + (x + 1) / k)); if (b <= a) continue; let mn = Infinity, mx = -Infinity; for (let j = a; j < b; j++) { const v = s.data[cur.pc ? cur.pc[j] : j]; if (v < mn) mn = v; if (v > mx) mx = v; } ctx.moveTo(p.x + x + 0.5, Yv(mn)); ctx.lineTo(p.x + x + 0.5, Yv(mx) - 0.5); } }
    ctx.stroke(); ctx.restore();
  }
  function request() { if (!raf) raf = requestAnimationFrame(draw); }
  function zoomAt(fac, mx, my) {
    if (!cur) return; const k0 = view.k, k1 = clamp(k0 * fac, fitK() * 0.5, 160), cx = view.x + mx / k0, cy = view.y + my / k0;
    view.k = k1; view.x = cx - mx / k1; if (!one()) view.y = cy - my / k1; request();
  }
  function cellAt(e) {
    if (!cur) return null; const r = cv.getBoundingClientRect(), p = plot(), mx = e.clientX - r.left - p.x, my = e.clientY - r.top - p.y, s = cur.slab;
    if (mx < 0 || my < 0 || mx > p.w || my > p.h) return null;
    const j = Math.floor(view.x + mx / view.k), i = one() ? 0 : Math.floor(view.y + my / view.k);
    if (j < 0 || j >= s.cols || i < 0 || i >= s.rows) return null;
    const oi = cur.pr ? cur.pr[i] : i, oj = cur.pc ? cur.pc[j] : j;
    return { i, j, oi, oj, v: s.data[oi * s.cols + oj], mx: mx + p.x, my: my + p.y };
  }
  function cross(c) {
    octx.setTransform(dpr, 0, 0, dpr, 0, 0); octx.clearRect(0, 0, W, H); if (!c) return; const p = plot();
    octx.strokeStyle = 'rgba(233,228,216,0.55)'; octx.lineWidth = 1; octx.beginPath(); octx.moveTo(Math.round(c.mx) + 0.5, p.y); octx.lineTo(Math.round(c.mx) + 0.5, p.y + p.h); if (!one()) { octx.moveTo(p.x, Math.round(c.my) + 0.5); octx.lineTo(p.x + p.w, Math.round(c.my) + 0.5); } octx.stroke();
  }
  function init(canvas, overlay, state, onHover) {
    cv = canvas; ctx = cv.getContext('2d', { willReadFrequently: false }); ov = overlay; octx = ov.getContext('2d'); S = state; hoverCb = onHover; resize();
    cv.addEventListener('wheel', e => { e.preventDefault(); const r = cv.getBoundingClientRect(), p = plot(); zoomAt(Math.exp(-e.deltaY * 0.0016), e.clientX - r.left - p.x, e.clientY - r.top - p.y); }, { passive: false });
    cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY }); down = { x: e.clientX, y: e.clientY }; });
    cv.addEventListener('pointermove', e => {
      const q = ptrs.get(e.pointerId);
      if (q && cur) {
        if (ptrs.size === 1) { view.x -= (e.clientX - q.x) / view.k; if (!one()) view.y -= (e.clientY - q.y) / view.k; request(); }
        else if (ptrs.size === 2) { const o = Array.from(ptrs.entries()).find(a => a[0] !== e.pointerId)[1], d0 = Math.hypot(q.x - o.x, q.y - o.y), d1 = Math.hypot(e.clientX - o.x, e.clientY - o.y), r = cv.getBoundingClientRect(), p = plot(); if (d0 > 0) zoomAt(d1 / d0, (e.clientX + o.x) / 2 - r.left - p.x, (e.clientY + o.y) / 2 - r.top - p.y); }
        q.x = e.clientX; q.y = e.clientY;
      }
      hov = cellAt(e); cross(hov); if (hoverCb) hoverCb(hov);
    });
    const up = e => { ptrs.delete(e.pointerId); if (down && S.noting && hooks.note && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 4) { const c = cellAt(e); if (c) hooks.note(c, noteKey()); } down = null; };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    cv.addEventListener('pointerleave', () => { hov = null; cross(null); if (hoverCb) hoverCb(null); });
    cv.addEventListener('dblclick', e => { const r = cv.getBoundingClientRect(), p = plot(); zoomAt(2, e.clientX - r.left - p.x, e.clientY - r.top - p.y); });
  }
  const zoom = fac => { const p = plot(); zoomAt(fac, p.w / 2, p.h / 2); };
  function unit() { if (!cur) return; const p = plot(), cx = view.x + p.w / view.k / 2, cy = view.y + p.h / view.k / 2; view.k = 1; view.x = cx - p.w / 2; if (!one()) view.y = cy - p.h / 2; request(); }
  function look(k, col, row) { const p = plot(); view.k = k; view.x = col - p.w / k / 2; if (!one()) view.y = row - p.h / k / 2; request(); }
  const plotBox = () => plot();
  return { init, resize, set, fit, request, draw, zoom, unit, look, view, hooks, noteKey, plotBox, fitK: () => (cur ? fitK() : 1), canvas: () => cv, current: () => cur };
})();
