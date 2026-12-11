// ---- shared canvas helpers ---------------------------------------------------------------------------------
const Cv = (() => {
  const MONO = '"IBM Plex Mono", ui-monospace, Menlo, monospace';
  function fitTo(cv, w, h) {
    const dpr = Math.min(2, window.devicePixelRatio || 1), r = cv.parentElement.getBoundingClientRect(), W = Math.max(200, Math.floor(w || r.width)), H = Math.max(h ? 40 : 160, Math.floor(h || r.height));
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.width = W + 'px'; cv.style.height = H + 'px';
    const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H); ctx.font = '11px ' + MONO;
    return { ctx, W, H, dpr };
  }
  function raster(data, rows, cols, map) {              // a small canvas holding one cell per pixel
    const c = document.createElement('canvas'); c.width = cols; c.height = rows;
    const g = c.getContext('2d'), im = g.createImageData(cols, rows), u = new Uint32Array(im.data.buffer);
    for (let i = 0; i < u.length; i++) u[i] = map(data[i]);
    g.putImageData(im, 0, 0); return c;
  }
  function reduce(s, cap) {                             // strongest value per block, down to at most cap x cap
    if (s.rows <= cap && s.cols <= cap) return { data: s.data, rows: s.rows, cols: s.cols };
    const th = Math.min(cap, s.rows), tw = Math.min(cap, s.cols), out = new Float32Array(th * tw);
    for (let i = 0; i < s.rows; i++) { const ti = Math.min(th - 1, Math.floor(i * th / s.rows)) * tw, b = i * s.cols; for (let j = 0; j < s.cols; j++) { const v = s.data[b + j], k = ti + Math.min(tw - 1, Math.floor(j * tw / s.cols)); if (Math.abs(v) > Math.abs(out[k])) out[k] = v; } }
    return { data: out, rows: th, cols: tw };
  }
  function note(cv, text) { const { ctx, W, H } = fitTo(cv); ctx.fillStyle = '#9c988d'; ctx.font = '13px "IBM Plex Sans", system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; const words = text.split(' '), lines = ['']; for (const w of words) { if (ctx.measureText(lines[lines.length - 1] + ' ' + w).width > Math.min(560, W - 40)) lines.push(w); else lines[lines.length - 1] += (lines[lines.length - 1] ? ' ' : '') + w; } lines.forEach((l, i) => ctx.fillText(l, W / 2, H / 2 + (i - (lines.length - 1) / 2) * 20)); }
  const SERIES = ['#3987E5', '#D95926', '#18A999', '#B76CD9', '#d28e05', '#e24d8b'];   // fixed order, never cycled past six
  return { fitTo, raster, reduce, note, MONO, SERIES };
})();

// ---- core: every tensor that touches the shared hidden axis, stacked by depth, with a log beside it ----------
const Core = (() => {
  let geo = null;
  async function draw(cv, S, sp, onHover, onPick) {
    const f = S.field === 'A' ? 'A' : 'D', tr = await Store.tracks(sp, f, S.stage).catch(() => null);
    if (!tr) { geo = null; return Cv.note(cv, sp.kind === 'file' && !sp.surveyed ? 'The core is drawn once the file has been logged. Logging reads every tensor once.' : 'No tensor in this specimen shares a hidden axis, so there is no core to draw.'); }
    const { ctx, W, H } = Cv.fitTo(cv), { n, d, data, meta } = tr, z = new Float32Array(n * d), tmp = new Float32Array(d);
    for (let t = 0; t < n; t++) {                           // each track in units of its own spread: (x - median) / (1.4826 x median deviation)
      tmp.set(data.subarray(t * d, (t + 1) * d)); tmp.sort(); const med = tmp[d >> 1];
      for (let j = 0; j < d; j++) tmp[j] = Math.abs(data[t * d + j] - med); tmp.sort(); const mad = 1.4826 * tmp[d >> 1] || 1;
      for (let j = 0; j < d; j++) z[t * d + j] = (data[t * d + j] - med) / mad;
    }
    const st = Num.stats(z), logW = W > 640 ? 176 : 0, x0 = 64, y0 = 30, w = W - x0 - logW - 14, h = H - y0 - 14, tw = Math.min(d, Math.max(8, Math.floor(w)));
    let zr = z; if (tw < d) { zr = new Float32Array(n * tw); for (let t = 0; t < n; t++) for (let j = 0; j < d; j++) { const k = t * tw + Math.min(tw - 1, Math.floor(j * tw / d)), v = z[t * d + j]; if (Math.abs(v) > Math.abs(zr[k])) zr[k] = v; } }   // narrower than one pixel per dim: the strongest of each group shows
    const img = Cv.raster(zr, n, tw, Paint.mapper(S, st, { ref: 6 }));
    ctx.imageSmoothingEnabled = false; ctx.drawImage(img, x0, y0, w, h);
    ctx.fillStyle = '#9c988d'; ctx.strokeStyle = '#4a4f57'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    const stp = niceStep(d, w / 60); for (let j = 0; j < d; j += stp) { const x = x0 + (j + 0.5) / d * w; ctx.fillText(String(j), x, y0 - 6); ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, y0 - 4); ctx.lineTo(Math.round(x) + 0.5, y0); ctx.stroke(); }
    ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillStyle = '#6f6c64'; ctx.fillText('↓ depth (layer)   → hidden dim   each row in units of its own spread', 4, 3);
    const groups = []; meta.forEach((m, t) => { const key = m.layer === null || m.layer === undefined ? m.tensor : 'L' + m.layer, g = groups[groups.length - 1]; if (g && g.key === key) g.b = t + 1; else groups.push({ key, a: t, b: t + 1, layer: m.layer }); });
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; const layerY = new Map(); let lastY = -99;
    for (const g of groups) {
      const ya = y0 + g.a / n * h, yb = y0 + g.b / n * h, ym = (ya + yb) / 2; if (g.layer !== null && g.layer !== undefined) layerY.set(g.layer, ym);
      ctx.strokeStyle = 'rgba(233,228,216,0.22)'; ctx.beginPath(); ctx.moveTo(x0 - 4, Math.round(ya) + 0.5); ctx.lineTo(x0 + w, Math.round(ya) + 0.5); ctx.stroke();
      if (ym - lastY >= 12) { ctx.fillStyle = '#9c988d'; ctx.fillText(g.key.length > 8 ? g.key.split('.')[0] : g.key, x0 - 7, ym); lastY = ym; }
    }
    geo = { x0, y0, w, h, n, d, meta, data, z };
    if (logW) log(ctx, S, sp, x0 + w + 26, y0, logW - 30, h, layerY);
    cv.onmousemove = e => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; if (!geo || x < geo.x0 || y < geo.y0 || x >= geo.x0 + geo.w || y >= geo.y0 + geo.h) return onHover(null); const j = Math.floor((x - geo.x0) / geo.w * geo.d), t = Math.floor((y - geo.y0) / geo.h * geo.n); onHover({ m: geo.meta[t], j, v: geo.data[t * geo.d + j], z: geo.z[t * geo.d + j] }); };
    cv.onmouseleave = () => onHover(null);
    cv.onclick = e => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; if (geo && x >= geo.x0 && y >= geo.y0 && x < geo.x0 + geo.w && y < geo.y0 + geo.h) onPick(geo.meta[Math.floor((y - geo.y0) / geo.h * geo.n)].tensor); };
  }
  const LOGS = { move: ['weights moved, % of their length', T => (T.move[T.sp.kind === 'file' ? 'B' : null] || {}).rel], sd: ['spread of the weights', T => T.stats && T.stats.sd], s1: ['largest stretch', T => T.s1], srank: ['stable rank', T => T.srank] };
  function log(ctx, S, sp, x, y, w, h, layerY) {
    const q = LOGS[S.coreLog] ? S.coreLog : 'sd', get = q === 'move' ? T => { const m = T.move[sp.kind === 'file' ? 'B' : S.stage]; return m ? 100 * m.rel : undefined; } : LOGS[q][1];
    const fams = Array.from(sp.families).filter(([, v]) => v[0].rows > 1 && v.length > 1).slice(0, 6), series = fams.map(([name, v]) => ({ name, pts: v.map(T => [T.layer, get(T)]).filter(p => isFinite(p[1])) })).filter(s => s.pts.length);
    ctx.fillStyle = '#9c988d'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText(q === 'move' ? LOGS.move[0] : LOGS[q][0], x, y - 6);
    if (!series.length) { ctx.textBaseline = 'top'; ctx.fillText('not available here', x, y + 4); return; }
    const all = series.flatMap(s => s.pts.map(p => p[1])), hi = Math.max(...all), lo = Math.min(0, ...all), layers = Array.from(new Set(series.flatMap(s => s.pts.map(p => p[0])))).sort((a, b) => a - b);
    const Yl = l => layerY.has(l) ? layerY.get(l) : y + (layers.indexOf(l) + 0.5) / layers.length * h, Xv = v => x + (v - lo) / ((hi - lo) || 1) * w;
    ctx.strokeStyle = '#2d3239'; ctx.beginPath(); for (const t of [0, 0.5, 1]) { const xx = Math.round(x + t * w) + 0.5; ctx.moveTo(xx, y); ctx.lineTo(xx, y + h); } ctx.stroke();
    ctx.textBaseline = 'top'; ctx.textAlign = 'center'; ctx.fillStyle = '#6f6c64'; ctx.fillText(fmtNum(lo, 2), x, y + h + 1); ctx.fillText(fmtNum(hi, 3), x + w, y + h + 1);
    series.forEach((s, i) => {
      ctx.strokeStyle = Cv.SERIES[i]; ctx.fillStyle = Cv.SERIES[i]; ctx.lineWidth = 2; ctx.beginPath(); s.pts.forEach((p, k) => { const xx = Xv(p[1]), yy = Yl(p[0]); if (k) ctx.lineTo(xx, yy); else ctx.moveTo(xx, yy); }); ctx.stroke();
      for (const p of s.pts) { ctx.beginPath(); ctx.arc(Xv(p[1]), Yl(p[0]), 2.5, 0, 6.3); ctx.fill(); }
    });
    const lh = series.length * 14 + 8, ly = y + h - lh - 4; ctx.fillStyle = 'rgba(13,15,18,0.86)'; ctx.fillRect(x + 2, ly, w - 4, lh);
    series.forEach((s, i) => { ctx.fillStyle = Cv.SERIES[i]; ctx.fillRect(x + 8, ly + 6 + i * 14 + 4, 10, 3); ctx.fillStyle = '#e9e4d8'; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText(s.name.replace(/^.*\*\./, '').replace(/\.weight$/, ''), x + 23, ly + 6 + i * 14); });
    ctx.lineWidth = 1;
  }
  return { draw, LOGS };
})();

// ---- block: the same matrix through every layer, stacked; hidden cells are clear so the stack can be seen through
const Block = (() => {
  async function draw(cv, S, sp, famName, busy) {
    const fam = sp.families.get(famName), f = S.field;
    if (!fam) return Cv.note(cv, 'Choose a matrix that repeats through the layers.');
    const list = fam.filter(T => Store.avail(T, f, S.stage));
    if (!list.length) return Cv.note(cv, 'This state is not carried for this family in the sample set. Try the change after 100 steps, or open the full weight file.');
    const slices = [];
    for (let i = 0; i < list.length; i++) { busy('reading layer ' + (i + 1) + ' of ' + list.length); const s = await Store.field(list[i], f, S.stage), r = Cv.reduce(s, 384); slices.push({ T: list[i], s, r }); }
    busy(null);
    const refs = slices.map(x => x.s.st.ref).sort((a, b) => a - b), ref = refs[refs.length >> 1], { ctx, W, H, dpr } = Cv.fitTo(cv);
    const az = S.blockAz * Math.PI / 180, tl = S.blockTilt * Math.PI / 180, n = slices.length, tr = slices[0].r.rows, tc = slices[0].r.cols, asp = tr / tc;
    const ex = [Math.cos(az), Math.sin(az) * Math.sin(tl)], ey = [-Math.sin(az) * asp, Math.cos(az) * Math.sin(tl) * asp];
    const cx = [0, ex[0], ey[0], ex[0] + ey[0]], cy = [0, ex[1], ey[1], ex[1] + ey[1]], bw = Math.max(...cx) - Math.min(...cx), bh = Math.max(...cy) - Math.min(...cy);
    const gapMax = (H - 70) / Math.max(1, n - 1), a = Math.min((W - 110) / bw, (H - 70) / (bh + 0.02)) * (n > 1 ? 0.62 : 0.95), gap = n > 1 ? Math.min(gapMax, (H - 60 - a * bh) / (n - 1)) * S.blockGap : 0;
    const total = a * bh + gap * (n - 1), ox = (W - a * bw) / 2 - a * Math.min(...cx) + 16, oy = (H - total) / 2 - a * Math.min(...cy);
    ctx.imageSmoothingEnabled = a / tc < 1;
    for (let l = n - 1; l >= 0; l--) {
      const sl = slices[l], img = Cv.raster(sl.r.data, sl.r.rows, sl.r.cols, Paint.mapper(S, sl.s.st, { ref, clear: true })), y = oy + l * gap;
      ctx.setTransform(dpr * a * ex[0] / tc, dpr * a * ex[1] / tc, dpr * a * ey[0] / tr, dpr * a * ey[1] / tr, dpr * ox, dpr * y); ctx.drawImage(img, 0, 0);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.strokeStyle = 'rgba(233,228,216,0.28)'; ctx.beginPath();
      const P = (u, v) => [ox + a * (u * ex[0] + v * ey[0]), y + a * (u * ex[1] + v * ey[1])], c = [P(0, 0), P(1, 0), P(1, 1), P(0, 1)];
      ctx.moveTo(c[0][0], c[0][1]); for (const q of [c[1], c[2], c[3], c[0]]) ctx.lineTo(q[0], q[1]); ctx.stroke();
      const left = c.reduce((m, q) => (q[0] < m[0] ? q : m), c[0]); ctx.fillStyle = '#9c988d'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText(sl.T.layer === null || sl.T.layer === undefined ? '' : 'L' + sl.T.layer, left[0] - 8, left[1]);
    }
    ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillStyle = '#6f6c64'; ctx.fillText(famName.replace('*.', '') + '  ' + slices[0].T.rows + ' × ' + slices[0].T.cols + '  ' + n + ' layers, top = first' + (slices[0].r.rows < slices[0].s.rows ? '  (each slice reduced to ' + tr + ' × ' + tc + ')' : ''), 4, 3);
  }
  return { draw };
})();

// ---- atlas: every tensor of the specimen as a tile, families across, layers down ----------------------------
const Atlas = (() => {
  let tiles = [];
  async function draw(cv, S, sp, onHover, onPick) {
    const f = S.field === 'B' ? 'D' : S.field, TS = 44, G = 6, fams = Array.from(sp.families.keys()), layers = Array.from(new Set(sp.tensors.filter(T => T.layer !== null && T.layer !== undefined && T.phase !== 'prepared').map(T => T.layer))).sort((a, b) => a - b);
    const loose = sp.tensors.filter(T => !(T.layer !== null && T.layer !== undefined && sp.families.has(T.family) && T.phase !== 'prepared')), avail = cv.parentElement.getBoundingClientRect().width - 8;
    const perRow = Math.max(4, Math.floor((avail - 20) / (TS + G))), looseRows = Math.ceil(loose.length / perRow), headH = fams.length ? 108 : 0, topH = 26 + looseRows * (TS + G) + 8;
    const Wc = Math.max(avail, 60 + fams.length * (TS + G) + 10), Hc = topH + headH + layers.length * (TS + G) + 16, { ctx } = Cv.fitTo(cv, Wc, Hc);
    tiles = []; ctx.fillStyle = '#6f6c64'; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText(loose.length ? 'tables, final rescaling and prepared sections' : '', 10, 6);
    loose.forEach((T, i) => tiles.push({ T, x: 10 + (i % perRow) * (TS + G), y: 24 + Math.floor(i / perRow) * (TS + G) }));
    const gy = topH + headH; ctx.save(); ctx.fillStyle = '#9c988d';
    fams.forEach((nm, c) => { ctx.save(); ctx.translate(60 + c * (TS + G) + TS / 2 + 4, gy - 8); ctx.rotate(-Math.PI / 3); ctx.fillText(nm.replace(/^.*\*\./, '').replace(/\.weight$/, '.w').replace(/\.bias$/, '.b'), 0, 0); ctx.restore(); });
    ctx.restore(); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#9c988d';
    layers.forEach((l, r) => ctx.fillText('L' + l, 50, gy + r * (TS + G) + TS / 2));
    for (const [nm, list] of sp.families) for (const T of list) tiles.push({ T, x: 60 + fams.indexOf(nm) * (TS + G), y: gy + layers.indexOf(T.layer) * (TS + G) });
    for (const t of tiles) {
      const th = await Store.thumb(t.T, f, S.stage).catch(() => null);
      if (!th) { ctx.strokeStyle = '#2d3239'; ctx.setLineDash([3, 3]); ctx.strokeRect(t.x + 0.5, t.y + 0.5, TS - 1, TS - 1); ctx.setLineDash([]); continue; }
      const st = Num.stats(th.data); st.ref = Num.quant(st.abs, 0.99) || st.absmax || 1; ctx.imageSmoothingEnabled = false;
      ctx.drawImage(Cv.raster(th.data, th.th, th.tw, Paint.mapper(S, st)), t.x, t.y, TS, TS);
      if (t.T === S.tensor) { ctx.strokeStyle = '#d86a9a'; ctx.lineWidth = 2; ctx.strokeRect(t.x - 1, t.y - 1, TS + 2, TS + 2); ctx.lineWidth = 1; }
    }
    const at = e => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; return tiles.find(t => x >= t.x && x < t.x + TS && y >= t.y && y < t.y + TS); };
    cv.onmousemove = e => { const t = at(e); cv.style.cursor = t ? 'pointer' : 'default'; onHover(t ? t.T : null); };
    cv.onmouseleave = () => onHover(null); cv.onclick = e => { const t = at(e); if (t) onPick(t.T.name); };
  }
  return { draw };
})();

// ---- fabric: a matrix as a finite strain. Rows are material lines; C = W'W is the right Cauchy-Green tensor ---
const Fabric = (() => {
  let pts = null;
  function compute(s, S) {
    const { rows, cols } = s; let X = s.data;
    if (S.fabCentre && rows * cols <= 3e7) { X = new Float32Array(s.data); const mu = new Float64Array(cols); for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) mu[j] += X[i * cols + j]; for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) X[i * cols + j] -= mu[j] / rows; }
    const px = new Float64Array(rows), py = new Float64Array(rows); let names;
    if (S.fabPlane === 'pc' && cols >= 2) { const td = Num.topDirs(X, rows, cols, 2, 30); px.set(td.U[0]); py.set(td.U[1]); names = ['direction 1', 'direction 2']; }
    else { const a = clamp(S.fabA | 0, 0, cols - 1), b = clamp(S.fabB | 0, 0, cols - 1); for (let i = 0; i < rows; i++) { px[i] = X[i * cols + a]; py[i] = X[i * cols + b]; } names = ['axis ' + a, 'axis ' + b]; }
    let caa = 0, cbb = 0, cab = 0; for (let i = 0; i < rows; i++) { caa += px[i] * px[i]; cbb += py[i] * py[i]; cab += px[i] * py[i]; }
    const m = Num.mohr(caa, cbb, cab), bins = new Float64Array(18); let tot = 0;
    for (let i = 0; i < rows; i++) { const w = px[i] * px[i] + py[i] * py[i]; if (!(w > 0)) continue; let a = Math.atan2(py[i], px[i]); if (a < 0) a += Math.PI; bins[Math.min(17, Math.floor(a / Math.PI * 18))] += w; tot += w; }
    return { px, py, names, caa, cbb, cab, m, bins, tot, rows };
  }
  async function draw(cv, S, T, slab, spec, specD, onHover) {
    if (slab.rows < 2 || slab.cols < 2) return Cv.note(cv, 'The fabric view needs a matrix. This tensor is a single row of numbers.');
    const c = compute(slab, S), { ctx, W, H } = Cv.fitTo(cv), pad = 14, pw = (W - pad * 3) / 2, ph = (H - pad * 3) / 2, box = (i, j) => ({ x: pad + i * (pw + pad), y: pad + j * (ph + pad), w: pw, h: ph });
    const title = (b, t) => { ctx.fillStyle = '#9c988d'; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText(t, b.x, b.y); }, frame = b => { ctx.strokeStyle = '#2d3239'; ctx.strokeRect(b.x + 0.5, b.y + 16.5, b.w - 1, b.h - 17); };
    // (a) the rows as points in the section plane, with the ellipse that the unit circle becomes
    const A = box(0, 0); title(A, 'rows as points: ' + c.names[0] + ' across, ' + c.names[1] + ' up'); frame(A);
    let ext = 0; for (let i = 0; i < c.rows; i++) ext = Math.max(ext, Math.abs(c.px[i]), Math.abs(c.py[i])); ext = ext || 1;
    const R = Math.min(A.w, A.h - 17) / 2 - 8, ax = A.x + A.w / 2, ay = A.y + 17 + (A.h - 17) / 2, step = Math.max(1, Math.floor(c.rows / 6000));
    ctx.strokeStyle = '#2d3239'; ctx.beginPath(); ctx.moveTo(ax - R, ay + 0.5); ctx.lineTo(ax + R, ay + 0.5); ctx.moveTo(ax + 0.5, ay - R); ctx.lineTo(ax + 0.5, ay + R); ctx.stroke();
    pts = [];
    for (let i = 0; i < c.rows; i += step) { const x = ax + c.px[i] / ext * R, y = ay - c.py[i] / ext * R, col = Optics.SEQ(c.rows > 1 ? i / (c.rows - 1) : 0); ctx.fillStyle = 'rgba(' + col.map(Math.round).join(',') + ',' + (c.rows > 1500 ? 0.55 : 0.95) + ')'; ctx.beginPath(); ctx.arc(x, y, c.rows > 1500 ? 1.3 : 3, 0, 6.3); ctx.fill(); pts.push([x, y, i]); }
    const ra = 2 * Math.sqrt(c.m.l1 / c.rows) / ext * R, rb = 2 * Math.sqrt(c.m.l2 / c.rows) / ext * R;
    ctx.strokeStyle = '#d86a9a'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.ellipse(ax, ay, Math.max(0.5, ra), Math.max(0.5, rb), -c.m.theta, 0, 6.3); ctx.stroke(); ctx.lineWidth = 1;
    ctx.fillStyle = '#6f6c64'; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText('colour: first row dim, last row bright', A.x + A.w - 6, A.y + A.h - 4);
    // (b) rose of row directions, weighted by squared length; radius by square root so that area shows the share
    const B = box(1, 0); title(B, 'rose of row directions, by squared length'); frame(B);
    const bx = B.x + B.w / 2, by = B.y + 17 + (B.h - 17) / 2, RR = Math.min(B.w, B.h - 17) / 2 - 10, mx = Math.max(...c.bins) || 1;
    ctx.strokeStyle = '#2d3239'; ctx.beginPath(); ctx.arc(bx, by, RR, 0, 6.3); ctx.stroke(); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.arc(bx, by, RR * Math.sqrt((c.tot / 18) / mx), 0, 6.3); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(57,135,229,0.8)';
    for (let k = 0; k < 18; k++) for (const o of [0, Math.PI]) { const a0 = k * Math.PI / 18 + o, a1 = a0 + Math.PI / 18, r = RR * Math.sqrt(c.bins[k] / mx); ctx.beginPath(); ctx.moveTo(bx, by); ctx.arc(bx, by, r, -a1, -a0); ctx.closePath(); ctx.fill(); }
    ctx.strokeStyle = '#d86a9a'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(bx - RR * Math.cos(c.m.theta), by + RR * Math.sin(c.m.theta)); ctx.lineTo(bx + RR * Math.cos(c.m.theta), by - RR * Math.sin(c.m.theta)); ctx.stroke(); ctx.lineWidth = 1;
    ctx.fillStyle = '#6f6c64'; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText('dashed: no preferred direction', B.x + B.w - 6, B.y + B.h - 4);
    // (c) Mohr circle of the 2 x 2 section of C = W'W
    const C = box(0, 1); title(C, "Mohr circle of the section of C = W'W"); frame(C);
    const cw = C.w - 60, chh = C.h - 17 - 44, sc = Math.min(cw / (c.m.l1 * 1.08 || 1), chh / (2.2 * c.m.radius || 1)), x0 = C.x + 34, yc = C.y + 17 + (C.h - 17) / 2 - 6, Xm = v => x0 + v * sc;
    ctx.strokeStyle = '#4a4f57'; ctx.beginPath(); ctx.moveTo(x0, yc + 0.5); ctx.lineTo(C.x + C.w - 10, yc + 0.5); ctx.moveTo(x0 + 0.5, C.y + 24); ctx.lineTo(x0 + 0.5, C.y + C.h - 22); ctx.stroke();
    ctx.strokeStyle = '#e9e4d8'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(Xm(c.m.centre), yc, Math.max(0.5, c.m.radius * sc), 0, 6.3); ctx.stroke(); ctx.lineWidth = 1;
    ctx.strokeStyle = '#d86a9a'; ctx.beginPath(); ctx.moveTo(Xm(c.caa), yc - c.cab * sc); ctx.lineTo(Xm(c.cbb), yc + c.cab * sc); ctx.stroke();
    for (const [v, t, lab] of [[c.caa, -c.cab, c.names[0]], [c.cbb, c.cab, c.names[1]]]) { ctx.fillStyle = '#d86a9a'; ctx.beginPath(); ctx.arc(Xm(v), yc + t * sc, 3.5, 0, 6.3); ctx.fill(); }
    ctx.fillStyle = '#9c988d'; ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillText('s₂² ' + fmtNum(c.m.l2, 3), Xm(c.m.l2), yc + 6); ctx.fillText('s₁² ' + fmtNum(c.m.l1, 3), Xm(c.m.l1), yc + 6);
    ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillStyle = '#6f6c64'; ctx.fillText('across: squared stretch   up: shear', C.x + C.w - 6, C.y + C.h - 4);
    // (d) all principal stretches
    const D = box(1, 1); title(D, 'principal stretches, largest first'); frame(D);
    const lines = [[spec, '#e9e4d8', 'this state'], [specD, '#D95926', 'the change']].filter(l => l[0] && l[0].length > 1);
    if (!lines.length) { ctx.fillStyle = '#6f6c64'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('not computed for this tensor', D.x + D.w / 2, D.y + D.h / 2); }
    else {
      let hi = -Infinity, lo = Infinity; for (const [sv] of lines) for (const v of sv) if (v > 0) { hi = Math.max(hi, v); lo = Math.min(lo, v); } lo = Math.max(lo, hi * 1e-6);
      const dx = D.x + 44, dw = D.w - 56, dy = D.y + 26, dh = D.h - 50, Yv = v => dy + (Math.log(hi) - Math.log(Math.max(v, lo))) / (Math.log(hi) - Math.log(lo) || 1) * dh, nmax = Math.max(...lines.map(l => l[0].length));
      ctx.fillStyle = '#6f6c64'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText(fmtNum(hi, 3), dx - 6, dy); ctx.fillText(fmtNum(lo, 2), dx - 6, dy + dh); ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillText('1', dx, dy + dh + 4); ctx.fillText(String(nmax), dx + dw, dy + dh + 4);
      lines.forEach(([sv, col, nm], q) => { ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); for (let k = 0; k < sv.length; k++) { const x = dx + k / Math.max(1, nmax - 1) * dw, y = Yv(sv[k]); if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y); } ctx.stroke(); let e = 0; for (const v of sv) e += v * v; ctx.fillStyle = col; ctx.textAlign = 'right'; ctx.textBaseline = 'top'; ctx.fillText(nm + ': stable rank ' + fmtNum(e / (sv[0] * sv[0]), 3), D.x + D.w - 8, D.y + 22 + q * 14); });
      ctx.lineWidth = 1;
    }
    cv.onmousemove = e => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let best = null, bd = 100; if (pts) for (const p of pts) { const d2 = (p[0] - x) * (p[0] - x) + (p[1] - y) * (p[1] - y); if (d2 < bd) { bd = d2; best = p; } } onHover(best ? { row: best[2], c } : { c }); };
    cv.onmouseleave = () => onHover({ c });
    onHover({ c });
  }
  return { draw };
})();

// ---- compare: one tensor in every deformed state, side by side with the original, and what gives each away ----
const Compare = (() => {
  const FIX = { light: 'xpl', thick: 1, hide: 0, scale: 'linear' }, PLATE = { light: 'plate', thick: 0.1, hide: 0, scale: 'linear' };
  const ctz = v => (v === 0 ? 32 : 31 - Math.clz32(v & -v));
  async function measure(T, stage) {
    const a = await Store.field(T, 'A', stage), b = await Store.field(T, 'B', stage), d = await Store.field(T, 'D', stage), x = Store.avail(T, 'X', stage) ? await Store.field(T, 'X', stage) : null;
    if (b.sig) return { a, b, d, x, sig: b.sig };
    const n = a.data.length, hist = new Float64Array(33), ua = new Uint32Array(a.data.buffer, a.data.byteOffset, n), ub = new Uint32Array(b.data.buffer, b.data.byteOffset, n), seen = new Set(), rowHit = new Uint8Array(a.rows), colHit = new Uint8Array(a.cols); let ab = 0, aa = 0, bb = 0, dd = 0, orA = 0, orB = 0, same = 0;
    for (let i = 0; i < n; i++) { const p = a.data[i], q = b.data[i], e = d.data[i]; ab += p * q; aa += p * p; bb += q * q; dd += e * e; if (e === 0) same++; else { rowHit[(i / a.cols) | 0] = 1; colHit[i % a.cols] = 1; } if (x) hist[x.data[i]]++; orA |= ua[i]; orB |= ub[i]; if (seen.size <= 4096) seen.add(ub[i]); }
    const ch = n - hist[0]; let acc = 0, med = 0, lo = 0, hi = 0; if (x) for (let k = 1; k <= 32; k++) { acc += hist[k]; if (!lo && acc >= 0.05 * ch) lo = k; if (!med && acc >= 0.5 * ch) med = k; if (!hi && acc >= 0.95 * ch) hi = k; }
    const sig = { angle: Math.acos(clamp(ab / Math.sqrt(aa * bb), -1, 1)) * 180 / Math.PI, moved: Math.sqrt(dd / aa), same: same / n, med, lo, hi, zerosA: ctz(orA), zerosB: ctz(orB), distinct: seen.size > 4096 || n < 20000 ? null : seen.size, srank: null, spec: null };
    if (a.rows > 1 && n <= 4e6 && dd > 0) { const td = Num.topDirs(d.data, d.rows, d.cols, 1, 12), mr = rowHit.reduce((p, q) => p + q, 0), mc = colHit.reduce((p, q) => p + q, 0); sig.srank = dd / (td.s[0] * td.s[0]); sig.noiseRank = mr * mc / Math.pow(Math.sqrt(mr) + Math.sqrt(mc), 2); }   // noiseRank: what pure noise over the same rows and columns would give
    if (sig.angle > 30 && a.rows > 1 && n <= 2.5e6 && Num.canStretch(a.rows, a.cols)) { const sa = a.sv || (a.sv = Num.stretches(a.data, a.rows, a.cols)), sb = Num.stretches(b.data, b.rows, b.cols); let num = 0, den = 0; for (let k = 0; k < sa.length; k++) { num += (sa[k] - sb[k]) * (sa[k] - sb[k]); den += sa[k] * sa[k]; } sig.spec = Math.sqrt(num / den); }
    sig.reads = sig.same === 1 ? 'identical' : sig.spec !== null && sig.spec < 1e-3 ? 'same stretches, new order: renumbered' : sig.angle > 30 ? 'far from the original' : sig.distinct !== null ? 'only ' + sig.distinct + ' distinct values: rounded to levels'
      : x && sig.zerosB - sig.zerosA >= 6 ? 'every weight ends in ' + sig.zerosB + ' zero bits: a shorter number format' : sig.srank !== null && sig.srank < 0.5 * sig.noiseRank ? 'change is low rank: training' : sig.srank !== null ? 'change is as high in rank as noise' : 'changed';
    b.sig = sig; return { a, b, d, x, sig };
  }
  async function draw(cv, S, T, busy, onPick) {
    if (!T || Store.avail(T, 'A') !== 'full') return Cv.note(cv, 'Comparison needs a tensor that is held whole. Choose one with a filled dot in the list, or open the full weight file.');
    const stages = Store.stagesOf(T.sp).filter(st => Store.avail(T, 'B', st.id) === 'full'), a = await Store.field(T, 'A', '');
    const wc = Math.min(a.cols, 120), wr = Math.min(a.rows, 90), cs = Math.max(1, Math.floor(Math.min(150 / wc, 100 / wr))), pw = wc * cs, ph = Math.max(wr * cs, 62), at = S.cmpAt || [0, 0], c0 = clamp(Math.round(at[0]), 0, a.cols - wc), r0 = clamp(Math.round(at[1]), 0, a.rows - wr);
    const rowsOut = []; for (let i = 0; i < stages.length; i++) { busy('measuring ' + stages[i].label + ' (' + (i + 1) + ' of ' + stages.length + ')'); await pause(); rowsOut.push({ st: stages[i], m: await measure(T, stages[i].id) }); }
    busy(null);
    const avail = cv.parentElement.getBoundingClientRect().width - 8, x1 = 104, gap = 12, xt = x1 + 3 * (pw + gap) + 2, rowH = ph + 22, top = 40, { ctx } = Cv.fitTo(cv, Math.max(avail, xt + 300), top + (rowsOut.length + 1) * rowH + 10);
    const win = s => { const o = new Float32Array(wr * wc); for (let i = 0; i < wr; i++) o.set(s.data.subarray((r0 + i) * s.cols + c0, (r0 + i) * s.cols + c0 + wc), i * wc); return o; };
    const panel = (s, map, x, y) => { ctx.imageSmoothingEnabled = false; ctx.drawImage(Cv.raster(win(s), wr, wc, map), x, y, pw, wr * cs); ctx.strokeStyle = '#2d3239'; ctx.strokeRect(x - 0.5, y - 0.5, pw + 1, wr * cs + 1); };
    const lightMap = s => Paint.mapper(S.light === 'strain' ? Object.assign({}, S, { light: 'xpl' }) : S, a.st);
    ctx.fillStyle = '#9c988d'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ['the state itself', 'its change (λ plate)', 'bits changed'].forEach((t, i) => ctx.fillText(t, x1 + i * (pw + gap), 22)); ctx.fillText('what gives it away', xt, 22);
    ctx.fillStyle = '#6f6c64'; ctx.fillText('rows ' + r0 + ' to ' + (r0 + wr - 1) + ', columns ' + c0 + ' to ' + (c0 + wc - 1) + ' of ' + T.name + '; the numbers at right are for the whole tensor', 4, 3);
    const label = (t, y, sub) => { ctx.fillStyle = '#e9e4d8'; ctx.font = '600 12px "IBM Plex Sans", system-ui, sans-serif'; ctx.fillText(t, 6, y + 4); ctx.font = '11px ' + Cv.MONO; if (sub) { ctx.fillStyle = '#6f6c64'; ctx.fillText(sub, 6, y + 22); } };
    label('original', top, 'the reference'); panel(a, lightMap(a), x1, top);
    const hits = [];
    rowsOut.forEach(({ st, m }, i) => {
      const y = top + (i + 1) * rowH, g = m.sig; label(st.bench ? st.label : T.sp.kind === 'file' ? 'second file' : 'after ' + st.label, y, st.bench ? 'made on the bench' : 'real');
      panel(m.b, lightMap(m.b), x1, y); panel(m.d, Paint.mapper(PLATE, m.d.st), x1 + pw + gap, y);
      if (m.x) panel(m.x, Paint.mapper(FIX, m.x.st, { ref: 16 }), x1 + 2 * (pw + gap), y); else { ctx.fillStyle = '#6f6c64'; ctx.fillText('not shown: the sample', x1 + 2 * (pw + gap), y + 4); ctx.fillText('holds this at half precision', x1 + 2 * (pw + gap), y + 18); }
      const L = ['angle ' + (g.angle < 0.1 ? g.angle.toFixed(4) : g.angle.toFixed(2)) + '°   moved ' + fmtPct(g.moved, g.moved < 0.01 ? 3 : 1), 'unchanged ' + fmtPct(g.same, 2) + (m.x ? '   bits changed ' + g.med + ' (' + g.lo + ' to ' + g.hi + ')' : ''), g.srank !== null ? 'rank of the change ' + fmtNum(g.srank, 3) + ' (noise: ' + fmtNum(g.noiseRank, 3) + ')' + (g.spec !== null ? '   stretches differ by ' + fmtNum(g.spec, 2) : '') : ''];
      ctx.fillStyle = '#9c988d'; L.forEach((t, k) => ctx.fillText(t, xt, y + 4 + k * 15)); ctx.fillStyle = '#d86a9a'; ctx.fillText(g.reads, xt, y + 4 + 3 * 15 + 2);
      hits.push({ y, id: st.id });
    });
    cv.onmousemove = e => { const r = cv.getBoundingClientRect(), y = e.clientY - r.top; cv.style.cursor = hits.some(h => y >= h.y && y < h.y + rowH) ? 'pointer' : 'default'; };
    cv.onmouseleave = null; cv.onclick = e => { const r = cv.getBoundingClientRect(), y = e.clientY - r.top, h = hits.find(q => y >= q.y && y < q.y + rowH); if (h) onPick(h.id); };
  }
  return { draw, measure };
})();
