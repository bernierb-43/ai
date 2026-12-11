// ---- tuning: process filters that compute new numbers from the weights (noise reduction) ----------------------
const Tune = (() => {
  function gauss1(src, rows, cols, sig, alongRows) {      // one pass of a Gaussian along one axis; edges reflect
    const r = Math.ceil(3 * sig), w = new Float64Array(2 * r + 1); let tot = 0;
    for (let k = -r; k <= r; k++) { w[k + r] = Math.exp(-0.5 * k * k / (sig * sig)); tot += w[k + r]; }
    for (let k = 0; k < w.length; k++) w[k] /= tot;
    const out = new Float32Array(src.length), n = alongRows ? rows : cols, refl = (i) => (i < 0 ? -i - 1 : i >= n ? 2 * n - i - 1 : i);
    for (let a = 0; a < (alongRows ? cols : rows); a++) for (let b = 0; b < n; b++) {
      let v = 0; for (let k = -r; k <= r; k++) { const q = Math.min(n - 1, Math.max(0, refl(b + k))); v += w[k + r] * (alongRows ? src[q * cols + a] : src[a * cols + q]); }
      out[alongRows ? b * cols + a : a * cols + b] = v;
    }
    return out;
  }
  function median3(src, rows, cols) {
    const out = new Float32Array(src.length), buf = new Float32Array(9);
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      let n = 0; for (let di = -1; di <= 1; di++) { const ii = i + di; if (ii < 0 || ii >= rows) continue; for (let dj = -1; dj <= 1; dj++) { const jj = j + dj; if (jj < 0 || jj >= cols) continue; buf[n++] = src[ii * cols + jj]; } }
      const b = buf.subarray(0, n).sort(); out[i * cols + j] = n % 2 ? b[n >> 1] : (b[n / 2 - 1] + b[n / 2]) / 2;
    }
    return out;
  }
  function denoise(s, mode) {
    s.tuned = s.tuned || {}; if (s.tuned[mode]) return s.tuned[mode];
    const { rows, cols } = s; let d;
    if (mode === 'median') d = median3(s.data, rows, cols);
    else if (mode.startsWith('pc')) {                    // principal components: centre the columns, keep the top k directions, add the means back
      const k = Math.min(Number(mode.slice(2)), rows - 1, cols), mu = new Float64Array(cols), Xc = new Float32Array(s.data.length);
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) mu[j] += s.data[i * cols + j] / rows;
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) Xc[i * cols + j] = s.data[i * cols + j] - mu[j];
      const V = Num.topDirs(Xc, rows, cols, k, 24).V, y = new Float64Array(k); let kept = 0, all = 0;
      d = new Float32Array(s.data.length);
      for (let i = 0; i < rows; i++) {
        const b = i * cols; y.fill(0);
        for (let j = 0; j < cols; j++) { const w = Xc[b + j]; all += w * w; for (let q = 0; q < k; q++) y[q] += w * V[q][j]; }
        for (let q = 0; q < k; q++) kept += y[q] * y[q];
        for (let j = 0; j < cols; j++) { let v = mu[j]; for (let q = 0; q < k; q++) v += y[q] * V[q][j]; d[b + j] = v; }
      }
      const o = { data: d, rows, cols, red: s.red, tunedBy: mode, kept: all > 0 ? kept / all : 0 }; o.st = Num.stats(d); o.st.ref = Num.quant(o.st.abs, 0.99) || o.st.absmax || 1;
      return (s.tuned[mode] = o);
    } else { const sig = Number(mode.slice(1)); d = gauss1(s.data, rows, cols, sig, false); if (rows > 1) d = gauss1(d, rows, cols, sig, true); }
    const o = { data: d, rows, cols, red: s.red, tunedBy: mode }; o.st = Num.stats(d); o.st.ref = Num.quant(o.st.abs, 0.99) || o.st.absmax || 1;
    return (s.tuned[mode] = o);
  }
  const NAMES = { pc1: 'first principal component', pc4: 'top 4 principal components', pc16: 'top 16 principal components', pc64: 'top 64 principal components', median: 'median of 3 × 3', g1: 'smoothed over 1 cell', g2: 'smoothed over 2 cells', g4: 'smoothed over 4 cells' };
  return { denoise, NAMES };
})();

// ---- the stage drawer, the top bar, the hero, the model menu and the response-angle plot -------------------
const Stage = (() => {
  let ANG = null, angLoad = null, mini = null, miniKey = '', miniGeo = null;
  const slug = repo => repo.replace('/', '__').replace(/[^A-Za-z0-9._-]/g, '_');
  const repoOf = () => (S.modelId === 'sample' ? 'openai-community/gpt2' : S.modelId);
  const angles = () => (angLoad = angLoad || fetch('d/angles.json').then(r => (r.ok ? r.json() : null)).then(j => (ANG = j)).catch(() => null));

  // ---- top bar: frosted and smaller once the page scrolls
  function glass() { $('#top').classList.toggle('glass', window.scrollY > 24); }

  // ---- hero: the position table between crossed polars, as it opens on the stage
  async function hero(sp) {
    try {
      const T = sp.byName.get('wpe.weight'); if (!T) return; const s = await Store.field(T, 'A', ''), cv = $('#heroCv'), g = cv.getContext('2d');
      const rows = Math.min(s.rows, Math.floor(s.cols / 2)), cut = { data: s.data.subarray(0, rows * s.cols), rows, cols: s.cols };
      const img = Cv.raster(cut.data, rows, s.cols, Paint.mapper({ light: 'xpl', thick: 1.3, hide: 0, res: 'full', scale: 'linear' }, s.st));
      g.imageSmoothingEnabled = true; g.drawImage(img, 0, 0, cv.width, cv.height);
    } catch (e) { /* the hero picture is decoration; the stage reports its own errors */ }
  }

  // ---- model menu: the sample set, or one of the open-weight models from the provenance runs
  async function models() {
    const sel = $('#model'), j = await angles();
    const list = j ? Object.keys(j.models).filter(r => r !== 'openai-community/gpt2').sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase())) : [];
    sel.replaceChildren(el('option', { value: 'sample', text: 'GPT-2 small, sample set' }), el('option', { value: 'file', text: 'Your file', hidden: true }), el('optgroup', { label: 'Weight lab: edit the weights' }, el('option', { value: 'lab:stories260K', text: 'stories260K, whole grid on the stage' }), el('option', { value: 'lab:stories15M', text: 'stories15M, readable stories' })), el('optgroup', { label: 'Open weights from the provenance runs' }, ...list.map(r => el('option', { value: r, text: r }))));
    sel.value = S.modelId;
    sel.addEventListener('change', () => pickModel(sel.value));
  }
  async function pickModel(id) {
    S.modelId = id; S.notes = [];
    if (id.startsWith('lab:')) {
      busy('reading ' + id.slice(4));
      try { const sp = await Lab.open(id.slice(4), w => busy('reading ' + id.slice(4) + ': ' + w)); setSpecimen(sp); S.modelId = id; S.tab = 'section'; S.light = 'xpl'; S.thick = 0.45; S.refit = true; busy(null); await refresh(); await Lab.opened(); }
      catch (e) { busy(null); say('The weight lab could not open ' + id.slice(4) + ': ' + (e.message || e)); }
      facts(); drawAngles(); return;
    }
    Lab.close();
    if (id === 'sample') { busy('loading the sample set'); try { setSpecimen(await Store.loadSample()); applyPlate(0); } catch (e) { say(e.message); } facts(); return; }
    busy('reading ' + id);
    try {
      const sp = await Store.openPack('d/m/' + slug(id) + '/', id, 'open weights, three matrices from the provenance runs', (i, n, nm) => busy('reading ' + id + ': ' + nm + ' (' + (i + 1) + ' of ' + n + ')'));
      setSpecimen(sp); S.tab = 'section'; S.light = 'xpl'; S.thick = 0.45; S.refit = true; busy(null); await refresh();
    } catch (e) { busy(null); say('The weights of ' + id + ' are not bundled with this page yet. Its answers and stretches are under Readings and Response angles.'); }
    facts(); drawAngles();
  }
  function facts() {
    const m = ANG && ANG.models[repoOf()], box = $('#modelFacts'); $('#modelBox').hidden = !m; if (!m) return;
    const row = (k, v) => el('div', { class: 'fact' }, el('span', { text: k }), el('b', { text: v })), idx = n => m.matrices.indexOf(n), rows = [row('model', repoOf()), row('weight matrices read', fmtInt(m.matrices.length))];
    for (const n of ['wpe.weight', 'h.0.attn.c_proj.weight']) { const i = idx(n); if (i >= 0) rows.push(row(n + ': w99, largest stretch', fmtNum(m.w99[i], 3) + ', ' + fmtNum(m.sv[i][0], 4))); }
    if (m.mass !== undefined) rows.push(row('answer mass on 1 to 100', fmtPct(m.mass, 1)));
    if (m.answers) rows.push(row('angle from GPT-2’s answers', m.to_base_mean.toFixed(2) + '°')); else rows.push(row('answers', m.mass !== undefined ? 'too little mass on numbers to compare' : 'not sampled: vocabulary is not GPT-2’s'));
    box.replaceChildren(...rows);
  }

  // ---- response angles and their Laplace transform
  const bhat = 'the Bhattacharyya angle between two answer distributions, arccos Σ√(p q): 0° the same answers, 90° no overlap';
  function laplace(xs, ys, cont) {                        // normalised: Θ(s) = ∫θ e^{-st} / ∫e^{-st}; s → 0 gives the late angle, s → ∞ the first
    const S_ = [], out = [];
    for (let e = -3; e <= 1.0001; e += 0.05) S_.push(Math.pow(10, e));
    for (const s of S_) {
      let num = 0, den = 0;
      if (cont) {                                         // piecewise-linear between the measured steps, held after the last
        const T = xs[xs.length - 1], n = 4000;
        for (let k = 0; k < n; k++) { const t0 = T * k / n, t1 = T * (k + 1) / n, tm = (t0 + t1) / 2, w = Math.exp(-s * tm) * (t1 - t0); let i = 1; while (i < xs.length - 1 && tm > xs[i]) i++; const u = (tm - xs[i - 1]) / (xs[i] - xs[i - 1]); num += w * (ys[i - 1] + u * (ys[i] - ys[i - 1])); den += w; }
        const tail = Math.exp(-s * T) / s; num += tail * ys[ys.length - 1]; den += tail;
      } else for (let k = 0; k < xs.length; k++) { const w = Math.exp(-s * (xs[k] - xs[0])); num += w * ys[k]; den += w; }
      out.push([s, num / den]);
    }
    return out;
  }
  function series() {
    const m = ANG && ANG.models[repoOf()], v = S.angView;
    if (v === 'train') {
      if (/^MiniLLM\//.test(repoOf())) { const t = ANG.train['MiniLLM recipe']; return { title: 'Turn through training', sub: 'MiniLLM recipe: init, then SFT, then MiniLLM', xs: [0, 1, 2], xl: t.t, lines: [['from init', t.theta, Cv.SERIES[0]], ['from the stage before', t.step, Cv.SERIES[1]]], cont: false, xlab: 'training stage' }; }
      const t = ANG.train['GPT-2 small, internal fine-tune']; return { title: 'Turn through training', sub: 'GPT-2 small, our fine-tune: from its starting answers', xs: t.t, lines: [['since step 0', t.theta, Cv.SERIES[0]]], cont: true, log: true, xlab: 'training steps' };
    }
    if (!m || !m.answers) return null;
    if (v === 'init') return { title: 'Turn from GPT-2’s answers', sub: repoOf() + ', at each place in the list', xs: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], lines: [['from GPT-2', m.to_base, Cv.SERIES[2]]], cont: false, xlab: 'place in the list' };
    return { title: 'Turn through one answer list', sub: repoOf(), xs: [2, 3, 4, 5, 6, 7, 8, 9, 10], lines: [['from the answer before', m.iter_step, Cv.SERIES[0]], ['from the first answer', m.iter_from_first, Cv.SERIES[1]]], cont: false, xlab: 'place in the list' };
  }
  function drawPca(ctx, W, note) {
    const P = ANG.pca, me = repoOf(), pad = 34, w = W - pad - 10, top = 52, h = 196, all = Object.values(P.paths).flat(), xs = all.map(p => p[0]), ys = all.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), sc = Math.min(w / (x1 - x0), h / (y1 - y0)) * 0.94, cx = pad + w / 2, cy = top + h / 2, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    const X = x => cx + (x - mx) * sc, Y = y => cy - (y - my) * sc;
    ctx.fillStyle = V('ink'); ctx.font = '500 12px Figtree, system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText('Principal components of the answers', 0, 0);
    ctx.font = '11px ' + Cv.MONO; ctx.fillStyle = V('dim'); ctx.fillText('one path per model, place 1 to 10 in the list', 0, 16);
    ctx.strokeStyle = V('line'); ctx.strokeRect(pad + 0.5, top + 0.5, w, h);
    ctx.fillStyle = V('faint'); ctx.textAlign = 'center'; ctx.fillText('PC1, ' + fmtPct(P.explained[0], 0) + ' of the variance', pad + w / 2, top + h + 4);
    ctx.save(); ctx.translate(12, top + h / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('PC2, ' + fmtPct(P.explained[1], 0), 0, 0); ctx.restore();
    const path = (pts, col, lw) => { ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); pts.forEach((p, i) => { if (i) ctx.lineTo(X(p[0]), Y(p[1])); else ctx.moveTo(X(p[0]), Y(p[1])); }); ctx.stroke(); ctx.lineWidth = 1; };
    for (const [m, pts] of Object.entries(P.paths)) if (m !== me) path(pts, V('faint'), 1);
    const mine = P.paths[me], base = P.paths['openai-community/gpt2'];
    if (base && me !== 'openai-community/gpt2') { path(base, Cv.SERIES[2], 1.5); }
    if (mine) { path(mine, Cv.SERIES[0], 2.5); ctx.fillStyle = Cv.SERIES[0]; ctx.beginPath(); ctx.arc(X(mine[0][0]), Y(mine[0][1]), 4, 0, 6.3); ctx.fill(); ctx.strokeStyle = Cv.SERIES[0]; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(mine[9][0]), Y(mine[9][1]), 4.5, 0, 6.3); ctx.stroke(); ctx.lineWidth = 1; }
    let lx = 0; for (const [nm, col] of [[me === 'openai-community/gpt2' ? 'GPT-2' : 'this model', Cv.SERIES[0]], ...(me !== 'openai-community/gpt2' ? [['GPT-2', Cv.SERIES[2]]] : []), ['the other models', V('faint')]]) { ctx.fillStyle = col; ctx.fillRect(lx, 38, 10, 3); ctx.fillStyle = V('dim'); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(nm, lx + 14, 39); lx += ctx.measureText(nm).width + 30; }
    // variance explained by each component
    const by = top + h + 24, bh = 40, bw = Math.min(28, (w - 20) / P.explained.length - 4);
    ctx.textBaseline = 'top'; ctx.textAlign = 'left'; ctx.fillStyle = V('faint'); ctx.fillText('share of the variance, PC1 to PC' + P.explained.length, pad, by - 2);
    P.explained.forEach((v, i) => { const hh = v / P.explained[0] * bh; ctx.fillStyle = i < 2 ? Cv.SERIES[0] : V('faint'); ctx.fillRect(pad + i * (bw + 4), by + 14 + bh - hh, bw, hh); });
    note.textContent = 'Each answer distribution becomes the vector √p, where straight-line distance is the chord of the Bhattacharyya angle. PCA of ' + P.n_points + ' points (' + P.n_models + ' models × 10 places, averaged over 200 shared probe lists). Filled dot: place 1, ring: place 10. The first two components hold ' + fmtPct(P.explained[0] + P.explained[1], 0) + ' of the variance, so distances on this map are shortened, never lengthened.';
    $('#sumAng').textContent = 'principal components';
  }
  async function drawAngles() {
    const cv = $('#angles'); if (!cv.offsetParent) return; await angles();
    if (ANG && ANG.pca && S.angView === 'pca') { const { ctx, W } = Cv.fitTo(cv, cv.parentElement.clientWidth, 338); return drawPca(ctx, W, $('#angNote')); }
    const { ctx, W } = Cv.fitTo(cv, cv.parentElement.clientWidth, 338), d = ANG && series(), note = $('#angNote');
    $('#sumAng').textContent = { iter: 'through a list', train: 'through training', init: 'from GPT-2' }[S.angView];
    ctx.fillStyle = V('dim'); ctx.font = '11px ' + Cv.MONO;
    if (!d) { ctx.textBaseline = 'top'; ctx.fillText(ANG ? 'No answers to compare for this model.' : 'The angle records did not load.', 4, 8); note.textContent = ''; return; }
    const pad = { l: 40, r: 10 }, w = W - pad.l - pad.r, top = { y: 52, h: 108 }, bot = { y: 206, h: 96 }, all = d.lines.flatMap(l => l[1]), hi = Math.max(1, ...all) * 1.1;
    const X = d.log ? x => pad.l + Math.log10(1 + x) / Math.log10(1 + d.xs[d.xs.length - 1]) * w : x => pad.l + (x - d.xs[0]) / ((d.xs[d.xs.length - 1] - d.xs[0]) || 1) * w, Y = y => top.y + top.h - y / hi * top.h;
    ctx.textBaseline = 'top'; ctx.textAlign = 'left'; ctx.fillStyle = V('ink'); ctx.font = '500 12px ' + 'Figtree, system-ui, sans-serif'; ctx.fillText(d.title, 0, 0); ctx.font = '11px ' + Cv.MONO; ctx.fillStyle = V('dim'); ctx.fillText(d.sub.length > 50 ? d.sub.slice(0, 48) + '…' : d.sub, 0, 16);
    const frame = (b, lab) => { ctx.strokeStyle = V('line'); ctx.strokeRect(pad.l + 0.5, b.y + 0.5, w, b.h); ctx.fillStyle = V('faint'); ctx.textAlign = 'left'; ctx.fillText(lab, pad.l + 4, b.y + 3); };
    frame(top, 'angle (°)');
    ctx.fillStyle = V('faint'); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; for (const t of [0, hi / 2, hi]) ctx.fillText(t.toFixed(t < 10 ? 1 : 0), pad.l - 5, Y(t));
    ctx.textBaseline = 'top'; d.xs.forEach((x, i) => { if (d.xs.length > 6 && i % 2 && i !== d.xs.length - 1) return; ctx.textAlign = i === 0 ? 'left' : i === d.xs.length - 1 ? 'right' : 'center'; ctx.fillText(d.xl ? d.xl[i] : String(x), X(x), top.y + top.h + 4); }); ctx.textAlign = 'center'; ctx.fillText(d.xlab, pad.l + w / 2, top.y + top.h + 17);
    for (const [nm, ys, col] of d.lines) { ctx.strokeStyle = ctx.fillStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ys.forEach((y, i) => { if (i) ctx.lineTo(X(d.xs[i]), Y(y)); else ctx.moveTo(X(d.xs[i]), Y(y)); }); ctx.stroke(); ys.forEach((y, i) => { ctx.beginPath(); ctx.arc(X(d.xs[i]), Y(y), 2.6, 0, 6.3); ctx.fill(); }); ctx.lineWidth = 1; }
    let lx = 0; d.lines.forEach(([nm, , col]) => { ctx.fillStyle = col; ctx.fillRect(lx, 38, 10, 3); ctx.fillStyle = V('dim'); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(nm, lx + 14, 39); lx += ctx.measureText(nm).width + 30; });
    // Laplace panel
    frame(bot, 'Θ(s): angle weighted by e^(−s·t)'); const L = d.lines.map(([nm, ys, col]) => [laplace(d.xs, ys, d.cont), col]), Xs = s => pad.l + (Math.log10(s) + 3) / 4 * w, Yb = y => bot.y + bot.h - y / hi * bot.h;
    for (const [pts, col] of L) { ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); pts.forEach(([s, y], i) => { if (i) ctx.lineTo(Xs(s), Yb(y)); else ctx.moveTo(Xs(s), Yb(y)); }); ctx.stroke(); ctx.lineWidth = 1; }
    ctx.fillStyle = V('faint'); ctx.textBaseline = 'top'; ctx.textAlign = 'center'; for (const e of [-3, -2, -1, 0, 1]) ctx.fillText(e === 0 ? '1' : '10' + (e < 0 ? '⁻' : '') + '¹²³'[Math.abs(e) - 1], Xs(Math.pow(10, e)), bot.y + bot.h + 4);
    ctx.textAlign = 'left'; ctx.fillText('← late angle', pad.l, bot.y + bot.h + 17); ctx.textAlign = 'right'; ctx.fillText('first angle →', pad.l + w, bot.y + bot.h + 17); ctx.textAlign = 'center'; ctx.fillText('s', pad.l + w / 2, bot.y + bot.h + 17);
    note.textContent = 'Angle: ' + bhat + '. Θ(s) is the Laplace transform of the angle, divided by that of a constant, so it stays in degrees: small s weighs the whole run, large s only its start.' + (d.cont ? ' Between the measured steps (0, 1, 10, 100) the angle is drawn as straight lines, and it is held after step 100: the transform is mostly that assumption, so read the points.' : (d.xl ? ' The training stages are counted as equal steps, which they are not: read the shape, not the scale of s.' : ' The places in a list are counted as discrete steps.'));
  }

  // ---- navigation: the whole section in miniature, with the box the stage shows
  function drawMini() {
    const cv = $('#mini'), cur = Section.current(); if (!cv.offsetParent) return;
    if (!cur || S.tab !== 'section') { Cv.fitTo(cv, cv.parentElement.clientWidth, 60); miniGeo = null; return; }
    const s = cur.slab, Wm = cv.parentElement.clientWidth, Hm = Math.max(40, Math.min(200, Math.round(Wm * (s.rows === 1 ? 0.12 : s.rows / s.cols)))), key = [s.data.length, s.rows, s.cols, S.light, S.thick, S.res, S.hide, cur.permKey, Wm].join('|');
    if (key !== miniKey) { const r = Cv.reduce(s, 360); mini = Cv.raster(r.data, r.rows, r.cols, Paint.mapper(S.light === 'strain' ? Object.assign({}, S, { light: 'xpl' }) : S, s.st)); miniKey = key; }
    const { ctx } = Cv.fitTo(cv, Wm, Hm); ctx.imageSmoothingEnabled = true; ctx.drawImage(mini, 0, 0, Wm, Hm);
    const v = Section.view, p = Section.plotBox(), c0 = v.x, c1 = v.x + p.w / v.k, r0 = s.rows === 1 ? 0 : v.y, r1 = s.rows === 1 ? 1 : v.y + p.h / v.k;
    const x0 = clamp(c0 / s.cols, 0, 1) * Wm, x1 = clamp(c1 / s.cols, 0, 1) * Wm, y0 = clamp(r0 / s.rows, 0, 1) * Hm, y1 = clamp(r1 / s.rows, 0, 1) * Hm;
    ctx.fillStyle = 'rgba(11,10,12,0.45)'; ctx.fillRect(0, 0, Wm, y0); ctx.fillRect(0, y1, Wm, Hm - y1); ctx.fillRect(0, y0, x0, y1 - y0); ctx.fillRect(x1, y0, Wm - x1, y1 - y0);
    ctx.strokeStyle = '#F1ECF2'; ctx.lineWidth = 1.5; ctx.strokeRect(x0 + 0.75, y0 + 0.75, Math.max(2, x1 - x0 - 1.5), Math.max(2, y1 - y0 - 1.5)); ctx.lineWidth = 1;
    miniGeo = { Wm, Hm, s };
    const ri = Math.max(0, Math.round(r0)), ci = Math.max(0, Math.round(c0));
    if (document.activeElement !== $('#goR')) $('#goR').value = Math.round((r0 + r1) / 2 - 0.5);
    if (document.activeElement !== $('#goC')) $('#goC').value = Math.round((c0 + c1) / 2 - 0.5);
    if (document.activeElement !== $('#goK')) $('#goK').value = Math.log2(v.k);
    $('#goKVal').textContent = v.k >= 1 ? '1 cell = ' + fmtNum(v.k, 3) + ' px' : '1 px = ' + fmtNum(1 / v.k, 3) + ' cells';
    $('#sumNav').textContent = s.rows === 1 ? 'cells ' + ci + ' to ' + Math.min(s.cols, Math.round(c1)) : 'rows ' + ri + '–' + Math.min(s.rows, Math.round(r1)) + ', cols ' + ci + '–' + Math.min(s.cols, Math.round(c1));
  }
  function miniPointer() {
    const cv = $('#mini'); let drag = false;
    const go = e => { if (!miniGeo) return; const r = cv.getBoundingClientRect(), s = miniGeo.s, col = clamp((e.clientX - r.left) / r.width, 0, 1) * s.cols, row = clamp((e.clientY - r.top) / r.height, 0, 1) * s.rows; Section.look(Section.view.k, col, row); };
    cv.addEventListener('pointerdown', e => { drag = true; cv.setPointerCapture(e.pointerId); go(e); });
    cv.addEventListener('pointermove', e => { if (drag) go(e); });
    cv.addEventListener('pointerup', () => { drag = false; }); cv.addEventListener('pointercancel', () => { drag = false; });
    const jump = () => { const cur = Section.current(); if (!cur) return; const s = cur.slab; Section.look(Section.view.k, clamp(Number($('#goC').value) || 0, 0, s.cols - 1) + 0.5, clamp(Number($('#goR').value) || 0, 0, s.rows - 1) + 0.5); };
    $('#goR').addEventListener('change', jump); $('#goC').addEventListener('change', jump);
    $('#goK').addEventListener('input', e => { const cur = Section.current(); if (!cur) return; const v = Section.view, p = Section.plotBox(), cx = v.x + p.w / v.k / 2, cy = v.y + p.h / v.k / 2; Section.look(Math.pow(2, Number(e.target.value)), cx, cy); });
  }

  // ---- notes on the glass
  function renderNotes() {
    const key = Section.noteKey(), list = $('#notes'), mine = S.notes.filter(q => q.key === key);
    list.replaceChildren(...mine.map((q, n) => el('li', null, el('b', { text: String(n + 1) }), el('input', { type: 'text', value: q.text, placeholder: 'row ' + q.i + ', column ' + q.j, 'aria-label': 'Note ' + (n + 1), oninput: e => { q.text = e.target.value; Section.request(); } }), el('button', { type: 'button', 'aria-label': 'Remove note ' + (n + 1), text: '×', onclick: () => { S.notes.splice(S.notes.indexOf(q), 1); renderNotes(); Section.request(); } }))));
    $('#sumNotes').textContent = mine.length ? mine.length + (mine.length === 1 ? ' note' : ' notes') : '';
  }
  function addNote(c, key) {
    S.notes.push({ key, i: c.i, j: c.j, text: '' }); renderNotes(); Section.request();
    const box = $('#notes'), inp = box.lastElementChild && box.lastElementChild.querySelector('input'); if (inp) inp.focus();
  }

  // ---- PDF: the stage as drawn (notes, scale bar and aperture included) above its caption, on one page
  function pdfBytes(jpeg, wPx, hPx, wPt, hPt) {
    const enc = new TextEncoder(), parts = [], offs = []; let len = 0;
    const put = x => { const b = typeof x === 'string' ? enc.encode(x) : x; parts.push(b); len += b.length; };
    const obj = (n, body) => { offs[n] = len; put(n + ' 0 obj\n'); for (const b of body) put(b); put('\nendobj\n'); };
    const content = 'q ' + wPt.toFixed(2) + ' 0 0 ' + hPt.toFixed(2) + ' 0 0 cm /Im0 Do Q';
    put('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n');
    obj(1, ['<< /Type /Catalog /Pages 2 0 R >>']);
    obj(2, ['<< /Type /Pages /Kids [3 0 R] /Count 1 >>']);
    obj(3, ['<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ' + wPt.toFixed(2) + ' ' + hPt.toFixed(2) + '] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>']);
    obj(4, ['<< /Type /XObject /Subtype /Image /Width ' + wPx + ' /Height ' + hPx + ' /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ' + jpeg.length + ' >>\nstream\n', jpeg, '\nendstream']);
    obj(5, ['<< /Length ' + content.length + ' >>\nstream\n' + content + '\nendstream']);
    const x = len; put('xref\n0 6\n0000000000 65535 f \n'); for (let n = 1; n <= 5; n++) put(String(offs[n]).padStart(10, '0') + ' 00000 n \n');
    put('trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n' + x + '\n%%EOF\n');
    const out = new Uint8Array(len); let o = 0; for (const b of parts) { out.set(b, o); o += b.length; } return out;
  }
  function wrap(ctx, text, width) { const words = text.split(' '), lines = ['']; for (const w of words) { const t = lines[lines.length - 1] ? lines[lines.length - 1] + ' ' + w : w; if (ctx.measureText(t).width > width && lines[lines.length - 1]) lines.push(w); else lines[lines.length - 1] = t; } return lines; }
  async function savePdf() {
    const src = S.tab === 'section' ? Section.canvas() : $('#cvAux'), sc = src.width / (parseFloat(src.style.width) || src.width), W = src.width, m = Math.round(28 * sc);
    const page = document.createElement('canvas'), g = page.getContext('2d'); g.font = (13 * sc) + 'px "IBM Plex Sans", system-ui, sans-serif';
    const title = $('#capTitle').textContent.trim(), body = $('#capText').textContent.trim(), read = $('#readout').textContent.trim(), notes = S.notes.filter(q => q.key === Section.noteKey() && q.text).map((q, n) => (n + 1) + '. ' + q.text + ' (row ' + q.i + ', column ' + q.j + ')');
    const lines = wrap(g, body, W - 2 * m).concat(notes.length ? [''].concat(notes) : []), lh = Math.round(18 * sc), headH = Math.round(56 * sc), footH = lines.length * lh + Math.round(46 * sc);
    page.width = W + 2 * m; page.height = headH + src.height + footH;
    g.fillStyle = '#FFFDFC'; g.fillRect(0, 0, page.width, page.height);
    g.fillStyle = '#2A2229'; g.font = '500 ' + (20 * sc) + 'px Figtree, system-ui, sans-serif'; g.textBaseline = 'top'; g.fillText(title, m, Math.round(18 * sc));
    g.fillStyle = '#0B0A0C'; g.fillRect(m, headH, W, src.height); g.drawImage(src, m, headH);
    g.font = (13 * sc) + 'px "IBM Plex Sans", system-ui, sans-serif'; g.fillStyle = '#2A2229'; lines.forEach((l, i) => g.fillText(l, m, headH + src.height + Math.round(14 * sc) + i * lh));
    g.fillStyle = '#787174'; g.font = (11 * sc) + 'px "IBM Plex Mono", monospace'; g.fillText('Weight Petrography · ' + (S.sp ? S.sp.title : '') + ' · Brigid Bernier and Claude (Anthropic)', m, page.height - Math.round(22 * sc));
    const blob = await new Promise(r => page.toBlob(r, 'image/jpeg', 0.92)); if (!blob) return say('The page could not be drawn.');
    const jpeg = new Uint8Array(await blob.arrayBuffer()), k = 72 / (96 * sc), pdf = pdfBytes(jpeg, page.width, page.height, page.width * k, page.height * k);
    save(new Blob([pdf], { type: 'application/pdf' }), fileStem() + '_' + S.tab + '.pdf');
  }

  // ---- what is on, shown on the stage itself
  function filterTag() {
    const box = $('#filterTag'), t = [], k = S.tensor ? filterKind(S.tensor) : 'real';
    if (S.tab === 'section') {
      if (k !== 'real') t.push(el('span', { class: 'tag ' + TAGS[k][0], text: TAGS[k][1] + ' filter' }));
      if (S.denoise !== 'none') { const sl = Section.current() && Section.current().slab; t.push(el('span', { class: 'tag p', text: 'process: ' + Tune.NAMES[S.denoise] + (sl && sl.kept !== undefined ? ', ' + fmtPct(sl.kept, 1) + ' of the variance' : '') })); }
      if (S.sim !== 'none') t.push(el('span', { class: 'tag p', text: 'process: ' + (S.centred ? 'correlation' : 'cosine') + ' of ' + (S.sim === 'R' ? 'rows' : 'columns') }));
    }
    const le = Lab.tagText(); if (le) t.push(el('span', { class: 'tag e', text: le }));
    box.replaceChildren(...t);
  }
  function sync() {
    $$('#aperture button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === S.aperture)));
    $('#sumAperture').textContent = (S.aperture === 'circle' ? 'circle' : 'square') + (S.scalebar ? ', scale bar' : '');
    $('#scalebar').checked = S.scalebar; $('#noting').checked = S.noting; $('#denoise').value = S.denoise; $('#centred').checked = S.centred; $('#angView').value = S.angView;
    $('#sumTune').textContent = [S.denoise !== 'none' ? 'noise reduced' : '', S.sim !== 'none' ? (S.centred ? 'correlation' : 'cosine') : ''].filter(Boolean).join(', ') || 'off';
    $('#cvMain').classList.toggle('noting', S.noting);
  }
  function after() { Lab.tensorChanged(); filterTag(); renderNotes(); drawMini(); drawAngles(); }

  function boot() {
    Lab.init();
    window.addEventListener('scroll', glass, { passive: true }); glass();
    $('#heroOpen').addEventListener('click', () => $('#fileA').click());
    $('#drawerBtn').addEventListener('click', () => { const v = $('#viewer'), open = !v.classList.contains('open'); v.classList.toggle('open', open); $('#drawerBtn').setAttribute('aria-expanded', String(open)); });
    $$('#aperture button').forEach(b => b.addEventListener('click', () => { S.aperture = b.dataset.v; sync(); Section.request(); }));
    $('#noting').addEventListener('change', e => { S.noting = e.target.checked; sync(); });
    $('#angView').addEventListener('change', e => { S.angView = e.target.value; drawAngles(); });
    $('#savePdf').addEventListener('click', () => savePdf().catch(e => say(e.message)));
    $$('.drawer details.part').forEach(d => d.addEventListener('toggle', () => { if (d.open) { drawMini(); drawAngles(); } }));
    Section.hooks.note = addNote; Section.hooks.drawn = drawMini;
    miniPointer(); models().then(facts);
  }
  // the Models tab wants the width: fold the stage drawer away there, and bring it back on return
  let drawerWas = null;
  function setDrawer(open) { $('#viewer').classList.toggle('open', open); $('#drawerBtn').setAttribute('aria-expanded', String(open)); }
  function tabChanged(prev, next) {
    document.body.classList.toggle('tab-models', next === 'models');
    if (next === 'models') { drawerWas = $('#viewer').classList.contains('open'); setDrawer(false); }
    else if (prev === 'models' && drawerWas !== null) { setDrawer(drawerWas); drawerWas = null; }
  }
  return { boot, sync, after, hero, facts, drawAngles, tabChanged };
})();
