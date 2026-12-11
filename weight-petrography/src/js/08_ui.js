// ---- the bench: state, controls, readouts, plates ------------------------------------------------------------
const S = { sp: null, tensor: null, slab: null, field: 'A', stage: '100', light: 'ppl', thick: 1, rot: 0, circular: false, hide: 0, scale: 'linear', ordR: 'stored', ordC: 'stored', agg: 'max', guides: true, strainAxis: 'both', sim: 'none',
  tab: 'section', res: 'full', aperture: 'square', scalebar: true, notes: [], noting: false, denoise: 'none', centred: false, angView: 'pca', modelId: 'sample', blockFam: null, blockAz: 35, blockTilt: 52, blockGap: 1, coreLog: 'sd', fabPlane: 'pc', fabA: 0, fabB: 1, fabCentre: false, plate: null, cmpAt: null, pair: null };
// a colour token of the current theme (panel canvases follow the theme; the stage keeps its own dark tokens)
const V = name => getComputedStyle(document.documentElement).getPropertyValue('--' + name).trim() || '#888';
const PLATES = [
  { n: 'I', t: 'Layers that are real', set: { tensor: 'wpe.weight', tab: 'section', field: 'A', light: 'ppl' },
    cap: 'Position table in plane light: 1,024 positions down, 768 hidden dims across, blue above zero and amber below. One position apart, rows correlate at 0.995, so each column runs as a smooth streak down the section, and that is structure. Across, neighbours are unrelated: the left-to-right order of hidden dims carries no meaning.' },
  { n: 'II', t: 'Crossed polars', set: { tensor: 'wpe.weight', tab: 'section', field: 'A', light: 'xpl', thick: 0.4 },
    cap: 'The same section between crossed polars. Colour now counts size the way a Michel-Lévy chart counts retardation: dark greys for small values, white and yellow for middling ones, second-order colours for the largest 1%. Sign is lost, as it is under a real microscope; the λ plate brings it back.' },
  { n: 'III', t: 'Likeness of positions', set: { tensor: 'wpe.weight', tab: 'section', field: 'A', light: 'ppl', sim: 'R' },
    cap: 'Likeness between every pair of positions: the cosine of the angle between their rows, 1,024 by 1,024. Both axes are positions, so both are ordered, and renumbering or rotating the hidden dims leaves every cell unchanged. The bands parallel to the diagonal are the model’s own sense of distance along a text. Try strain light here: the fringes are real.' },
  { n: 'IV', t: 'Deformation front', set: { tensor: 'wpe.weight', tab: 'section', field: 'D', stage: '100', light: 'xpl' },
    cap: 'What 100 fine-tune steps did to the position table. Rows 0 to 63 moved. Rows 64 to 1,023, which are 93.75% of this table, did not move by a single bit, because the fine-tune only read windows of 64 tokens. Unchanged cells show as bare glass.' },
  { n: 'V', t: 'First increment', set: { tensor: 'wpe.weight', tab: 'section', field: 'D', stage: '1', light: 'plate', thick: 0.1 }, look: [7, 384, 38],
    cap: 'One fine-tune step, with the λ plate in. Every weight that moved did so by the learning rate, 3×10⁻⁵, to within 1% (99.3% of moved weights outside the token table). Only the sense differs: blue where the weight went up, amber where it went down, as addition and subtraction show with a real plate. The first increment of deformation is a map of signs.' },
  { n: 'VI', t: 'Veins', set: { tab: 'core', field: 'A', light: 'xpl', hide: 97 },
    cap: 'The core: 124 tensors that touch the 768 hidden dims, stacked by depth, with all but the most unusual 3% of cells hidden. Eleven dims (64, 87, 138, 266, 288, 326, 373, 393, 447, 480, 481) stand more than six spreads from typical in at least half the tracks, and they run through every layer like veins. This axis is shared by the whole model, so these lines are real.' },
  { n: 'VII', t: 'Query, key, value', set: { tensor: 'h.0.attn.c_attn.weight', tab: 'section', field: 'A', light: 'xpl', thick: 0.35 },
    cap: 'Attention input matrix of layer 0: 768 hidden dims down, 2,304 channels across in three parts of 12 heads each. Query and key columns are about four times stronger than value columns here (mean length 6.35 and 6.48 against 1.57). Inside a head the order of channels is arbitrary, and so is the fine grain.' },
  { n: 'VIII', t: 'Number line', set: { tensor: "number tokens ' 1' to ' 100' (rows of wte.weight)", tab: 'fabric', field: 'A', fabPlane: 'pc', fabCentre: true },
    cap: "The 100 number tokens ' 1' to ' 100' in the plane of their two leading directions, shared part removed. Colour runs from 1 (dim) to 100 (bright). The first direction orders them by value (rank correlation 0.92): the token table carries a number line." },
  { n: 'IX', t: 'See-through block', set: { tab: 'block', blockFam: 'attn.c_proj.weight', field: 'D', stage: '100', light: 'xpl', hide: 92 },
    cap: 'The attention output matrix through all 12 layers after 100 fine-tune steps, showing only the largest 8% of the changes. Everything else is clear, so the whole stack can be read at once.' },
  { n: 'X', t: 'Raw bits', set: { tensor: 'wpe.weight', tab: 'section', field: 'A', light: 'bits' }, look: [9, 40, 30],
    cap: 'Raw bits: the 32 bits of each weight as one colour, nothing rounded. Red holds the sign and most of the exponent, so the two families of hue are the two signs. A raster saved in this form opens again as the same numbers, bit for bit.' },
  { n: 'XI', t: 'Kinds of deformation', set: { tensor: 'wpe.weight', tab: 'compare', field: 'A', light: 'ppl', cmpAt: [330, 19] },
    cap: 'One table in eight deformed states beside the original: three real fine-tunes and five made on the bench. In the first column none can be told from the original by eye, except the renumbering. The change and the bits give each away. One training step moves every weight by one size. A 16-bit copy leaves the last 13 bits of every weight at zero. 256 levels leave 93 distinct values. Noise changes every weight with no pattern. A renumbering moves every row and keeps every stretch.' },
  { n: 'XII', t: 'Bits that changed', set: { tensor: 'wpe.weight', tab: 'section', field: 'X', stage: '100', light: 'xpl' },
    cap: 'For each weight, how many of its 32 bits changed after 100 fine-tune steps, counted from the first bit that differs down to the last. The rows that moved lost their lower bits. Rows 64 to 1,023 kept all 32, so they are bare glass. Across the whole model the typical weight changed in its last 18 bits.' },
];
let gen = 0, surveyRun = 0;
const busy = t => { const b = $('#busy'); b.textContent = t || ''; b.hidden = !t; };
const say = t => { const m = $('#msg'); m.textContent = t || ''; m.hidden = !t; if (t) { clearTimeout(say.t); say.t = setTimeout(() => { m.hidden = true; }, 9000); } };

function perm(slab, axis, mode) {
  if (mode === 'stored' || (axis === 'R' && slab.rows < 2) || slab.cols < 2) return null;
  slab.perm = slab.perm || {}; const key = axis + mode; if (slab.perm[key]) return slab.perm[key];
  if (mode === 'norm') { const nm = slab.norms || (slab.norms = Num.norms(slab.data, slab.rows, slab.cols)); return (slab.perm[key] = argsort(axis === 'R' ? nm.r : nm.c, true)); }
  const td = slab.td || (slab.td = Num.topDirs(slab.data, slab.rows, slab.cols, 1, 16)); return (slab.perm[key] = argsort(axis === 'R' ? td.U[0] : td.V[0], false));
}
function pickState() {                                    // fall back to a state that this tensor carries
  const T = S.tensor; if (!T) return;
  if (Store.avail(T, S.field, S.stage)) return;
  const order = (S.sp.stages || []).slice().reverse().concat(Store.BENCH).map(x => x.id);
  if (S.field !== 'A') { const st = order.find(id => Store.avail(T, S.field, id)); if (st) { S.stage = st; return; } const st2 = order.find(id => Store.avail(T, 'D', id)); if (st2) { S.field = 'D'; S.stage = st2; return; } }
  S.field = 'A';
}
async function refresh() {
  const my = ++gen, sp = S.sp; if (!sp) return;
  if (!S.tensor) S.tensor = sp.tensors.find(T => T.rows > 1) || sp.tensors[0];
  if (S.tab === 'section' || S.tab === 'fabric') pickState();
  sync();
  try {
    const main = S.tab === 'section', mods = S.tab === 'models'; $('#modelsWrap').hidden = !mods; $('#secWrap').hidden = !main || mods; $('#auxWrap').hidden = main || mods; $('#auxWrap').classList.toggle('scroll', S.tab === 'atlas' || S.tab === 'compare'); S.pair = null;
    if (S.tab !== S._lastTab) { Stage.tabChanged(S._lastTab, S.tab); S._lastTab = S.tab; }
    if (mods) {
      S.slab = null; $('#facts').replaceChildren(); $('#texText').textContent = ''; clearCanvas($('#texture')); legend(null);
      busy('reading the model records'); await Models.draw($('#modelsWrap'), S, read); busy(null);
    } else if (S.tab === 'section' || S.tab === 'fabric') {
      const T = S.tensor; busy('reading ' + T.name);
      const slab = await Store.field(T, S.field, S.stage, async fr => { busy('reading ' + T.name + ' ' + Math.round(fr * 100) + '%'); await pause(); });
      if (my !== gen) return; let slab0 = main && S.denoise !== 'none' && !(S.field === 'X') ? Tune.denoise(slab, S.denoise) : slab, Tv = T; if (S.field === 'X') S.pair = { a: await Store.field(T, 'A', S.stage), b: await Store.field(T, 'B', S.stage) };
      if (main && S.sim !== 'none') { if (simOK(slab, S.sim)) { busy('comparing every pair'); await nextFrame(); await pause(); slab0 = simSlab(slab0, S.sim, S.centred); const ax = S.sim === 'R' ? T.axisR : T.axisC; Tv = Object.assign(Object.create(T), { axisR: ax, axisC: ax }); } else { S.sim = 'none'; say('Likeness between pairs is offered for up to 1,600 rows or columns of a matrix held whole.'); sync(); } }
      if (my !== gen) return; S.slab = slab0; S.viewT = Tv;
      if (main) { const slab = slab0; busy('arranging'); await nextFrame(); const pr = perm(slab, 'R', S.ordR), pc = perm(slab, 'C', S.ordC); Section.resize(); Section.set(slab, Tv, pr, pc, [S.ordR, S.ordC, S.sim, S.centred, S.denoise].join('|'), S.refit); S.refit = false; busy(null); Section.draw(); if (S.pendingLook) { Section.look(...S.pendingLook); S.pendingLook = null; } }
      else { busy('measuring the fabric'); await nextFrame(); const spec = await Store.spectrum(T, S.field, S.stage).catch(() => null), specD = S.field === 'A' && sp.stages.length ? await Store.spectrum(T, 'D', S.stage).catch(() => null) : null; if (my !== gen) return; busy(null); await Fabric.draw($('#cvAux'), S, T, slab, spec, specD, fabricRead); }
      facts(S.slab); legend(S.slab); texture(S.slab);
    } else {
      S.slab = null; $('#facts').replaceChildren(); $('#texText').textContent = ''; clearCanvas($('#texture')); legend(null);
      const Sx = Object.assign({}, S); if (String(S.stage).startsWith('syn:') || !sp.stages.length) { if (sp.stages.length) Sx.stage = sp.stages[sp.stages.length - 1].id; else Sx.field = 'A'; } if (Sx.field !== 'A') Sx.field = 'D';   // core and atlas show the original or a real second state
      if (S.tab === 'compare') await Compare.draw($('#cvAux'), S, S.tensor, busy, id => { S.stage = id; S.field = 'D'; S.tab = 'section'; S.light = 'plate'; S.thick = 0.1; S.plate = null; S.refit = true; refresh(); });
      else if (S.tab === 'core') await Core.draw($('#cvAux'), Sx, sp, coreRead, openTensor);
      else if (S.tab === 'block') await Block.draw($('#cvAux'), S, sp, S.blockFam, busy);
      else await Atlas.draw($('#cvAux'), Sx, sp, T => read(T ? T.name + '   ' + T.shape.join(' × ') + '   ' + fmtInt(T.numel) + ' weights' + (T.derived ? '   ' + T.derived : '') : ''), openTensor);
      busy(null);
    }
    caption(); Stage.after();
  } catch (e) { if (my === gen) { busy(null); say(e && e.message ? e.message : String(e)); } }
}
const clearCanvas = c => { const g = c.getContext('2d'); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, c.width, c.height); };
const read = t => { $('#readout').textContent = t || ' '; };
function openTensor(name) { const T = S.sp.byName.get(name); if (!T) return; S.tensor = T; S.cmpAt = null; S.tab = 'section'; S.plate = null; S.ordR = S.ordC = 'stored'; S.sim = 'none'; markList(); refresh(); }
// likeness between every pair of rows (or columns): cosines of W W' (or W'W). Unchanged by any renumbering or rotation of the other axis.
const simOK = (s, mode) => { const n = mode === 'R' ? s.rows : s.cols, m = mode === 'R' ? s.cols : s.rows; return !s.red && n >= 2 && n <= 1600 && n * n * m <= 5e9; };
function simSlab(s, mode, centred) {
  s.sim = s.sim || {}; const key = mode + (centred ? 'c' : ''); if (s.sim[key]) return s.sim[key];
  const { rows, cols } = s, n = mode === 'R' ? rows : cols, G = new Float64Array(n * n), out = new Float32Array(n * n);
  let data = s.data;
  if (centred) {                                          // Pearson: take out each row's (or column's) own mean first
    data = new Float32Array(s.data);
    if (mode === 'R') for (let i = 0; i < rows; i++) { let m = 0; for (let c = 0; c < cols; c++) m += data[i * cols + c]; m /= cols; for (let c = 0; c < cols; c++) data[i * cols + c] -= m; }
    else { const mu = new Float64Array(cols); for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) mu[c] += data[r * cols + c]; for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) data[r * cols + c] -= mu[c] / rows; }
  }
  if (mode === 'R') { for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let d = 0; const a = i * cols, b = j * cols; for (let c = 0; c < cols; c++) d += data[a + c] * data[b + c]; G[i * n + j] = d; } }
  else { for (let r = 0; r < rows; r++) { const b = r * cols; for (let i = 0; i < n; i++) { const w = data[b + i]; if (w === 0) continue; const gi = i * n; for (let j = 0; j <= i; j++) G[gi + j] += w * data[b + j]; } } }
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { const q = Math.sqrt(G[i * n + i] * G[j * n + j]), v = q > 0 ? G[i * n + j] / q : 0; out[i * n + j] = out[j * n + i] = v; }
  const o = { data: out, rows: n, cols: n, red: null, simOf: mode, centred: !!centred }; o.st = Num.stats(out); o.st.ref = Num.quant(o.st.abs, 0.99) || o.st.absmax || 1; return (s.sim[key] = o);
}

// ---- readouts ----------------------------------------------------------------------------------------------
function axisText(T, axis, idx, red) {
  const ax = axis === 0 ? T.axisR : T.axisC, nm = ax && ax.name ? ax.name : 'axis ' + axis;
  if (red) { const f = axis === 0 ? red.fr : red.fc; return nm + 's ' + Math.round(idx * f) + ' to ' + (Math.round((idx + 1) * f) - 1); }
  let s = nm + ' ' + idx;
  if (ax && ax.group) { const w = ax.part ? idx % ax.part : idx; s = (ax.part ? ax.parts[Math.floor(idx / ax.part)] + ', ' : '') + ax.groupName + ' ' + Math.floor(w / ax.group) + ', channel ' + (w % ax.group) + ' (' + idx + ')'; }
  const lab = Store.label(T, axis, idx); return lab ? s + ' ' + lab : s;
}
function hoverRead(c) {
  if (!c || !S.slab) return read('');
  const T = S.viewT || S.tensor, s = S.slab, parts = [];
  if (s.rows > 1) parts.push(axisText(T, 0, c.oi, s.red));
  parts.push(axisText(T, 1, c.oj, s.red));
  if (S.field === 'X' && S.pair && !s.simOf) { const i = c.oi * s.cols + c.oj; parts.push(c.v + ' of 32 bits changed'); parts.push(hexBits(bitsOf(S.pair.a.data[i])) + ' → ' + hexBits(bitsOf(S.pair.b.data[i]))); parts.push(fmtNum(S.pair.a.data[i], 7) + ' → ' + fmtNum(S.pair.b.data[i], 7)); return read(parts.join('   ·   ')); }
  parts.push((s.simOf ? (s.centred ? 'correlation ' : 'cosine ') : s.red ? 'strongest value ' : S.field === 'D' ? 'change ' : 'value ') + fmtNum(c.v, 7));
  if (!s.red && !s.simOf) parts.push(hexBits(bitsOf(c.v)));
  if (S.light === 'xpl' || S.light === 'plate') { const G = Paint.retard(S, s.st, c.v); parts.push('Γ ' + Math.round(G) + ' nm' + (G > 0 ? ', order ' + (Optics.ROMAN[Optics.order(G)] || 'high') : '')); }
  read(parts.join('   ·   '));
}
function coreRead(h) { read(h ? h.m.tensor + '   ' + h.m.how + '   ·   hidden dim ' + h.j + '   ·   ' + fmtNum(h.v, 5) + '   ·   ' + fmtNum(h.z, 3) + ' spreads from this track’s median' : ''); }
function fabricRead(h) {
  if (!h) return read(''); const c = h.c, s1 = Math.sqrt(c.m.l1), s2 = Math.sqrt(c.m.l2), bits = ['stretches in this plane ' + fmtNum(s1, 4) + ' and ' + fmtNum(s2, 4), 'ratio ' + fmtNum(s1 / (s2 || 1), 3), 'long axis at ' + (c.m.theta * 180 / Math.PI).toFixed(1) + '°'];
  if (h.row !== undefined) bits.unshift(axisText(S.tensor, 0, h.row, S.slab && S.slab.red));
  read(bits.join('   ·   '));
}
function facts(s) {
  const T = S.tensor, st = s.st, box = $('#facts'), rows = [], add = (k, v, chip) => rows.push([k, v, chip]);
  add('cells', fmtInt(st.n) + ' (' + s.rows + ' × ' + s.cols + ')' + (s.red ? ', each the strongest of a ' + fmtNum(s.red.fr, 3) + ' × ' + fmtNum(s.red.fc, 3) + ' block' : ''));
  add('lowest, highest', fmtNum(st.min, 4) + ', ' + fmtNum(st.max, 4)); add('mean, spread', fmtNum(st.mean, 3) + ', ' + fmtNum(st.sd, 4)); add('99% lie within', '±' + fmtNum(st.ref, 4));
  add(S.field === 'D' || S.field === 'X' ? 'unchanged exactly' : 'exactly zero', fmtPct(st.zeros / st.n, st.zeros && st.zeros / st.n < 0.01 ? 4 : 2)); add('tail weight (3 = bell curve)', fmtNum(st.kurt, 3));
  const mv = S.field !== 'A' && T.move && !s.simOf ? T.move[S.stage] : null; if (mv && mv.rel !== undefined) add('moved, share of length', fmtPct(mv.rel, 3));
  const sp1 = S.field === 'A' ? T.s1 : mv && mv.s1, sr = S.field === 'A' ? T.srank : mv && mv.srank; if (sp1 && !s.red && !s.simOf) add('largest stretch, stable rank', fmtNum(sp1, 4) + ', ' + fmtNum(sr, 3));
  box.replaceChildren(...rows.map(([k, v]) => el('div', { class: 'fact' }, el('span', { text: k }), el('b', { text: v }))));
}
function legend(s) {
  const cv = $('#legend'), { ctx, W, H } = Cv.fitTo(cv, cv.parentElement.clientWidth, 96), x0 = 8, w = W - 16, y0 = 50, h = 16; $('#legendNote').textContent = '';
  if (S.light === 'bits') { ctx.fillStyle = V('dim'); ['red: sign, exponent (8 bits)', 'green: last exponent bit, 7 fraction bits', 'blue: next 8 fraction bits', 'last 8 bits: in the readout and the saved raster'].forEach((t, i) => ctx.fillText(t, x0, 14 + i * 18)); return; }
  const hist = new Float32Array(Math.floor(w)); let top = 0;
  if (S.light === 'ppl') {
    for (let i = 0; i < hist.length; i++) { const u = i / (hist.length - 1) * 2 - 1, uq = Math.sign(u) * Paint.qT(Math.abs(u), S.res || 'full'), k = Math.round((uq + 1) / 2 * 1023) * 3; ctx.fillStyle = 'rgb(' + Optics.PPL[k] + ',' + Optics.PPL[k + 1] + ',' + Optics.PPL[k + 2] + ')'; ctx.fillRect(x0 + i, y0, 1, h); }
    const R = s ? s.st.ref / S.thick : 1; ctx.fillStyle = V('dim'); ctx.textBaseline = 'top'; ctx.textAlign = 'left'; ctx.fillText(S.scale === 'linear' ? fmtNum(-R, 3) : 'below 0', x0, y0 + h + 4); ctx.textAlign = 'center'; ctx.fillText('0', x0 + w / 2, y0 + h + 4); ctx.textAlign = 'right'; ctx.fillText(S.scale === 'linear' ? '+' + fmtNum(R, 3) : 'above 0', x0 + w, y0 + h + 4);
    if (s && S.scale === 'linear') { const n = s.data.length, stp = Math.max(1, Math.floor(n / 60000)); for (let i = 0; i < n; i += stp) { const b = Math.round((clamp(s.data[i] / R, -1, 1) + 1) / 2 * (hist.length - 1)); hist[b]++; } }
    $('#legendNote').textContent = S.scale === 'linear' ? 'Full colour at the size below which ' + (S.thick === 1 ? '99%' : 'most') + ' of the values lie' + (S.thick === 1 ? '.' : ', divided by the thickness.') : S.scale === 'log' ? 'Logarithmic in size.' : 'By rank: every shade covers the same number of values.';
  } else {
    const GM = S.light === 'strain' ? 1650 : Optics.GMAX;
    for (let i = 0; i < hist.length; i++) { const G = Math.round(Math.min(GM, Paint.qG(i / (hist.length - 1) * GM, S.res || 'full', S.light === 'strain' ? 3300 : 2200))) * 3; ctx.fillStyle = 'rgb(' + Optics.XPL[G] + ',' + Optics.XPL[G + 1] + ',' + Optics.XPL[G + 2] + ')'; ctx.fillRect(x0 + i, y0, 1, h); }
    ctx.fillStyle = V('dim'); ctx.textBaseline = 'top'; ctx.textAlign = 'center';
    for (let o = 0; o * 550 <= GM; o++) { const x = x0 + o * 550 / GM * w; ctx.fillRect(Math.round(x), y0 - 3, 1, h + 6); ctx.fillText(String(o * 550), clamp(x, x0 + 10, x0 + w - 14), y0 + h + 4); if ((o + 0.5) * 550 <= GM) ctx.fillText(Optics.ROMAN[o + 1], x0 + (o + 0.5) * 550 / GM * w, y0 + h + 16); }
    if (s && S.light !== 'strain') { const n = s.data.length, stp = Math.max(1, Math.floor(n / 60000)); for (let i = 0; i < n; i += stp) { const v = s.data[i]; if (v === 0) continue; hist[Math.round(clamp(Paint.retard(S, s.st, v) / GM, 0, 1) * (hist.length - 1))]++; } }
    $('#legendNote').textContent = S.light === 'strain' ? 'Retardation in nm from the stretch of each cell; orders I to III.' : 'Retardation in nm and its order. Bars: where this tensor’s values fall' + (S.light === 'plate' ? ' with the 550 nm plate added.' : '.');
  }
  for (let i = 1; i < hist.length - 1; i++) top = Math.max(top, hist[i]); if (!top) return;
  ctx.fillStyle = V('histo'); for (let i = 0; i < hist.length; i++) { const hh = Math.min(1, hist[i] / top) * (y0 - 8); if (hh > 0) ctx.fillRect(x0 + i, y0 - 3 - hh, 1, hh); }
}
function texture(s) {
  const cv = $('#texture'), { ctx, W, H } = Cv.fitTo(cv, cv.parentElement.clientWidth, 104), T = S.viewT || S.tensor, pr = perm(s, 'R', S.ordR), pc = perm(s, 'C', S.ordC), txt = $('#texText');
  const ser = [s.rows > 3 ? [T.axisR && T.axisR.name ? T.axisR.name : 'axis 0', Num.texture(s.data, s.rows, s.cols, pr, pc, 0)] : null, s.cols > 3 ? [T.axisC && T.axisC.name ? T.axisC.name : s.rows > 1 ? 'axis 1' : 'index', Num.texture(s.data, s.rows, s.cols, pr, pc, 1)] : null].filter(a => a && a[1]);
  if (!ser.length) { txt.textContent = 'Too small to test for order.'; return; }
  const x0 = 30, w = W - x0 - 10, y0 = 8, h = H - 30, maxLag = Math.max(...ser.map(a => a[1].lags[a[1].lags.length - 1] || 1)), ymax = Math.max(1.3, ...ser.flatMap(a => a[1].gam)), X = l => x0 + Math.log(l) / Math.log(Math.max(2, maxLag)) * w, Y = g => y0 + h - g / ymax * h;
  ctx.strokeStyle = V('line'); ctx.strokeRect(x0 + 0.5, y0 + 0.5, w, h); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x0, Math.round(Y(1)) + 0.5); ctx.lineTo(x0 + w, Math.round(Y(1)) + 0.5); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = V('faint'); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText('1', x0 - 5, Y(1)); ctx.fillText('0', x0 - 5, Y(0)); ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillText('1', x0, y0 + h + 4); ctx.fillText(String(maxLag) + ' cells apart', x0 + w - 34, y0 + h + 4);
  ser.forEach(([nm, t], i) => { ctx.strokeStyle = ctx.fillStyle = Cv.SERIES[i]; ctx.lineWidth = 2; ctx.beginPath(); t.lags.forEach((l, k) => { if (k) ctx.lineTo(X(l), Y(t.gam[k])); else ctx.moveTo(X(l), Y(t.gam[k])); }); ctx.stroke(); t.lags.forEach((l, k) => { ctx.beginPath(); ctx.arc(X(l), Y(t.gam[k]), 2, 0, 6.3); ctx.fill(); }); ctx.lineWidth = 1; });
  txt.replaceChildren(...ser.map(([nm, t], i) => { const real = Math.abs(t.r1) > Math.max(0.05, 5 * t.noise); return el('div', { class: 'tx' }, el('i', { style: 'background:' + Cv.SERIES[i] }), el('span', { text: 'along ' + nm + ': neighbours correlate ' + (t.r1 >= 0 ? '+' : '') + t.r1.toFixed(3) }), el('em', { class: real ? 'yes' : 'no', text: real ? 'ordered' : 'no order' })); }));
}
function caption() {
  const T = S.tensor, p = S.plate !== null ? PLATES[S.plate] : null, names = { ppl: 'plane light', xpl: 'crossed polars', plate: 'crossed polars with the λ plate', strain: 'strain light', bits: 'raw bits' }, sg = Store.stagesOf(S.sp).find(x => x.id === S.stage) || {}, st = sg.bench ? sg.label : S.sp.kind === 'file' ? 'second file' : 'after ' + sg.label;
  const what = S.field === 'A' ? 'original' : S.field === 'B' ? 'deformed (' + st + ')' : S.field === 'X' ? 'bits changed (' + st + ')' : 'change (' + st + ')';
  $('#capTitle').textContent = p ? 'Plate ' + p.n + '. ' + p.t : S.tab === 'core' ? 'Core' : S.tab === 'atlas' ? 'Atlas' : S.tab === 'block' ? 'Block' : S.tab === 'compare' ? 'Compare: ' + T.name : S.tab === 'models' ? 'Models: lineage, training response and answers compared' : T.name;
  $('#capText').textContent = p ? p.cap : S.tab === 'section' || S.tab === 'fabric' ? T.shape.join(' × ') + ', ' + what + ', ' + (S.tab === 'fabric' ? 'fabric' : names[S.light]) + (S.tab === 'section' && S.sim !== 'none' ? ', shown as the likeness between every pair of ' + (S.sim === 'R' ? 'rows' : 'columns') : '') + (T.derived ? '. ' + T.derived + '.' : '.') + (S.slab && S.slab.red && S.slab.red.thumb ? ' The sample set carries this matrix only as a 48 × 48 reduction (strongest value per block). Open the full weight file to see one weight per cell.' : S.slab && S.slab.red ? ' Too large to hold whole: each cell is the strongest value of a block.' : '')
    : S.tab === 'models' ? 'The provenance records: 4,153 models swept, and the 27 that took the full training and answer tests. Change the light, thickness and state on the right to recolour the pair matrix. Point at a cell for every distance of that pair; click a row for its card. Open-weight models only.' : S.tab === 'core' ? 'Every tensor that touches the shared hidden axis, top layer first. ' + what + ', ' + names[S.light === 'strain' ? 'xpl' : S.light] + '. Click a row to open that tensor.' : S.tab === 'compare' ? 'Every state this tensor can be shown in, beside the original, with the measures that tell the kinds of change apart. Click a row to open its change.' : S.tab === 'atlas' ? 'Every tensor of the specimen, families across and layers down, ' + (S.field === 'A' ? 'original' : 'change') + '. Click a tile to open it.' : 'One matrix through every layer, ' + what + '. Raise “hide the smallest” to see through the stack.';
}

// ---- controls ----------------------------------------------------------------------------------------------
function seg(id, key, onset) { $$('#' + id + ' button').forEach(b => b.addEventListener('click', () => { if (b.disabled) return; S[key] = b.dataset.v; S.plate = null; if (onset) onset(); refresh(); })); }
function sync() {
  const T = S.tensor, sp = S.sp, tabbed = S.tab === 'section' || S.tab === 'fabric';
  for (const [id, key] of [['light', 'light'], ['field', 'field'], ['tabs', 'tab']]) $$('#' + id + ' button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === S[key])));
  const all = Store.stagesOf(sp), flat = S.tab === 'core' || S.tab === 'atlas';
  $$('#field button').forEach(b => { const v = b.dataset.v; b.disabled = v !== 'A' && (flat ? v !== 'D' || !sp.stages.length : !(T && all.some(x => Store.avail(T, v, x.id)))); });
  const chip = x => el('button', { type: 'button', 'aria-pressed': String(x.id === S.stage), disabled: S.field === 'A' || (flat ? !!x.bench : !(T && Store.avail(T, S.field, x.id))), text: x.bench ? x.label : sp.kind === 'file' ? 'second file' : 'after ' + x.label, onclick: () => { S.stage = x.id; S.plate = null; refresh(); } });
  const sc = $('#stages'); sc.replaceChildren(...sp.stages.map(chip)); sc.hidden = !sp.stages.length; $('#noB').hidden = !!sp.stages.length; $('#benchStages').replaceChildren(...Store.BENCH.map(chip));
  const show = (id, on) => { $('#' + id).hidden = !on; };
  show('strainBox', S.light === 'strain' && S.tab === 'section'); show('scaleBox', S.light === 'ppl'); show('orderBox', S.tab === 'section'); show('blockBox', S.tab === 'block'); show('coreBox', S.tab === 'core'); show('fabBox', S.tab === 'fabric'); show('zoomBox', S.tab === 'section'); show('legendBox', S.tab !== 'fabric' && S.tab !== 'compare' && S.tab !== 'models'); show('texBox', tabbed); show('factBox', tabbed); $('#sim').value = S.sim;
  $('#thick').value = Math.log10(S.thick); $('#thickVal').textContent = '×' + fmtNum(S.thick, 2); $('#rot').value = S.rot; $('#rotVal').textContent = S.rot + '°'; $('#circ').checked = S.circular; $('#strainAxis').value = S.strainAxis;
  $('#hide').value = S.hide; $('#hideVal').textContent = S.hide ? 'smallest ' + S.hide + '%' : 'only exact zeros'; $('#scale').value = S.scale; $('#ordR').value = S.ordR; $('#ordC').value = S.ordC; $('#agg').value = S.agg; $('#guides').checked = S.guides;
  if (S.blockFam) $('#fam').value = S.blockFam; $('#az').value = S.blockAz; $('#tilt').value = S.blockTilt; $('#gap').value = S.blockGap; $('#coreLog').value = S.coreLog; $('#fabPlane').value = S.fabPlane; $('#fabA').value = S.fabA; $('#fabB').value = S.fabB; $('#fabCentre').checked = S.fabCentre; show('fabAxes', S.fabPlane === 'axes');
  $('#saveRaster').disabled = !(S.tab === 'section' && S.slab && !S.slab.red && S.slab.data.length <= 4e7);
  $('#plates').value = S.plate === null ? '' : String(S.plate);
  const LN = { ppl: 'Plane light', xpl: 'Crossed polars', plate: 'λ plate', strain: 'Strain', bits: 'Raw bits' }, FN = { A: 'Original', B: 'Deformed', D: 'Change', X: 'Bits changed' };
  $('#sumLight').textContent = (LN[S.light] || '') + ', ×' + fmtNum(S.thick, 2); $('#sumState').textContent = FN[S.field] || ''; $('#sumRes').textContent = S.res === 'full' ? 'full colour' : S.res + ' tones'; $('#sumView').textContent = { section: 'as stored', block: 'block', core: 'core', fabric: 'fabric', atlas: 'atlas', compare: 'compare', models: 'models' }[S.tab] || '';
  Stage.sync();
  $$('#res button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === String(S.res)))); $$('#themes button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === (document.documentElement.dataset.theme || 'pearl'))));
}
function markList() { $$('#list button').forEach(b => b.setAttribute('aria-current', String(S.tensor && b.dataset.name === S.tensor.name))); if (S.tensor) $('#sumSpec').textContent = S.tensor.name; }
// derived sections sorted by the filter that made them: a value filter picks out or reorders weights; a process filter
// computes new numbers from them; a reference is not from the weights at all
function filterKind(T) {
  if (T.phase !== 'prepared') return 'real';
  const n = T.name.toLowerCase();
  if (/count in the|fine-tune text/.test(n)) return 'ref';
  if (/cosine|similar|length|movement|moved|change/.test(n)) return 'process';
  return 'value';
}
const KINDS = { real: ['Real layers', 'as stored'], value: ['Value filters', 'pick out or reorder weights'], process: ['Process filters', 'compute from the weights'], ref: ['Reference', 'not from the weights'] };
const TAGS = { value: ['v', 'value'], process: ['p', 'process'], ref: ['x', 'reference'] };
function buildList() {
  const sp = S.sp, box = $('#list'), q = $('#filter').value.trim().toLowerCase(), groups = new Map(Object.keys(KINDS).map(k => [k, new Map()]));
  for (const T of sp.tensors) { if (q && !T.name.toLowerCase().includes(q)) continue; const k = filterKind(T), g = k !== 'real' ? '' : T.layer !== null && T.layer !== undefined ? 'Layer ' + T.layer : 'Tables and final rescaling', m = groups.get(k); if (!m.has(g)) m.set(g, []); m.get(g).push(T); }
  const kids = [];
  for (const [k, sub] of groups) {
    const n = Array.from(sub.values()).reduce((a, l) => a + l.length, 0); if (!n) continue;
    kids.push(el('h3', null, KINDS[k][0], el('small', { text: KINDS[k][1] })));
    for (const [g, list] of sub) {
      if (g) kids.push(el('h4', { text: g }));
      for (const T of list) { const a = Store.avail(T, 'A'); kids.push(el('button', { type: 'button', 'data-name': T.name, title: T.name + (T.derived ? ': ' + T.derived : ''), onclick: () => openTensor(T.name) }, TAGS[k] ? el('span', { class: 'tag ' + TAGS[k][0], text: TAGS[k][1] }) : el('i', { class: a === 'full' ? 'dot full' : 'dot' }), el('span', { class: 'nm', text: T.layer !== null && T.layer !== undefined && sp.kind === 'sample' ? T.family : T.name }), el('span', { class: 'sh', text: T.shape.join('×') || '1' }))); }
    }
  }
  if (!kids.length) kids.push(el('p', { class: 'dim', text: 'No tensor matches.' }));
  box.replaceChildren(...kids); markList();
}
function composition() {
  const sp = S.sp, order = ['embedding', 'attention', 'MLP', 'rescaling', 'other'], col = { embedding: '#3987E5', attention: '#D95926', MLP: '#18A999', rescaling: '#B76CD9', other: '#8a8f98' }, tot = sp.nWeights || 1, bar = $('#compBar'), key = $('#compKey');
  bar.replaceChildren(...order.filter(k => sp.comp[k]).map(k => el('i', { style: 'background:' + col[k] + ';flex:' + Math.max(0.004, sp.comp[k] / tot), title: k })));
  key.replaceChildren(...order.filter(k => sp.comp[k]).map(k => el('span', null, el('i', { style: 'background:' + col[k] }), k + ' ' + fmtPct(sp.comp[k] / tot, sp.comp[k] / tot < 0.01 ? 2 : 1))));
  // ternary: embedding, attention, MLP, as a rock is plotted by three end members
  const cv = $('#tern'), { ctx, W, H } = Cv.fitTo(cv, cv.parentElement.clientWidth, 150), side = Math.min(W - 70, (H - 34) * 2 / Math.sqrt(3)), x0 = (W - side) / 2, yb = H - 18, P = (e, a, m) => { const s = e + a + m || 1; return [x0 + side * (m / s + 0.5 * e / s), yb - side * Math.sqrt(3) / 2 * e / s]; };
  ctx.strokeStyle = V('faint'); ctx.beginPath(); const A = P(0, 1, 0), B = P(0, 0, 1), C = P(1, 0, 0); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.lineTo(C[0], C[1]); ctx.closePath(); ctx.stroke();
  ctx.fillStyle = V('dim'); ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText('embedding', C[0], C[1] - 3); ctx.textBaseline = 'top'; ctx.textAlign = 'right'; ctx.fillText('attention', A[0] + 14, A[1] + 4); ctx.textAlign = 'left'; ctx.fillText('MLP', B[0] - 8, B[1] + 4);
  const fam = [['small', 12, 768], ['medium', 24, 1024], ['large', 36, 1280], ['XL', 48, 1600]].map(([nm, L, d]) => [nm, P(50257 * d + 1024 * d, L * (4 * d * d + 4 * d), L * (8 * d * d + 5 * d))]);
  ctx.strokeStyle = V('faint'); ctx.beginPath(); fam.forEach(([, p], i) => { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); ctx.stroke();
  ctx.fillStyle = V('faint'); ctx.textBaseline = 'middle'; fam.forEach(([nm, p], i) => { ctx.beginPath(); ctx.arc(p[0], p[1], 2.5, 0, 6.3); ctx.fill(); if (i === 0) { ctx.textAlign = 'left'; ctx.fillText('GPT-2 small', p[0] + 10, p[1] - 4); } if (i === 3) { ctx.textAlign = 'right'; ctx.fillText('XL', p[0] - 7, p[1] - 2); } });
  const me = P(sp.comp.embedding || 0, sp.comp.attention || 0, sp.comp.MLP || 0); ctx.strokeStyle = V('accent'); ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(me[0], me[1], 5.5, 0, 6.3); ctx.stroke(); ctx.lineWidth = 1;
}
function setSpecimen(sp) {
  surveyRun++; S.sp = sp; S.tensor = sp.tensors.find(T => T.name === 'wpe.weight') || sp.tensors.slice().sort((a, b) => (b.rows > 1) - (a.rows > 1) || a.numel - b.numel).find(T => T.rows > 1 && T.numel >= 4096) || sp.tensors.find(T => T.rows > 1) || sp.tensors[0];
  S.field = 'A'; S.stage = sp.stages.length ? sp.stages[sp.stages.length - 1].id : 'syn:f16'; S.cmpAt = null; S.ordR = S.ordC = 'stored'; S.plate = null; S.slab = null;
  const fams = Array.from(sp.families).filter(([, v]) => v[0].rows > 1 && v.length > 1); S.blockFam = (fams.find(([k]) => /attn\.c_proj\.weight|o_proj|out_proj/.test(k)) || fams[0] || [null])[0];
  $('#fam').replaceChildren(...fams.map(([k, v]) => el('option', { value: k, text: k.replace(/^\*\./, '') + ' (' + v[0].rows + '×' + v[0].cols + ')' })));
  $('#spName').textContent = sp.title; $('#spMeta').textContent = fmtInt(sp.nWeights) + ' weights · ' + fmtInt(sp.tensors.filter(T => T.phase !== 'prepared').length) + ' tensors' + (sp.note ? ' · ' + sp.note : '');
  $('#plates').hidden = sp.kind !== 'sample'; $('#useSample').hidden = sp.kind === 'sample' || !!sp.repo; $('#spName').hidden = sp.kind === 'sample' || !!sp.repo; if (sp.kind === 'sample') { S.modelId = 'sample'; } $('#model').value = S.modelId; $('#openB').hidden = sp.kind !== 'file' || !sp.fileA || !!sp.tensors[0].mem; $('#surveyBox').hidden = true;
  composition(); buildList();
}
async function runSurvey() {
  const sp = S.sp, my = ++surveyRun, box = $('#surveyBox'), bar = $('#surveyBar'); if (sp.kind !== 'file' || sp.tensors[0].mem) return;
  box.hidden = false; $('#surveyGo').hidden = true; let last = 0;
  const ok = await Store.surveyAll(sp, (fr, T) => { bar.style.width = (100 * fr).toFixed(1) + '%'; $('#surveyText').textContent = 'Logging the whole file: ' + Math.round(100 * fr) + '%'; if (S.tab !== 'section' && S.tab !== 'fabric' && performance.now() - last > 1500) { last = performance.now(); refresh(); } }, () => my !== surveyRun || S.sp !== sp).catch(e => { say(e.message); return false; });
  if (ok && S.sp === sp) { $('#surveyText').textContent = 'Whole file logged: ' + fmtInt(sp.tensors.length) + ' tensors.'; bar.style.width = '100%'; buildList(); if (S.tab !== 'section' && S.tab !== 'fabric') refresh(); else facts(S.slab); }
}
async function openFiles(files, second) {
  const f = files && files[0]; if (!f) return;
  try {
    busy('opening ' + f.name);
    if (second) { const n = await Store.attachB(S.sp, f); say(fmtInt(n) + ' tensors matched by name and shape. Choose “change” to see the deformation.'); S.stage = 'B'; S.field = 'D'; buildList(); }
    else { S.modelId = 'file'; setSpecimen(await Store.openFile(f)); }
    busy(null); await refresh();
    if (S.sp.kind === 'file' && !S.sp.tensors[0].mem) { if (f.size <= 2.5e9 || second) runSurvey(); else { $('#surveyBox').hidden = false; $('#surveyGo').hidden = false; $('#surveyText').textContent = 'Atlas and core need one pass over the file (' + fmtBytes(S.sp.fileA.size) + ').'; } }
  } catch (e) { busy(null); say(e && e.message ? e.message : String(e)); }
}
async function save(blob, filename) {
  try {
    if (window.claude && window.claude.use) { const d = await Promise.race([window.claude.use('downloads'), new Promise(r => setTimeout(() => r(null), 5000))]); if (!d) return say('Saving files is not available in this view.'); await d.save({ filename, data: blob }); return say('Saved ' + filename + '.'); }
    const a = el('a', { href: URL.createObjectURL(blob), download: filename }); document.body.append(a); a.click(); a.remove(); say('Saved ' + filename + '.');
  } catch (e) { say(e && e.code === 'declined' ? 'Not saved.' : 'The file could not be saved here' + (e && e.message ? ': ' + e.message : '.')); }
}
const fileStem = () => (S.tensor ? S.tensor.name : 'weights').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 80) || 'weights';
function applyPlate(i) {
  const p = PLATES[i], set = p.set; Object.assign(S, { thick: 1, rot: 0, circular: false, hide: 0, scale: 'linear', ordR: 'stored', ordC: 'stored', fabCentre: false, fabPlane: 'pc', strainAxis: 'both', sim: 'none', cmpAt: null });
  for (const [k, v] of Object.entries(set)) { if (k === 'tensor') { const T = S.sp.byName.get(v); if (T) S.tensor = T; } else S[k] = v; }
  S.plate = i; S.pendingLook = p.look || null; S.refit = true; markList(); refresh();
}
function boot() {
  $('#plates').replaceChildren(el('option', { value: '', text: 'Example plates' }), ...PLATES.map((p, i) => el('option', { value: String(i), text: p.n + '. ' + p.t })));
  $('#plates').addEventListener('change', e => { if (e.target.value !== '') applyPlate(Number(e.target.value)); });
  seg('res', 'res');
  $$('#themes button').forEach(b => b.addEventListener('click', () => { document.documentElement.dataset.theme = b.dataset.v; try { localStorage.setItem('wp-theme', b.dataset.v); } catch (e) { /* storage may be unavailable */ } sync(); if (S.slab) { legend(S.slab); texture(S.slab); } composition(); }));
  Section.init($('#cvMain'), $('#cvOver'), S, hoverRead);
  seg('light', 'light'); seg('field', 'field'); seg('tabs', 'tab');
  const on = (id, ev, fn) => $('#' + id).addEventListener(ev, e => { fn(e.target); S.plate = null; refresh(); });
  on('thick', 'input', t => { S.thick = Math.pow(10, Number(t.value)); }); on('rot', 'input', t => { S.rot = Number(t.value); }); on('circ', 'change', t => { S.circular = t.checked; }); on('strainAxis', 'change', t => { S.strainAxis = t.value; }); on('hide', 'input', t => { S.hide = Number(t.value); });
  on('scale', 'change', t => { S.scale = t.value; }); on('ordR', 'change', t => { S.ordR = t.value; }); on('ordC', 'change', t => { S.ordC = t.value; }); on('agg', 'change', t => { S.agg = t.value; }); on('guides', 'change', t => { S.guides = t.checked; }); on('sim', 'change', t => { S.sim = t.value; S.ordR = S.ordC = 'stored'; S.refit = true; }); on('centred', 'change', t => { S.centred = t.checked; }); on('denoise', 'change', t => { S.denoise = t.value; }); on('scalebar', 'change', t => { S.scalebar = t.checked; });
  on('fam', 'change', t => { S.blockFam = t.value; }); on('az', 'input', t => { S.blockAz = Number(t.value); }); on('tilt', 'input', t => { S.blockTilt = Number(t.value); }); on('gap', 'input', t => { S.blockGap = Number(t.value); }); on('coreLog', 'change', t => { S.coreLog = t.value; });
  on('fabPlane', 'change', t => { S.fabPlane = t.value; }); on('fabA', 'change', t => { S.fabA = Number(t.value) || 0; }); on('fabB', 'change', t => { S.fabB = Number(t.value) || 0; }); on('fabCentre', 'change', t => { S.fabCentre = t.checked; });
  $('#filter').addEventListener('input', buildList);
  $('#zFit').addEventListener('click', () => { Section.fit(); Section.request(); }); $('#zOne').addEventListener('click', () => Section.unit()); $('#zIn').addEventListener('click', () => Section.zoom(1.6)); $('#zOut').addEventListener('click', () => Section.zoom(1 / 1.6));
  $('#openA').addEventListener('click', () => $('#fileA').click()); $('#openB').addEventListener('click', () => $('#fileB').click());
  $('#fileA').addEventListener('change', e => { openFiles(e.target.files, false); e.target.value = ''; }); $('#fileB').addEventListener('change', e => { openFiles(e.target.files, true); e.target.value = ''; });
  $('#useSample').addEventListener('click', async () => { try { setSpecimen(await Store.loadSample()); applyPlate(0); } catch (e) { say(e.message); } });
  $('#surveyGo').addEventListener('click', runSurvey);
  const drop = $('#stage'); ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); })); ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => { const fs = e.dataTransfer && e.dataTransfer.files; if (fs && fs.length) openFiles(fs, e.shiftKey && S.sp && S.sp.kind === 'file'); });
  $('#saveView').addEventListener('click', () => { const c = S.tab === 'section' ? Section.canvas() : $('#cvAux'); c.toBlob(b => { if (b) save(b, fileStem() + '_' + S.tab + '.png'); }, 'image/png'); });
  $('#saveRaster').addEventListener('click', async () => { const s = S.slab; if (!s || s.red) return; busy('packing the raster'); await nextFrame(); try { const b = await Png.encodeFloat(s.data, s.rows, s.cols, { name: S.tensor.name + (S.field === 'A' ? '' : S.field === 'D' ? ' (change)' : ' (deformed)'), dtype: 'F32', source: S.sp.title }); busy(null); save(b, fileStem() + '_weights.png'); } catch (e) { busy(null); say(e.message); } });
  let rs = 0; new ResizeObserver(() => { clearTimeout(rs); rs = setTimeout(() => { if (S.sp) { if (S.tab === 'section') { Section.resize(); Section.request(); } else refresh(); if (S.slab) { legend(S.slab); texture(S.slab); } composition(); } }, 120); }).observe($('#stage'));
  document.addEventListener('keydown', e => { if (S.tab !== 'section' || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return; const v = Section.view, st = e.shiftKey ? 1 : 60 / v.k; if (e.key === 'ArrowLeft') v.x -= st; else if (e.key === 'ArrowRight') v.x += st; else if (e.key === 'ArrowUp') v.y -= st; else if (e.key === 'ArrowDown') v.y += st; else if (e.key === '+' || e.key === '=') return Section.zoom(1.4); else if (e.key === '-') return Section.zoom(1 / 1.4); else return; e.preventDefault(); Section.request(); });
  Stage.boot();
  Store.loadSample().then(sp => { setSpecimen(sp); applyPlate(0); Stage.hero(sp); }).catch(e => { busy(null); say(e.message + ' You can still open a weight file from this computer.'); });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
