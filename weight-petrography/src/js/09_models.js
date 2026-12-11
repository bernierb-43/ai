// ---- models: the cross-model comparison, from the provenance records (d/models.json) ------------------------------
// Open-weight models only. Families come from the angle of each model's weights to the nearest root model (45 degrees).
// Pair distances: weights (top-32 stretches, w99 scale; both unchanged by renumbering units) and answers (lists of ten
// numbers: exact probabilities on 200 shared lists, or 400 sampled lists each). Colours follow the instrument's light.
const Models = (() => {
  let D = null, sel = 0, metric = 'stretch', hover = null, view = 'pairs';
  const MET = {
    stretch: ['Weights: stretches', 'relative distance of the 32 largest stretches of each matrix, averaged over matrices of the same name and shape'],
    scale: ['Weights: scale', 'mean |log₂ ratio| of w₉₉ (the thickness reference) over matrices of the same name and shape'],
    exact: ['Answers: exact', 'symmetric difference of the two models\' probabilities for each next number on 200 shared lists, bits per answer'],
    sampled: ['Answers: sampled', 'how differently 400 sampled lists of each model end (last three answers, tenths of the range), bits'] };
  const P7 = ['all', 'tokens', 'positions', 'attention', 'mlp', 'norms', 'last2'], TH = ['time', 'space', 'persona', 'numbers', 'control'];
  const short = n => n.split('/').pop().replace(/-gpt2|gpt2-|_gpt2/g, '').slice(0, 24) || n;
  async function load() { if (D) return D; const r = await fetch('d/models.json'); if (!r.ok) throw new Error('Could not load the model records (status ' + r.status + ').'); D = await r.json(); order(); return D; }
  function order() {                                       // rows grouped by family, largest family first, then by angle to the root
    const sz = {}; D.models.forEach(m => { sz[m.family] = (sz[m.family] || 0) + 1; });
    D.ord = D.models.map((m, i) => i).sort((a, b) => { const A = D.models[a], B = D.models[b]; return (sz[B.family] - sz[A.family]) || A.family.localeCompare(B.family) || ((A.root_deg || 0) - (B.root_deg || 0)); });
    D.idx = {}; D.names.forEach((n, i) => { D.idx[n] = i; });
  }
  // a colour for a distance, in the instrument's light: v / ref is the value in units of the matrix's 99th percentile
  function colour(v, ref, S) {                             // ref: a value of 1 lands at w99; negative values allowed (theme matrix)
    if (v === null || v === undefined || !isFinite(v)) return 'rgb(27,32,40)';
    const t = S.thick || 1, X = Optics.XPL, P = Optics.PPL, u = v / ref;
    if (S.light === 'xpl' || S.light === 'plate') { let G = S.light === 'plate' ? Math.abs(550 + 1100 * t * u) : 1100 * t * Math.abs(u); G = clamp(Paint.qG(G, S.res || 'full', 2200), 0, Optics.GMAX) | 0; return 'rgb(' + X[G * 3] + ',' + X[G * 3 + 1] + ',' + X[G * 3 + 2] + ')'; }
    const w = clamp(t * u, -1, 1), i = (clamp(511.5 + 511.5 * Math.sign(w) * Paint.qT(Math.abs(w), S.res || 'full'), 0, 1023) | 0) * 3; return 'rgb(' + P[i] + ',' + P[i + 1] + ',' + P[i + 2] + ')';
  }
  // distances span four decades (relatives 0.001, strangers 1), so the pair matrix is coloured on a log scale:
  // u = (log v - log lo) / (log hi - log lo), lo and hi the 2nd and 99th percentiles of the off-diagonal values
  function logScale(M) {
    const a = []; M.forEach((r, i) => r.forEach((v, j) => { if (i < j && v !== null && isFinite(v) && v > 0) a.push(v); })); a.sort((x, y) => x - y);
    if (!a.length) return v => v; const lo = Math.log10(a[Math.floor(0.02 * (a.length - 1))]), hi = Math.log10(a[Math.floor(0.99 * (a.length - 1))]);
    const f = v => (v === null || !isFinite(v) ? null : v <= 0 ? 0 : clamp((Math.log10(v) - lo) / (hi - lo || 1), 0, 1)); f.lo = Math.pow(10, lo); f.hi = Math.pow(10, hi); return f;
  }
  const q99 = M => { const a = []; M.forEach((r, i) => r.forEach((v, j) => { if (i < j && v !== null && isFinite(v)) a.push(v); })); a.sort((x, y) => x - y); return a.length ? a[Math.floor(0.99 * (a.length - 1))] || 1 : 1; };
  const fmt = v => (v === null || v === undefined || !isFinite(v) ? 'n/a' : v < 0.001 ? v.toExponential(1) : v.toFixed(v < 0.1 ? 4 : 3));
  let sideOpen = true, lastWrap = null, lastS = null, lastRead = null;
  // the text sits in a fold-away sidebar, so the plot can take the width
  const aside = (title, body) => { const d = el('details', { class: 'mside', open: sideOpen ? '' : null }, el('summary', { text: title }), body); d.addEventListener('toggle', () => { if (d.open !== sideOpen) { sideOpen = d.open; draw(lastWrap, lastS, lastRead); } }); return d; };
  const howTo = (text, label = 'How to read it') => el('details', { class: 'fold' }, el('summary', { text: label }), el('p', { class: 'note', text }));
  function canvasFor(box, w, h) { const c = el('canvas'); const dpr = Math.min(2, window.devicePixelRatio || 1); c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); c.style.width = w + 'px'; c.style.height = h + 'px'; const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.font = '11px "IBM Plex Mono", monospace'; box.append(c); return [c, g]; }

  function summary(box) {
    const s = D.summary, L = s.lineage, read = Object.values(L).reduce((a, b) => a + b, 0);
    const chips = [['models swept', fmtInt(s.models)], ['read', fmtInt(read)], ['descendants', fmtInt(L.descendant || 0)], ['unrelated', fmtInt(L.unrelated || 0)], ['identical', fmtInt(L.identical || 0)], ['between (45°–80°)', fmtInt(L.distant || 0)], ['passed through 16-bit', fmtInt(s.f16)]];
    box.append(el('div', { class: 'mchips' }, ...chips.map(([k, v]) => el('div', {}, el('b', { text: v }), el('span', { text: k })))));
    // angle of every read model's blocks to its reference: the valley between relatives and strangers
    const W = Math.min(760, box._w), H = 120, [c, g] = canvasFor(box, W, H), e = s.edges, h = s.hist, x0 = 34, w0 = W - x0 - 8, top = Math.max(...h);
    const X = d => x0 + d / 90.5 * w0, Y = n => 96 - 80 * Math.sqrt(n / top);
    g.fillStyle = '#9c988d'; g.textBaseline = 'top'; g.fillText('angle of each model\'s blocks to its reference (bar height: square root of the count)', x0, 0);
    h.forEach((n, i) => { const a = X(e[i]), b = Math.max(a + 2, X(e[i + 1]) - 1); g.fillStyle = e[i] < 45 ? '#5aa0d8' : e[i] < 80 ? '#d86a9a' : '#9c988d'; g.fillRect(a, Y(n), b - a, 96 - Y(n)); g.fillStyle = '#e9e4d8'; g.textAlign = 'center'; if (b - a > 10 || n < 200) g.fillText(fmtInt(n), (a + b) / 2, Y(n) - 13); });
    g.strokeStyle = '#2d3239'; g.beginPath(); g.moveTo(x0, 96.5); g.lineTo(x0 + w0, 96.5); g.stroke(); g.fillStyle = '#9c988d'; g.textAlign = 'center';
    [0, 15, 30, 45, 60, 80, 90].forEach(d => g.fillText(d + '°', X(d), 100));
    box.append(howTo('Blue: relatives (under 45°). Grey: no relation found (chance sits at 88.7° to 90.3°). Pink: the thin valley between, 64 models, most of them from two accounts. ' + fmtInt(h.slice(-4, -1).reduce((a, b) => a + b, 0)) + ' "unrelated" models sit at 80° to 89.5°, below chance: their lineage is not settled.'));
  }

  function matrix(box, S, read, pick) {
    const M = D.mats[metric], L = logScale(M), n = D.ord.length, lab = 150, cell = clamp(Math.floor(Math.min(box._w - lab - 10, box._h - lab - 8) / n), 8, 40), W = lab + n * cell + 10, H = lab + n * cell + 6;
    const [c, g] = canvasFor(box, W, H);
    D.ord.forEach((a, i) => D.ord.forEach((b, j) => { g.fillStyle = a === b ? '#0d0f12' : colour(L(M[a][b]), 1, S); g.fillRect(lab + j * cell, lab + i * cell, cell - 1, cell - 1); }));
    g.textBaseline = 'middle';
    D.ord.forEach((a, i) => {
      const m = D.models[a]; g.fillStyle = a === sel ? '#d86a9a' : m.answers ? '#e9e4d8' : '#9c988d'; g.textAlign = 'right'; g.fillText(short(m.name), lab - 6, lab + i * cell + cell / 2);
      g.save(); g.translate(lab + i * cell + cell / 2, lab - 6); g.rotate(-Math.PI / 2); g.textAlign = 'left'; g.fillText(short(m.name), 0, 0); g.restore();
    });
    // family boundaries
    g.strokeStyle = '#e9e4d8'; g.lineWidth = 1.5; let s0 = 0;
    for (let i = 1; i <= n; i++) if (i === n || D.models[D.ord[i]].family !== D.models[D.ord[s0]].family) { if (i - s0 > 1) g.strokeRect(lab + s0 * cell - 0.5, lab + s0 * cell - 0.5, (i - s0) * cell, (i - s0) * cell); s0 = i; }
    const k = D.ord.indexOf(sel); if (k >= 0) { g.strokeStyle = '#d86a9a'; g.strokeRect(lab - 0.5, lab + k * cell - 0.5, n * cell, cell); }
    const at = e => { const r = c.getBoundingClientRect(), i = Math.floor((e.clientY - r.top - lab) / cell), j = Math.floor((e.clientX - r.left - lab) / cell); return i >= 0 && j >= 0 && i < n && j < n ? [D.ord[i], D.ord[j]] : null; };
    c.addEventListener('mousemove', e => { const p = at(e); if (!p) return read(''); const [a, b] = p, A = D.models[a], B = D.models[b], m = k2 => fmt(D.mats[k2][a][b]);
      read(short(A.name) + ' × ' + short(B.name) + (A.family === B.family ? '   same family' : '   different families') + '   stretches ' + m('stretch') + '   scale ' + m('scale') + '   answers exact ' + m('exact') + '   sampled ' + m('sampled')); });
    c.addEventListener('click', e => { const p = at(e); if (p) pick(p[0]); });
    box.append(howTo(MET[metric][1] + '. Colour: the instrument\'s light (steps 2 to 4) on a log scale, from ' + fmt(L.lo) + ' (dark) to ' + fmt(L.hi) + ' (w₉₉). Outlined: families. Grey names: no answers (other vocabulary). Point at a cell for every distance; click a row for its card.'));
  }

  function scatter(box, read) {
    const W = Math.min(900, box._w), H = Math.round(W * 0.62), [c, g] = canvasFor(box, W, H), x0 = 46, y0 = 14, w0 = W - x0 - 12, h0 = H - y0 - 42, pts = [];
    D.names.forEach((a, i) => D.names.forEach((b, j) => { if (i < j) { const x = D.mats.stretch[i][j], y = D.mats.exact[i][j]; if (x !== null && y !== null) pts.push([x, y, i, j]); } }));
    const lx = v => Math.log10(Math.max(v, 1e-4)), xs = pts.map(p => lx(p[0])), ys = pts.map(p => p[1]), xa = Math.min(...xs) - 0.1, xb = Math.max(...xs) + 0.1, yb = Math.max(...ys) * 1.05;
    const X = v => x0 + (lx(v) - xa) / (xb - xa) * w0, Y = v => y0 + h0 - v / yb * h0;
    g.strokeStyle = '#2d3239'; g.strokeRect(x0 + 0.5, y0 + 0.5, w0, h0); g.fillStyle = '#9c988d'; g.textAlign = 'center'; g.textBaseline = 'top';
    for (let d = Math.ceil(xa); d <= xb; d++) { g.fillText(d === 0 ? '1' : '10' + (d < 0 ? '⁻' + '⁰¹²³⁴⁵⁶⁷⁸⁹'[-d] : '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]), X(Math.pow(10, d)), y0 + h0 + 4); }
    g.fillText('weights: stretch distance (log)', x0 + w0 / 2, y0 + h0 + 20); g.save(); g.translate(12, y0 + h0 / 2); g.rotate(-Math.PI / 2); g.fillText('answers: exact distance, bits', 0, -4); g.restore();
    g.textAlign = 'right'; g.textBaseline = 'middle'; const ys_ = niceStep(yb, 5); for (let v = 0; v <= yb; v += ys_) g.fillText(String(+v.toFixed(2)), x0 - 5, Y(v));
    pts.forEach(([x, y, i, j]) => { const A = D.models[i], B = D.models[j], st = /stanford-crfm/.test(A.name) && /stanford-crfm/.test(B.name); g.fillStyle = A.family === B.family ? '#5aa0d8' : st ? '#d48a22' : 'rgba(233,228,216,0.45)'; g.beginPath(); g.arc(X(x), Y(y), A.family === B.family || st ? 3.2 : 2.4, 0, 7); g.fill(); });
    c.addEventListener('mousemove', e => { const r = c.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top; let best = null, bd = 64; pts.forEach(p => { const d = (X(p[0]) - mx) ** 2 + (Y(p[1]) - my) ** 2; if (d < bd) { bd = d; best = p; } }); read(best ? short(D.models[best[2]].name) + ' × ' + short(D.models[best[3]].name) + '   stretches ' + fmt(best[0]) + '   answers ' + fmt(best[1]) + ' bits' : ''); });
    const s = D.stats;
    box.append(el('p', { class: 'note' }, el('span', { style: 'color:#5aa0d8', text: '● ' }), 'same family  ', el('span', { style: 'color:#d48a22', text: '● ' }), 'Stanford siblings (one recipe, five random starts)  ● other pairs. Rank correlation, answers against stretches: ' + s.exact_stretch.rho + ' (p ' + s.exact_stretch.p + ', ' + s.exact_stretch.n + ' pairs).'));
  }

  function table(box, pick) {
    const t = el('table', { class: 'mtab' }), head = el('tr', {}, ...['model', 'family', 'angle to root', 'layers × width', 'steps to 1 bit', 'answers', 'numbers used'].map(x => el('th', { text: x })));
    t.append(head);
    D.ord.forEach(i => {
      const m = D.models[i], tr = el('tr', { class: i === sel ? 'on' : '', onclick: () => pick(i) });
      const steps = el('td', {}, el('div', { class: 'bars' }, ...P7.map(p => { const v = m.steps[p]; const h = v ? Math.min(1, v[0] / 20) : 0; return el('i', { title: p + ': ' + (v ? v[0] + (v[1] ? '' : ' (not reached)') : 'n/a'), style: 'height:' + Math.max(2, 22 * h) + 'px;background:' + (v && !v[1] ? '#d86a9a' : '#5aa0d8') }); })));
      const hc = el('canvas', { width: 100, height: 22 }); if (m.hist) { const g = hc.getContext('2d'), mx = Math.max(...m.hist); m.hist.forEach((v, k) => { g.fillStyle = '#e9e4d8'; g.fillRect(k, 22 - 21 * v / mx, 1, 21 * v / mx); }); }
      tr.append(el('td', { text: m.name }), el('td', { text: m.family.startsWith('own:') ? 'own line' : m.family }), el('td', { text: m.root_deg === null ? '' : m.root_deg.toFixed(m.root_deg < 1 ? 3 : 1) + '°' }), el('td', { text: (m.layers || '?') + ' × ' + (m.width || '?') }), steps,
        el('td', { text: m.answers ? m.bits.toFixed(2) + ' · ' + Math.round(100 * m.mass) + '%' : m.mass !== null ? 'excluded (' + (100 * m.mass).toFixed(1) + '% on format)' : 'other vocabulary' }), el('td', {}, m.hist ? hc : ''));
      t.append(tr);
    });
    box.append(el('div', { class: 'mtabwrap' }, t), howTo('Steps to 1 bit: seven bars, for training everything, then the token table, position table, attention, MLP, LayerNorm and the last two layers alone; each shows how many training steps that part needs to gain one bit on the token-number loads (bars to 20 steps; pink = not reached in 48). Answers: bits per answer of its own lists, and the share of probability it puts on answering with a number. Numbers used: how often each of 1 to 100 appears in its 400 lists.'));
  }

  function card(box, S) {
    const m = D.models[sel], i = sel, near = D.names.map((n, j) => [j, D.mats.exact[i][j], D.mats.stretch[i][j]]).filter(x => x[0] !== i);
    const byW = near.filter(x => x[2] !== null).sort((a, b) => a[2] - b[2]).slice(0, 4), byA = near.filter(x => x[1] !== null).sort((a, b) => a[1] - b[1]).slice(0, 4);
    const li = (x, k) => el('li', {}, el('b', { text: short(D.models[x[0]].name) }), ' ' + fmt(x[k]) + (D.models[x[0]].family === m.family ? ' · same family' : ''));
    box.append(el('h3', { text: m.name }), el('p', { class: 'note', text: 'family ' + (m.family.startsWith('own:') ? 'its own line' : m.family) + (m.root_deg !== null ? ' · ' + m.root_deg.toFixed(3) + '° from ' + m.root : '') + (m.declared ? ' · declares ' + m.declared : '') + (m.f16 ? ' · passed through 16-bit floats' : '') + (m.downloads ? ' · ' + fmtInt(m.downloads) + ' downloads' : '') }),
      el('div', { class: 'mnear' }, el('div', {}, el('h4', { text: 'nearest by weights (stretches)' }), el('ol', {}, ...byW.map(x => li(x, 2)))), el('div', {}, el('h4', { text: 'nearest by answers (bits)' }), byA.length ? el('ol', {}, ...byA.map(x => li(x, 1))) : el('p', { class: 'note', text: 'No answers: ' + (m.mass !== null ? 'almost no probability on the numbers.' : 'its vocabulary is not GPT-2\'s.') }))));
    if (m.themes) {                                        // theme matrix: change in held-out bits per token, rows trained on, columns read on
      const [c, g] = canvasFor(box, 290, 140), cl = v => colour(v, 1.5, { light: S.light === 'bits' || S.light === 'strain' ? 'ppl' : S.light, thick: 1 });
      g.fillStyle = '#9c988d'; g.textBaseline = 'middle'; g.textAlign = 'right';
      TH.forEach((a, r) => { g.fillText(a, 62, 22 + r * 22 + 10); TH.forEach((b, k) => { g.fillStyle = cl(m.themes[r][k]); g.fillRect(68 + k * 44, 22 + r * 22, 42, 20); g.fillStyle = Math.abs(m.themes[r][k]) > 0.7 ? '#14161a' : '#e9e4d8'; g.textAlign = 'center'; g.fillText(m.themes[r][k].toFixed(2), 68 + k * 44 + 21, 22 + r * 22 + 10); g.fillStyle = '#9c988d'; }); g.textAlign = 'right'; });
      g.textAlign = 'center'; TH.forEach((b, k) => g.fillText(b, 68 + k * 44 + 21, 10));
      box.append(howTo('Text loads: change in held-out bits per token (rows: trained on; columns: read on). Below zero means the theme was learned.', 'Text loads'));
    }
  }

  async function draw(wrap, S, read) {
    lastWrap = wrap; lastS = S; lastRead = read;
    await load(); wrap.replaceChildren();
    const Wd = Math.max(320, wrap.clientWidth - 32), Hd = Math.max(300, wrap.clientHeight - 70);
    const pick = i => { sel = i; view = 'pairs'; draw(wrap, S, read); };
    const VIEWS = [['pairs', 'Pairs'], ['answers', 'Answers vs weights'], ['sweep', 'All 4,153'], ['table', 'Every model']];
    wrap.append(el('div', { class: 'mnav' }, el('div', { class: 'pills' }, ...VIEWS.map(([k, t]) => el('button', { type: 'button', 'aria-pressed': String(k === view), text: t, onclick: () => { view = k; draw(wrap, S, read); } }))),
      view === 'pairs' ? el('div', { class: 'pills' }, ...Object.keys(MET).map(k => el('button', { type: 'button', 'aria-pressed': String(k === metric), text: MET[k][0], onclick: () => { metric = k; draw(wrap, S, read); } }))) : ''));
    const s = D.stats, ck = D.check;
    if (view === 'pairs') {
      const row = el('div', { class: 'mrow' }), a = el('div', { class: 'mcol' }), cardBox = el('div', { class: 'mcard' }), side = aside('Model card', cardBox);
      a._w = Wd - (sideOpen ? 340 : 50); a._h = a._w; row.append(a, side); wrap.append(row); matrix(a, S, read, pick); card(cardBox, S);
    } else if (view === 'answers') {
      const row = el('div', { class: 'mrow' }), s1 = el('div', { class: 'mcol' }), s2 = el('div', { class: 'mcard' });
      s1._w = Math.min(Wd - (sideOpen ? 340 : 50), 1000); row.append(s1, aside('What it shows', s2)); wrap.append(row); scatter(s1, read);
      s2.append(el('ul', { class: 'mkey' },
        el('li', {}, el('b', { text: 'Weights sort families: ' }), 'score ' + s.auc_stretch.auc.toFixed(2) + ' (stretches), ' + s.auc_scale.auc.toFixed(2) + ' (scale).'),
        el('li', {}, el('b', { text: 'Answers do not: ' }), 'score ' + s.auc_exact.auc.toFixed(2) + ' (exact), ' + s.auc_sampled.auc.toFixed(2) + ' (sampled).'),
        el('li', {}, el('b', { text: 'Same recipe, unrelated weights: ' }), 'the five Stanford seeds answer most alike.'),
        el('li', {}, el('b', { text: 'Reading: ' }), 'answers fingerprint the recipe; weights fingerprint the ancestry.')),
        howTo('Score: the chance that a same-family pair is closer than a pair from different families (1 always, 0.5 chance). Same-family stretch distances reach at most ' + ck.same_max + '; the nearest pair from different families is ' + ck.diff_min + ' (the Stanford siblings, ' + ck.stan_min + ' to ' + ck.stan_max + '). Rank correlation of answers against stretches: ' + s.exact_stretch.rho + ' (p ' + s.exact_stretch.p + ', ' + s.exact_stretch.n + ' pairs).', 'Numbers behind it'),
        howTo('17 models with answers, one kind of prompt (lists of ten numbers), one seed, families from weight angles. Excluded from answers (almost no probability on the numbers): ' + D.excluded_answers.map(short).join(', ') + '.', 'Limits'));
    } else if (view === 'sweep') { const sb = el('div'); sb._w = Math.min(Wd, 900); wrap.append(sb); summary(sb); }
    else { const tb = el('div'); wrap.append(tb); table(tb, pick); }
  }
  return { draw, load };
})();
