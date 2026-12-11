// ---- the weight lab (E3): one small open-weight model whose weights are edited by hand, by rule, and read back at once.
// Models: karpathy/tinyllamas stories260K and stories15M (MIT). The forward pass follows karpathy/llama2.c run.c and is
// checked against weight-provenance/lab/lab_model.py (same weights, same prompt, same greedy tokens).
// Brigid Bernier and Claude (Anthropic). src: internal; no API data enters this module.
const Lab = (() => {
  const ORDER = ['tok', 'rms_att', 'wq', 'wk', 'wv', 'wo', 'rms_ffn', 'w1', 'w2', 'w3', 'rms_final'];
  const NAME = { tok: 'tok_embeddings.weight', rms_att: 'attention_norm.weight', wq: 'attention.wq.weight', wk: 'attention.wk.weight', wv: 'attention.wv.weight', wo: 'attention.wo.weight', rms_ffn: 'ffn_norm.weight', w1: 'feed_forward.w1.weight', w2: 'feed_forward.w2.weight', w3: 'feed_forward.w3.weight', rms_final: 'norm.weight' };
  const H2F = (() => {                                      // every float16 bit pattern as a float32
    const t = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; t[h] = e === 0 ? s * f * Math.pow(2, -24) : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * Math.pow(2, e - 15); }
    return t;
  })();
  let M = null, J = null, gen = 0, ref0 = null, selCache = null;

  // ---- files
  // each binary ships as a lossless 8-bit grey PNG holding its bytes row by row (the artifact host serves images, not .bin); tEXt 'weights' gives the byte count
  async function bin(file) {
    const url = 'd/lab/' + file.replace(/\.bin$/, '.png'), r = await fetch(url); if (!r.ok) throw new Error('Could not load ' + url + ' (status ' + r.status + ').');
    const im = await Png.decode(await r.arrayBuffer()), n = im.meta && im.meta.bytes; if (!n) throw new Error(url + ' carries no byte count.');
    return im.bytes.slice(0, n).buffer;
  }
  function tensors(buf, rec, half) {                        // one Float32Array per tensor (half: decoded from float16)
    const out = {};
    for (const t of rec.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      if (half) { const u = new Uint16Array(buf, t.offset, n), f = new Float32Array(n); for (let i = 0; i < n; i++) f[i] = H2F[u[i]]; out[t.name] = f; }
      else out[t.name] = new Float32Array(buf.slice(t.offset, t.offset + 4 * n));
    }
    return out;
  }
  function tokenizer(buf, V) {
    const dv = new DataView(buf); let o = 4; const pieces = [], scores = new Float32Array(V), idx = new Map();
    for (let i = 0; i < V; i++) {
      scores[i] = dv.getFloat32(o, true); const n = dv.getInt32(o + 4, true); o += 8;
      let s = ''; for (let k = 0; k < n; k++) s += String.fromCharCode(dv.getUint8(o + k)); o += n;
      pieces.push(s); if (!idx.has(s)) idx.set(s, i);
    }
    return { pieces, scores, idx };
  }
  const utf8 = new TextEncoder(), unutf8 = new TextDecoder('utf-8');
  function encode(text) {                                   // sentencepiece-style BPE of llama2.c: dummy prefix, byte fallback, best-score merges
    const { pieces, scores, idx } = M.tok, ids = [];
    if (text) ids.push(idx.get(' '));
    for (const ch of text) { const b = utf8.encode(ch), s = String.fromCharCode(...b); if (idx.has(s)) ids.push(idx.get(s)); else for (const x of b) ids.push(x + 3); }
    for (;;) {
      let best = -1e10, bi = -1, bj = -1;
      for (let i = 0; i < ids.length - 1; i++) { const j = idx.get(pieces[ids[i]] + pieces[ids[i + 1]]); if (j !== undefined && scores[j] > best) { best = scores[j]; bi = i; bj = j; } }
      if (bi < 0) break; ids.splice(bi, 2, bj);
    }
    return [1].concat(ids);
  }
  function decodeBytes(prev, tok) {
    let s = M.tok.pieces[tok];
    if (prev === 1 && s[0] === ' ') s = s.slice(1);
    const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(s); if (m) return [parseInt(m[1], 16)];
    return Array.from(s, c => c.charCodeAt(0));
  }
  function text(ids, from) { const b = []; for (let i = Math.max(1, from); i < ids.length; i++) b.push(...decodeBytes(ids[i - 1], ids[i])); return unutf8.decode(new Uint8Array(b)); }

  // ---- the forward pass, one token at a time with a key/value cache (run.c)
  function runner(W) {
    const c = M.cfg, dim = c.dim, hid = c.hidden, L = c.layers, H = c.heads, KV = c.kv_heads, hs = dim / H, kvd = KV * hs, rep = H / KV, T = c.seq_len, V = c.vocab;
    const x = new Float64Array(dim), xb = new Float64Array(dim), xb2 = new Float64Array(dim), q = new Float64Array(dim), k = new Float64Array(kvd), v = new Float64Array(kvd), hb = new Float64Array(hid), hb2 = new Float64Array(hid), att = new Float64Array(T);
    const kc = new Float32Array(L * T * kvd), vc = new Float32Array(L * T * kvd), logits = new Float32Array(V), sq = 1 / Math.sqrt(hs);
    function mm(out, inp, w, off, n, d) { for (let i = 0; i < d; i++) { let s = 0, b = off + i * n; for (let j = 0; j < n; j++) s += w[b + j] * inp[j]; out[i] = s; } }
    function rms(out, inp, w, off) { let ss = 0; for (let i = 0; i < dim; i++) ss += inp[i] * inp[i]; ss = 1 / Math.sqrt(ss / dim + 1e-5); for (let i = 0; i < dim; i++) out[i] = w[off + i] * (ss * inp[i]); }
    return function step(token, pos) {
      for (let i = 0; i < dim; i++) x[i] = W.tok[token * dim + i];
      for (let l = 0; l < L; l++) {
        rms(xb, x, W.rms_att, l * dim);
        mm(q, xb, W.wq, l * dim * dim, dim, dim); mm(k, xb, W.wk, l * kvd * dim, dim, kvd); mm(v, xb, W.wv, l * kvd * dim, dim, kvd);
        for (let i = 0; i < dim; i += 2) {
          const hd = i % hs, fr = 1 / Math.pow(10000, hd / hs), a = pos * fr, co = Math.cos(a), si = Math.sin(a);
          let a0 = q[i], a1 = q[i + 1]; q[i] = a0 * co - a1 * si; q[i + 1] = a0 * si + a1 * co;
          if (i < kvd) { a0 = k[i]; a1 = k[i + 1]; k[i] = a0 * co - a1 * si; k[i + 1] = a0 * si + a1 * co; }
        }
        const lo = (l * T + pos) * kvd; for (let i = 0; i < kvd; i++) { kc[lo + i] = k[i]; vc[lo + i] = v[i]; }
        for (let h = 0; h < H; h++) {
          const ho = ((h / rep) | 0) * hs, qo = h * hs; let mx = -Infinity;
          for (let t = 0; t <= pos; t++) { const ko = (l * T + t) * kvd + ho; let s = 0; for (let i = 0; i < hs; i++) s += q[qo + i] * kc[ko + i]; s *= sq; att[t] = s; if (s > mx) mx = s; }
          let sum = 0; for (let t = 0; t <= pos; t++) { att[t] = Math.exp(att[t] - mx); sum += att[t]; }
          for (let i = 0; i < hs; i++) xb[qo + i] = 0;
          for (let t = 0; t <= pos; t++) { const a = att[t] / sum, vo = (l * T + t) * kvd + ho; for (let i = 0; i < hs; i++) xb[qo + i] += a * vc[vo + i]; }
        }
        mm(xb2, xb, W.wo, l * dim * dim, dim, dim); for (let i = 0; i < dim; i++) x[i] += xb2[i];
        rms(xb, x, W.rms_ffn, l * dim);
        mm(hb, xb, W.w1, l * hid * dim, dim, hid); mm(hb2, xb, W.w3, l * hid * dim, dim, hid);
        for (let i = 0; i < hid; i++) hb[i] = hb[i] / (1 + Math.exp(-hb[i])) * hb2[i];
        mm(xb, hb, W.w2, l * dim * hid, hid, dim); for (let i = 0; i < dim; i++) x[i] += xb[i];
      }
      rms(xb, x, W.rms_final, 0);
      for (let i = 0; i < V; i++) { let s = 0; const b = i * dim; for (let j = 0; j < dim; j++) s += W.tok[b + j] * xb[j]; logits[i] = s; }
      return logits;
    };
  }
  function probs(lg) { let mx = -Infinity; for (const v of lg) if (v > mx) mx = v; const p = new Float32Array(lg.length); let s = 0; for (let i = 0; i < lg.length; i++) { p[i] = Math.exp(lg[i] - mx); s += p[i]; } for (let i = 0; i < p.length; i++) p[i] /= s; return p; }
  const argmax = a => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  function bhat(p, q) { let d = 0; for (let i = 0; i < p.length; i++) { const a = Math.sqrt(p[i]) - Math.sqrt(q[i]); d += a * a; } return 2 * Math.asin(Math.min(1, Math.sqrt(d / 4))) * 180 / Math.PI; }   // arccos Σ√(pq), written as 2 asin √(½·½Σ(√p−√q)²) so that equal answers read 0° exactly
  // greedy continuation; also the next-token distribution at every position from the last prompt token on
  async function greedy(W, ids, n, my, tick) {
    const step = runner(W), out = ids.slice(), dists = []; let lg;
    for (let p = 0; p < ids.length; p++) lg = step(ids[p], p);
    for (let k = 0; k < n && out.length < M.cfg.seq_len; k++) {
      dists.push(probs(lg)); const t = argmax(lg); out.push(t); if (tick) tick(k / n);
      if ((k & 3) === 3) { await pause(); if (my !== undefined && my !== gen) return null; }
      lg = step(t, out.length - 1);
    }
    return { ids: out, dists };
  }
  async function forced(W, ids, from, my) {                 // next-token distributions along a fixed sequence
    const step = runner(W), dists = [];
    for (let p = 0; p < ids.length - 1; p++) { const lg = step(ids[p], p); if (p >= from - 1) dists.push(probs(lg)); if ((p & 3) === 3) { await pause(); if (my !== undefined && my !== gen) return null; } }
    return dists;
  }

  // ---- open a lab model as a specimen whose tensors are live views of the weights the model reads
  async function open(name, onStep) {
    J = J || await (await fetch('d/lab/lab.json')).json();
    const rec = J.models[name], half = rec.base.dtype === 'f16', cfg = rec.config; onStep && onStep('weights');
    const buf = await bin(rec.base.file); onStep && onStep('tokenizer');
    const tbuf = await bin(rec.tokenizer);
    const orig = tensors(buf, rec.base, half), work = {}; for (const k of ORDER) work[k] = orig[k].slice();
    M = { name, rec, cfg, half, orig, work, ft: null, tok: tokenizer(tbuf, cfg.vocab), undo: [], base: null, prompt: null };
    const sp = { id: 'lab:' + name, kind: 'file', title: name + ' (weight lab)', note: 'karpathy/tinyllamas, MIT; edits stay in this page', stages: [], tokens: null, tensors: [], repo: 'lab:' + name, lab: true };
    const L = cfg.layers;
    for (const k of ORDER) {
      const sh = rec.base.tensors.find(t => t.name === k).shape, per = sh.length === 3 || (sh.length === 2 && k.startsWith('rms_'));
      const n = per ? L : 1, rows = sh.length === 3 ? sh[1] : per ? 1 : sh.length === 2 ? sh[0] : 1, cols = sh.length === 3 ? sh[2] : sh[sh.length - 1], size = rows * cols;
      for (let l = 0; l < n; l++) {
        const nm = per ? 'layers.' + l + '.' + NAME[k] : NAME[k], data = work[k].subarray(l * size, (l + 1) * size);
        const [layer, fam] = Store.layerOf(nm), kind = k === 'tok' ? 'token table' : Store.classify(nm);
        const T = Store.mk(sp, { name: nm, shape: rows > 1 ? [rows, cols] : [cols], dtype: half ? 'F16' : 'F32', kind, layer, family: fam, mem: { data, rows, cols, ref: 0 }, axisR: k === 'tok' ? { name: 'token' } : null, axisC: k === 'tok' ? { name: 'model dim' } : null });
        T.lab = { k, off: l * size, size };
        const st = Num.stats(data); T.mem.ref = Num.quant(st.abs, 0.99) || st.absmax || 1;   // the colour scale stays the original's, so an edit shows as a change of colour
        sp.tensors.push(T);
      }
    }
    M.sp = Store.finish(sp); M.base = null;
    $('#labPart').hidden = false; $('#labPart').open = true;
    $('#labWhat').textContent = name + ': ' + fmtInt(cfg.layers) + ' layers, width ' + cfg.dim + ', ' + fmtInt(cfg.vocab) + ' tokens. Choose cells of the tensor on the stage by a rule, change them, and the model tells the story again with the edited weights.';
    return M.sp;
  }
  function close() { M = null; gen++; selCache = null; $('#labPart').hidden = true; }
  async function ftLoad() {
    if (M.ft) return M.ft; busy('reading the fine-tuned copy');
    const r = M.rec.finetuned; M.ft = tensors(await bin(r.file), r, M.half); busy(null); return M.ft;
  }

  // ---- selections: a mask over one tensor (or the same tensor in every layer), by a rule
  function sample(a, n) { const out = new Float32Array(Math.min(n, a.length)); if (out.length === a.length) { out.set(a); return out; } for (let i = 0; i < out.length; i++) out[i] = a[(Math.random() * a.length) | 0]; return out; }
  function topThreshold(score, frac) { const s = sample(score, 200000).sort(); return s[Math.max(0, Math.min(s.length - 1, Math.floor((1 - frac) * s.length)))]; }
  function rank1(d, R, C) {                                 // principal pattern: σ u vᵀ by power iteration
    let v = new Float64Array(C).fill(1 / Math.sqrt(C)), u = new Float64Array(R), sg = 0;
    for (let it = 0; it < 30; it++) {
      for (let i = 0; i < R; i++) { let s = 0, b = i * C; for (let j = 0; j < C; j++) s += d[b + j] * v[j]; u[i] = s; }
      let nu = 0; for (const a of u) nu += a * a; nu = Math.sqrt(nu) || 1; for (let i = 0; i < R; i++) u[i] /= nu;
      const w = new Float64Array(C); for (let i = 0; i < R; i++) { const a = u[i], b = i * C; for (let j = 0; j < C; j++) w[j] += d[b + j] * a; }
      let nv = 0; for (const a of w) nv += a * a; sg = Math.sqrt(nv) || 1; for (let j = 0; j < C; j++) v[j] = w[j] / sg;
    }
    return { u, v, sg };
  }
  async function maskFor(T) {
    const d = T.mem.data, R = T.mem.rows, C = T.mem.cols, n = d.length, m = new Uint8Array(n), mode = $('#labSel').value, frac = Number($('#labP').value) / 100;
    if (mode === 'band') {
      const lo = Number($('#labLo').value) * T.mem.ref, hi = Number($('#labHi').value) * T.mem.ref, sg = $('#labSign').value;
      for (let i = 0; i < n; i++) { const w = d[i], a = Math.abs(w); m[i] = a >= lo && a <= hi && (sg === 'both' || (sg === 'pos' ? w > 0 : w < 0)) ? 1 : 0; }
    } else if (mode === 'rows' || mode === 'cols') {
      const byR = mode === 'rows', N = byR ? R : C, e = new Float64Array(N);
      for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) { const w = d[i * C + j]; e[byR ? i : j] += w * w; }
      const keep = Math.max(1, Math.round(frac * N)), ord = Array.from(e.keys()).sort((a, b) => e[b] - e[a]), on = new Uint8Array(N); for (let k = 0; k < keep; k++) on[ord[k]] = 1;
      for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) m[i * C + j] = on[byR ? i : j];
    } else if (mode === 'pc1') {
      if (R < 2) return m; const { u, v, sg } = rank1(d, R, C), sc = new Float32Array(n);
      for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) sc[i * C + j] = Math.abs(sg * u[i] * v[j]);
      const th = topThreshold(sc, frac); for (let i = 0; i < n; i++) m[i] = sc[i] >= th ? 1 : 0;
    } else if (mode === 'small') {
      const sc = new Float32Array(n); for (let i = 0; i < n; i++) sc[i] = -Math.abs(d[i]);
      const th = topThreshold(sc, frac); for (let i = 0; i < n; i++) m[i] = sc[i] >= th ? 1 : 0;
    } else if (mode === 'moved') {
      const ft = (await ftLoad())[T.lab.k], o = T.lab.off, sc = new Float32Array(n), og = M.orig[T.lab.k];
      for (let i = 0; i < n; i++) sc[i] = Math.abs(ft[o + i] - og[o + i]);
      const th = topThreshold(sc, frac); for (let i = 0; i < n; i++) m[i] = sc[i] >= th && sc[i] > 0 ? 1 : 0;
    }
    return m;
  }
  const targets = () => { const T = S.tensor; if (!$('#labAll').checked || T.layer === null || T.layer === undefined) return [T]; return M.sp.families.get(T.family) || [T]; };
  async function select() {
    if (!M || !S.tensor || !S.tensor.lab) { selCache = null; return null; }
    const list = targets(), masks = []; let k = 0, n = 0;
    for (const T of list) { const m = await maskFor(T); masks.push([T, m]); for (const b of m) k += b; n += m.length; }
    selCache = { masks, k, n, T: S.tensor, img: null };
    $('#labCount').textContent = fmtInt(k) + ' of ' + fmtInt(n) + ' cells selected (' + fmtPct(n ? k / n : 0, 2) + ')' + (list.length > 1 ? ', across ' + list.length + ' layers' : '') + '.';
    Section.request && Section.request(); return selCache;
  }
  // the selection over the stage: unselected cells veiled, selected cells left clear
  function overlay(ctx, p, view, cur) {
    if (!M || !selCache || !$('#labShow').checked || !cur || S.tab !== 'section' || S.sim !== 'none' || S.denoise !== 'none' || cur.slab.red) return;
    const pair = selCache.masks.find(([T]) => T === cur.T); if (!pair) return;
    const R = cur.slab.rows, C = cur.slab.cols, m = pair[1];
    if (!selCache.img || selCache.img.key !== cur.permKey + '|' + cur.T.name) {
      const step = Math.max(1, Math.ceil(R / 8192)), r2 = Math.ceil(R / step), c = document.createElement('canvas'); c.width = C; c.height = r2;
      const g = c.getContext('2d'), im = g.createImageData(C, r2), u = new Uint32Array(im.data.buffer), veil = 0x8C0A0A0B;   // ABGR: rgba(11,10,10,0.55)
      for (let i2 = 0; i2 < r2; i2++) for (let j = 0; j < C; j++) {
        let on = 0; for (let s = 0; s < step && i2 * step + s < R; s++) { const i = i2 * step + s, si = cur.pr ? cur.pr[i] : i, sj = cur.pc ? cur.pc[j] : j; if (m[si * C + sj]) { on = 1; break; } }
        u[i2 * C + j] = on ? 0 : veil;
      }
      g.putImageData(im, 0, 0); selCache.img = { key: cur.permKey + '|' + cur.T.name, c };
    }
    const k = view.k; ctx.imageSmoothingEnabled = false;
    ctx.drawImage(selCache.img.c, p.x - view.x * k, p.y - view.y * k, C * k, R * k);
  }

  // ---- edits
  async function apply() {
    const sel = selCache || await select(); if (!sel || !sel.k) return say('Nothing is selected: widen the band or the share first.');
    const op = $('#labOp').value, a = Number($('#labA').value), saved = [];
    for (const [T, m] of sel.masks) {
      const d = T.mem.data; saved.push([T, d.slice()]);
      let rms = 0, c = 0; if (op === 'noise') { for (let i = 0; i < d.length; i++) if (m[i]) { rms += d[i] * d[i]; c++; } rms = Math.sqrt(rms / Math.max(1, c)); }
      for (let i = 0; i < d.length; i++) if (m[i]) {
        if (op === 'scale') d[i] *= a; else if (op === 'zero') d[i] = 0; else if (op === 'flip') d[i] = -d[i];
        else { const g = Math.sqrt(-2 * Math.log(Math.random() + 1e-300)) * Math.cos(2 * Math.PI * Math.random()); d[i] += a * rms * g; }
        if (M.half) d[i] = H2F[f2h(d[i])];                 // the page's weights stay on the float16 grid the model was shipped on
      }
    }
    M.undo.push(saved); if (M.undo.length > 12) M.undo.shift();
    await changed(sel.masks.map(([T]) => T));
  }
  const F = new Float32Array(1), U = new Uint32Array(F.buffer);
  function f2h(v) {                                         // round to nearest float16 (ties to even)
    F[0] = v; const x = U[0], s = (x >>> 16) & 0x8000; let e = ((x >>> 23) & 255) - 112, mnt = x & 0x7FFFFF;
    if (((x >>> 23) & 255) === 255) return s | 0x7C00 | (mnt ? 0x200 : 0);
    if (e >= 31) return s | 0x7C00;
    if (e <= 0) { if (e < -10) return s; mnt |= 0x800000; const sh = 14 - e, hm = mnt >>> sh, rem = mnt & ((1 << sh) - 1), half = 1 << (sh - 1); return s | (hm + (rem > half || (rem === half && (hm & 1)) ? 1 : 0)); }
    let h = s | (e << 10) | (mnt >>> 13); const rem = mnt & 0x1FFF; if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++; return h;
  }
  async function undo() { const last = M && M.undo.pop(); if (!last) return; for (const [T, old] of last) T.mem.data.set(old); await changed(last.map(([T]) => T)); }
  async function resetT() { if (!M || !S.tensor || !S.tensor.lab) return; const list = targets(); M.undo.push(list.map(T => [T, T.mem.data.slice()])); for (const T of list) T.mem.data.set(M.orig[T.lab.k].subarray(T.lab.off, T.lab.off + T.lab.size)); await changed(list); }
  async function resetAll() { if (!M) return; M.undo = []; for (const k of ORDER) M.work[k].set(M.orig[k]); await changed(M.sp.tensors); }
  async function changed(list) {
    for (const T of list) Store.forget(M.sp.id + '|' + T.name + '|');
    selCache = null; await refresh(); await select(); run();
  }

  // ---- readouts
  function weightAngle() {
    let ab = 0, aa = 0, bb = 0, ch = 0;
    for (const k of ORDER) { const a = M.orig[k], b = M.work[k]; for (let i = 0; i < a.length; i++) { const x = a[i], y = b[i]; ab += x * y; aa += x * x; bb += y * y; if (x !== y) ch++; } }
    return { deg: Math.acos(Math.min(1, ab / Math.sqrt(aa * bb))) * 180 / Math.PI, ch };
  }
  const NEW = () => (M.cfg.dim > 100 ? 48 : 60);
  async function run() {
    if (!M) return; const my = ++gen, prompt = $('#labPrompt').value || '', ids = encode(prompt), n = NEW();
    const W = M.work, Wo = M.orig, key = prompt;
    try {
      if (!M.base || M.base.key !== key) {
        busy('telling the original story');
        const g = await greedy(Wo, ids, n, my, f => busy('telling the original story ' + Math.round(100 * f) + '%')); if (!g) return;
        M.base = { key, ids, g };
      }
      const w = weightAngle(); let g1 = M.base.g, tf = M.base.g.dists;
      if (w.ch) {
        busy('telling the edited story');
        g1 = await greedy(W, ids, n, my, f => busy('telling the edited story ' + Math.round(100 * f) + '%')); if (!g1) return;
        busy('reading the edited model along the original story');
        tf = await forced(W, M.base.g.ids, ids.length, my); if (!tf) return;
      }
      busy(null);
      const th = M.base.g.dists.map((p, i) => bhat(p, tf[i])), mean = th.reduce((a, b) => a + b, 0) / th.length;
      show({ ids, w, th, mean, p0: M.base.g.dists[0], p1: tf[0], s0: text(M.base.g.ids, ids.length), s1: text(g1.ids, ids.length), same: firstDiff(M.base.g.ids, g1.ids, ids.length) });
    } catch (e) { if (my === gen) { busy(null); say(e.message || String(e)); } }
  }
  const firstDiff = (a, b, from) => { for (let i = from; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return i - from; return -1; };
  function show(r) {
    const row = (k, v) => el('div', { class: 'fact' }, el('span', { text: k }), el('b', { text: v }));
    $('#labFacts').replaceChildren(
      row('cells changed', fmtInt(r.w.ch) + ' of ' + fmtInt(M.sp.nWeights)),
      row('weight angle, edited from original', r.w.ch ? fmtNum(r.w.deg, 3) + '°' : '0°'),
      row('answer angle, next token after the prompt', r.th[0].toFixed(2) + '°'),
      row('answer angle, mean along the story', r.mean.toFixed(2) + '°'),
      row('degrees of answer per degree of weight', r.w.ch && r.w.deg > 0 ? fmtNum(r.mean / r.w.deg, 3) : '–'),
      row('stories part at token', r.same < 0 ? 'never' : String(r.same + 1)));
    $('#sumLab').textContent = r.w.ch ? fmtInt(r.w.ch) + ' cells, ' + r.mean.toFixed(1) + '°' : 'unedited';
    $('#labOrig').textContent = r.s0; const e = $('#labEdit');
    if (r.same < 0) e.textContent = r.s1;
    else { const ids0 = M.base.g.ids, n = r.ids.length, cut = n + r.same, a = text(ids0.slice(0, cut), n); e.replaceChildren(document.createTextNode(r.s1.startsWith(a) ? a : ''), el('del', { text: r.s1.startsWith(a) ? r.s1.slice(a.length) : r.s1 })); }
    drawTop(r.p0, r.p1); drawSpark(r.th); Stage.after();
  }
  function cv(id, h) { const c = $(id), dpr = window.devicePixelRatio || 1, w = c.clientWidth || 320; c.width = w * dpr; c.height = h * dpr; const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h); return [g, w]; }
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  function label(t) { const b = decodeBytes(0, t); let s = unutf8.decode(new Uint8Array(b)); return JSON.stringify(s).slice(1, -1).slice(0, 14); }
  function drawTop(p0, p1) {
    const [g, w] = cv('#labTop', 190), ord = Array.from(p0.keys()).sort((a, b) => p0[b] - p0[a]).slice(0, 10), mx = Math.max(p0[ord[0]], ...ord.map(t => p1[t]), 1e-9);
    const x0 = 92, bw = w - x0 - 44; g.font = '11px "IBM Plex Sans", system-ui, sans-serif'; g.textBaseline = 'middle';
    g.fillStyle = css('--dim'); g.textAlign = 'left'; g.fillText('Next token after the prompt', 0, 7);
    g.fillStyle = css('--faint'); g.fillText('original', x0, 22); g.fillStyle = css('--accent'); g.fillText('edited', x0 + 56, 22);
    ord.forEach((t, k) => {
      const y = 38 + k * 15; g.fillStyle = css('--ink'); g.textAlign = 'right'; g.fillText(label(t), x0 - 6, y + 2);
      g.fillStyle = css('--faint'); g.fillRect(x0, y - 4, bw * p0[t] / mx, 5); g.fillStyle = css('--accent'); g.fillRect(x0, y + 2, bw * p1[t] / mx, 5);
      g.fillStyle = css('--dim'); g.textAlign = 'left'; g.fillText(fmtPct(p1[t], 1), x0 + bw + 4, y + 2);
    });
  }
  function drawSpark(th) {
    const [g, w] = cv('#labSpark', 70), mx = Math.max(10, ...th), x = i => 30 + (w - 36) * i / Math.max(1, th.length - 1), y = v => 62 - 46 * v / mx;
    g.font = '11px "IBM Plex Sans", system-ui, sans-serif'; g.fillStyle = css('--dim'); g.textBaseline = 'top'; g.fillText('Answer angle at each token of the original story (0° to ' + Math.round(mx) + '°)', 0, 0);
    g.strokeStyle = css('--line'); g.beginPath(); g.moveTo(30, 62.5); g.lineTo(w - 6, 62.5); g.stroke();
    g.strokeStyle = css('--accent'); g.lineWidth = 1.5; g.beginPath(); th.forEach((v, i) => (i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v)))); g.stroke(); g.lineWidth = 1;
  }
  function tagText() { if (!M || M.sp !== S.sp) return ''; const c = weightAngle().ch; return c ? 'weights edited: ' + fmtInt(c) + ' cells' : ''; }

  // ---- wiring
  function init() {
    Section.hooks.overlay = overlay;
    const val = () => { $('#labLoVal').textContent = Number($('#labLo').value).toFixed(2); $('#labHiVal').textContent = Number($('#labHi').value).toFixed(2); $('#labPVal').textContent = Number($('#labP').value).toFixed(1) + '%'; $('#labAVal').textContent = Number($('#labA').value).toFixed(2); const md = $('#labSel').value; $('#labBand').hidden = md !== 'band'; $('#labPRow').hidden = md === 'band'; $('#labARow').hidden = !/scale|noise/.test($('#labOp').value); };
    let t = 0; const later = () => { val(); clearTimeout(t); t = setTimeout(select, 120); };
    for (const id of ['#labSel', '#labLo', '#labHi', '#labSign', '#labP', '#labAll']) $(id).addEventListener('input', later);
    $('#labOp').addEventListener('input', val); $('#labA').addEventListener('input', val);
    $('#labApply').addEventListener('click', apply); $('#labUndo').addEventListener('click', undo); $('#labResetT').addEventListener('click', resetT); $('#labResetAll').addEventListener('click', resetAll);
    $('#labPrompt').addEventListener('change', run); $('#labShow').addEventListener('change', () => Section.request());
    val();
  }
  async function opened() { await select(); run(); }       // after the stage shows the lab model
  let lastT = null; async function tensorChanged() { if (M && S.sp === M.sp && S.tensor !== lastT) { lastT = S.tensor; await select(); } }
  return { init, open, close, opened, tensorChanged, select, run, apply, undo, resetAll, encode, text, greedy, tagText, get model() { return M; } };
})();
