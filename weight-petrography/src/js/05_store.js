// ---- store: specimens (the bundled sample set, or files opened on this computer) and the arrays read from them
const Store = (() => {
  const cache = new Map(); let held = 0, seq = 0; const CAP = 380e6;
  function keep(key, obj, n) {
    cache.set(key, { obj, n, t: ++seq }); held += n;
    while (held > CAP && cache.size > 1) { let old = null; for (const [k, v] of cache) if (k !== key && (!old || v.t < cache.get(old).t)) old = k; if (!old) break; held -= cache.get(old).n; cache.delete(old); }
    return obj;
  }
  function recall(key) { const c = cache.get(key); if (c) { c.t = ++seq; return c.obj; } return null; }
  function forget(prefix) { for (const [k, v] of Array.from(cache)) if (k.startsWith(prefix)) { held -= v.n; cache.delete(k); } }
  const packs = new Map();
  async function fetchRaster(url) { const r = await fetch(url); if (!r.ok) throw new Error('Could not load ' + url + ' (status ' + r.status + ').'); return Png.toFloat(await Png.decode(await r.arrayBuffer())); }
  const pack = url => { if (!packs.has(url)) packs.set(url, fetchRaster(url)); return packs.get(url); };
  const PHASE = { 'token table': 'embedding', 'position table': 'embedding', attention: 'attention', MLP: 'MLP', rescaling: 'rescaling', 'prepared section': 'prepared' };
  function classify(name) {
    const n = name.toLowerCase();
    if (/(^|[._])(ln|layernorm|layer_norm|norm|rms)[._\d]|layernorm|layer_norm|[._]norm[._\d]|[._]ln_?f?[._\d]/.test(n)) return 'rescaling';
    if (/(wte|wpe|embed|tok_emb|pos_emb|shared\.weight|lm_head|unembed)/.test(n)) return 'embedding';
    if (/(attn|attention|q_proj|k_proj|v_proj|o_proj|query|key|value|qkv)/.test(n)) return 'attention';
    if (/(mlp|ffn|feed_forward|intermediate|fc1|fc2|c_fc|up_proj|down_proj|gate_proj|dense|\.w1|\.w2|\.w3)/.test(n)) return 'MLP';
    return 'other';
  }
  function layerOf(name) {
    const m = /(?:^|[._])(\d+)(?=[._]|$)/.exec(name);
    if (!m) return [null, name];
    const at = m.index + m[0].length - m[1].length;
    return [Number(m[1]), name.slice(0, at) + '*' + name.slice(at + m[1].length)];
  }
  function mk(sp, e) {
    const sh = (e.shape || []).slice(); while (sh.length > 2 && sh[0] === 1) sh.shift(); const rows = sh.length <= 1 ? 1 : sh[0], cols = !sh.length ? 1 : sh.length === 1 ? sh[0] : sh.slice(1).reduce((a, b) => a * b, 1);
    return Object.assign({ sp, rows, cols, numel: rows * cols, move: {}, axisR: null, axisC: null, phase: PHASE[e.kind] || e.kind || 'other' }, e);
  }
  function finish(sp) {
    sp.byName = new Map(sp.tensors.map(T => [T.name, T]));
    const comp = {}; let n = 0;
    for (const T of sp.tensors) { if (T.phase === 'prepared') continue; comp[T.phase] = (comp[T.phase] || 0) + T.numel; n += T.numel; }
    sp.comp = comp; sp.nWeights = n;
    const fams = new Map();
    for (const T of sp.tensors) { if (T.layer === null || T.layer === undefined || T.phase === 'prepared') continue; if (!fams.has(T.family)) fams.set(T.family, []); fams.get(T.family).push(T); }
    for (const v of fams.values()) v.sort((a, b) => a.layer - b.layer);
    sp.families = fams;
    return sp;
  }
  async function loadSample() {
    const r = await fetch('d/survey.json');
    if (!r.ok) throw new Error('The sample set could not be loaded (status ' + r.status + ').');
    const sv = await r.json(), sp = { id: 'sample', kind: 'sample', title: sv.title, note: sv.note, model: sv.model, dModel: sv.dModel, stages: sv.stages, finetune: sv.finetune, tokens: sv.tokens, tracks: sv.tracks, packs: sv.packs, tensors: [] };
    for (const e of sv.tensors) sp.tensors.push(mk(sp, e));
    return finish(sp);
  }
  async function openFile(file) {
    const name = file.name || 'weights', sp = { id: 'f' + (++seq), kind: 'file', title: name, note: fmtBytes(file.size), fileA: file, fileB: null, stages: [], tokens: null, tensors: [] };
    if (/\.png$/i.test(name)) {
      const f = Png.toFloat(await Png.decode(await file.arrayBuffer()));
      sp.tensors.push(mk(sp, { name: f.meta.name || name, shape: f.rows === 1 ? [f.cols] : [f.rows, f.cols], dtype: 'F32', kind: 'other', layer: null, family: name, mem: f }));
      sp.note += ', a raster saved by this page';
      return finish(sp);
    }
    const list = /\.npy$/i.test(name) ? await Formats.openNpy(file) : await Formats.openSafetensors(file), count = new Map();
    for (const t of list) { const [, fam] = layerOf(t.name); count.set(fam, (count.get(fam) || 0) + 1); }
    for (const t of list) {
      const [layer, fam] = layerOf(t.name), many = count.get(fam) > 1;
      sp.tensors.push(mk(sp, { name: t.name, shape: t.shape, dtype: t.dtype, kind: classify(t.name), layer: many ? layer : null, family: many ? fam : t.name, a: t }));
    }
    const rank = T => (T.layer === null || T.layer === undefined ? (T.phase === 'rescaling' ? 1e9 : -1) : T.layer);      // depth order: tables, layers by number, final rescaling
    sp.tensors = sp.tensors.map((T, i) => [T, i]).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map(a => a[0]);
    const dimCount = new Map();
    for (const T of sp.tensors) if (T.rows > 1) for (const d of [T.rows, T.cols]) dimCount.set(d, (dimCount.get(d) || 0) + 1);
    sp.dModel = dimCount.size ? Array.from(dimCount).sort((a, b) => b[1] - a[1])[0][0] : null;
    sp.note += ', ' + fmtInt(sp.tensors.length) + ' tensor' + (sp.tensors.length === 1 ? '' : 's');
    return finish(sp);
  }
  const strip = n => n.replace(/^(base_model\.model\.|transformer\.|model\.|module\.)+/, '');
  async function attachB(sp, file) {
    if (sp.kind !== 'file' || !sp.fileA) throw new Error('Open the original weight file first, then add its deformed state.');
    const list = /\.npy$/i.test(file.name) ? await Formats.openNpy(file) : await Formats.openSafetensors(file);
    const by = new Map(list.map(t => [t.name, t])), by2 = new Map(list.map(t => [strip(t.name), t])); let hit = 0;
    for (const T of sp.tensors) {
      const t = sp.tensors.length === 1 && list.length === 1 ? list[0] : by.get(T.name) || by2.get(strip(T.name)), d = t && Formats.dims(t);
      T.b = t && d[0] === T.rows && d[1] === T.cols ? t : null; if (T.b) hit++; T.sv = null; T.move = {};
    }
    if (!hit) throw new Error('No tensor in that file matches a tensor of the open file by name and shape, so there is nothing to compare.');
    sp.fileB = file; sp.stages = [{ id: 'B', label: file.name }]; sp.surveyed = false; forget(sp.id + '|');
    return hit;
  }
  // the bench: deformations made here from the original, so that each kind can be compared with real training
  const BENCH = [{ id: 'syn:f16', label: '16-bit copy', bench: true }, { id: 'syn:q256', label: '256 levels', bench: true }, { id: 'syn:n3', label: 'noise 0.1%', bench: true }, { id: 'syn:n2', label: 'noise 1%', bench: true }, { id: 'syn:perm', label: 'renumbered', bench: true }];
  const stagesOf = sp => (sp.stages || []).concat(BENCH);
  function halfBits(v) {                                  // a 32-bit float rounded to the nearest 16-bit float (ties to even)
    F32[0] = v; const x = U32[0], s = (x >>> 16) & 0x8000, e = (x >>> 23) & 0xff, m = x & 0x7fffff, E = e - 112;
    if (e === 255) return s | 0x7c00 | (m ? 0x200 : 0);
    if (E >= 31) return s | 0x7c00;
    if (E <= 0) { if (E < -10) return s; const M = m | 0x800000, sh = 14 - E, half = 1 << (sh - 1), rem = M & ((1 << sh) - 1); let f = M >>> sh; if (rem > half || (rem === half && (f & 1))) f++; return s | f; }
    let h = (E << 10) | (m >>> 13); const rem = m & 0x1fff; if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
    return s | h;
  }
  function synth(a, rows, cols, kind) {
    const n = a.length, out = new Float32Array(n);
    let seed = 0x9e3779b9 ^ n; const rnd = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    if (kind === 'f16') { const H = Png.halfTable(); for (let i = 0; i < n; i++) out[i] = H[halfBits(a[i])]; }
    else if (kind === 'q256' || kind === 'q64') {
      let lo = Infinity, hi = -Infinity; for (let i = 0; i < n; i++) { if (a[i] < lo) lo = a[i]; if (a[i] > hi) hi = a[i]; }
      const step = Math.fround((hi - lo) / (kind === 'q256' ? 255 : 63)) || 1; for (let i = 0; i < n; i++) out[i] = Math.fround(Math.fround(Math.round(Math.fround(Math.fround(a[i] - lo) / step)) * step) + lo);
    } else if (kind === 'n3' || kind === 'n2') {
      let sq = 0; for (let i = 0; i < n; i++) sq += a[i] * a[i]; const sd = (kind === 'n3' ? 0.001 : 0.01) * Math.sqrt(sq / n);
      for (let i = 0; i < n; i += 2) { const r = Math.sqrt(-2 * Math.log(1 - rnd())), t = 6.283185307179586 * rnd(); out[i] = a[i] + sd * r * Math.cos(t); if (i + 1 < n) out[i + 1] = a[i + 1] + sd * r * Math.sin(t); }
    } else {                                              // renumbered: the same rows in a different order (columns, for a single row)
      const m = rows > 1 ? rows : cols, p = new Int32Array(m); for (let i = 0; i < m; i++) p[i] = i; for (let i = m - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)), t = p[i]; p[i] = p[j]; p[j] = t; }
      if (rows > 1) for (let i = 0; i < rows; i++) out.set(a.subarray(p[i] * cols, p[i] * cols + cols), i * cols); else for (let j = 0; j < cols; j++) out[j] = a[p[j]];
    }
    return out;
  }
  function bitsChanged(a, b) {                            // from the first bit that differs down to the last: 0 = identical, 32 = the sign differs
    const ua = new Uint32Array(a.buffer, a.byteOffset, a.length), ub = new Uint32Array(b.buffer, b.byteOffset, b.length), out = new Float32Array(a.length);
    for (let i = 0; i < out.length; i++) { const x = ua[i] ^ ub[i]; out[i] = x ? 32 - Math.clz32(x) : 0; }
    return out;
  }
  const exact = T => !!T.mem || T.sp.kind === 'file' ? T.numel <= 48e6 : (!!T.vec || (!!T.files && T.files.enc === 'f32'));   // the original is held whole, bit for bit
  // which states of a tensor can be shown: 'full' (one weight per cell), 'reduced' (the sample carries a 48 x 48 reduction), or null
  function avail(T, f, stage) {
    const sp = T.sp, syn = typeof stage === 'string' && stage.startsWith('syn:');
    if (f === 'X') return (syn ? avail(T, 'B', stage) === 'full' : exact(T) && avail(T, 'B', stage) === 'full') ? 'full' : null;
    if (syn && f !== 'A') return (T.mem || sp.kind === 'file' ? T.numel <= 48e6 : !!T.vec || !!T.files) && !(stage === 'syn:f16' && T.files && T.files.enc === 'f16') ? 'full' : null;
    if (T.mem) return f === 'A' ? 'full' : null;
    if (sp.kind === 'file') return f === 'A' || T.b ? 'full' : null;
    if (T.files) return f === 'A' || T.files.D[stage] ? 'full' : null;
    if (T.vec) return f === 'A' || sp.packs.vecD[stage] ? 'full' : null;
    if (T.thumb !== undefined) return f === 'A' || (f === 'D' && sp.packs.thumbD[stage]) ? 'reduced' : null;
    return null;
  }
  async function field(T, f, stage, tick) {
    const sp = T.sp, key = [sp.id, T.name, f, f === 'A' ? '' : stage].join('|'), hit = recall(key);
    if (hit) return hit;
    let out; const syn = f !== 'A' && typeof stage === 'string' && stage.startsWith('syn:');
    if (f === 'X') { const a = await field(T, 'A', stage, tick), b = await field(T, 'B', stage, tick); out = { data: bitsChanged(a.data, b.data), rows: a.rows, cols: a.cols, red: null }; }
    else if (syn) { const a = await field(T, 'A', stage, tick); let data; if (f === 'B') data = synth(a.data, a.rows, a.cols, stage.slice(4)); else { const b = (await field(T, 'B', stage)).data; data = new Float32Array(b.length); for (let i = 0; i < b.length; i++) data[i] = b[i] - a.data[i]; } out = { data, rows: a.rows, cols: a.cols, red: null }; }
    else if (T.mem) out = { data: T.mem.data, rows: T.mem.rows, cols: T.mem.cols, red: null };
    else if (sp.kind === 'file') out = await Formats.read(sp.fileA, T.a, f, { fileB: sp.fileB, tB: T.b, tick });
    else if (T.files || T.vec) {
      const part = async (which) => {
        if (T.files) { const r = await fetchRaster(which === 'A' ? T.files.A : T.files.D[stage]); return r.data; }
        const p = await pack(which === 'A' ? sp.packs.vecA : sp.packs.vecD[stage]); return p.data.slice(T.vec[0], T.vec[0] + T.vec[1]);
      };
      let data;
      if (f === 'B') { const a = (await field(T, 'A', stage)).data, d = (await field(T, 'D', stage)).data; data = new Float32Array(a.length); for (let i = 0; i < a.length; i++) data[i] = a[i] + d[i]; }
      else data = await part(f);
      out = { data, rows: T.rows, cols: T.cols, red: null };
    } else {
      const t = await packThumb(T, f === 'A' ? sp.packs.thumbA : sp.packs.thumbD[stage]);
      out = { data: t.data, rows: t.th, cols: t.tw, red: { fr: T.rows / t.th, fc: T.cols / t.tw, R: T.rows, C: T.cols, thumb: true } };
    }
    out.st = Num.stats(out.data); out.st.ref = (T.mem && T.mem.ref) || Num.quant(out.st.abs, 0.99) || out.st.absmax || 1;
    return keep(key, out, out.data.byteLength);
  }
  async function packThumb(T, url) {
    const p = await pack(url), [th, tw] = T.thumbShape, data = new Float32Array(th * tw);
    for (let i = 0; i < th; i++) data.set(p.data.subarray((T.thumb * 48 + i) * 48, (T.thumb * 48 + i) * 48 + tw), i * tw);
    return { data, th, tw };
  }
  async function thumb(T, f, stage) {
    const sp = T.sp;
    if (sp.kind === 'file' || T.mem) { if (!T.sv) return null; const d = f === 'A' ? T.sv.thumb : T.sv.move && T.sv.move.thumb; return d ? { data: d, th: T.sv.th, tw: T.sv.tw } : null; }
    if (T.thumb !== undefined) { const url = f === 'A' ? sp.packs.thumbA : f === 'D' ? sp.packs.thumbD[stage] : null; if (url) return packThumb(T, url); }
    if (!avail(T, f, stage)) return null;
    const s = await field(T, f, stage), r = { th: Math.min(48, s.rows), tw: Math.min(48, s.cols) }; r.data = new Float32Array(r.th * r.tw);
    for (let i = 0; i < s.rows; i++) { const ti = Math.min(r.th - 1, Math.floor(i * r.th / s.rows)) * r.tw; for (let j = 0; j < s.cols; j++) { const v = s.data[i * s.cols + j], k = ti + Math.min(r.tw - 1, Math.floor(j * r.tw / s.cols)); if (Math.abs(v) > Math.abs(r.data[k])) r.data[k] = v; } }
    return r;
  }
  async function surveyAll(sp, onStep, cancelled) {
    const todo = sp.tensors.filter(T => !T.sv && T.a), total = todo.reduce((s, T) => s + (T.a.end - T.a.begin), 0) || 1; let done = 0;
    for (const T of todo) {
      if (cancelled()) return false;
      T.sv = await Formats.survey(sp.fileA, T.a, T.b ? { fileB: sp.fileB, tB: T.b } : {});
      T.stats = T.sv.stats; if (T.sv.move) T.move = { B: { rel: T.sv.move.rel, same: T.sv.move.same, rms: T.sv.move.rms } };
      if (T.rows === 1 && T.cols <= 65536) { T.vals = (await Formats.read(sp.fileA, T.a, 'A', {})).data; if (T.b) T.valsD = (await Formats.read(sp.fileA, T.a, 'D', { fileB: sp.fileB, tB: T.b })).data; }
      done += T.a.end - T.a.begin; onStep(done / total, T); await pause();
    }
    sp.surveyed = true; return true;
  }
  // tracks on the shared hidden axis: every tensor with an axis of that width, as one row of the core
  async function tracks(sp, f, stage) {
    if (sp.kind === 'sample') { const p = await pack(f === 'A' ? sp.packs.tracksA : sp.packs.tracksD[stage]); return { data: p.data, n: p.rows, d: p.cols, meta: sp.tracks }; }
    const d = sp.dModel, rows = [], meta = [];
    for (const T of sp.tensors) {
      if (!T.sv) continue;
      const add = (how, v) => { rows.push(v); meta.push({ tensor: T.name, how, layer: T.layer, family: T.family }); };
      if (T.rows === 1 && T.cols === d && T.vals) { if (f === 'A') add('value', T.vals); else if (T.valsD) add('value', T.valsD); continue; }
      const src = f === 'A' ? T.sv : T.sv.move; if (!src || T.rows === 1) continue;
      if (T.cols === d) add('rms over axis 0', Float32Array.from(src.colSq, q => Math.sqrt(q / T.rows)));
      else if (T.rows === d) add('rms over axis 1', Float32Array.from(src.rowSq, q => Math.sqrt(q / T.cols)));
    }
    if (!rows.length) return null;
    const data = new Float32Array(rows.length * d); rows.forEach((v, i) => data.set(v, i * d));
    return { data, n: rows.length, d, meta };
  }
  async function spectrum(T, f, stage) {
    const sp = T.sp;
    if (sp.kind === 'sample' && T.sv !== undefined && sp.packs.svA) {
      if (f === 'B') return null;
      const url = f === 'A' ? sp.packs.svA : sp.packs.svD[stage]; if (!url) return null;
      const p = await pack(url); return p.data.subarray(T.sv * p.cols, T.sv * p.cols + Math.min(p.cols, Math.min(T.rows, T.cols)));
    }
    T.spec = T.spec || {}; const key = f + '|' + stage; if (T.spec[key]) return T.spec[key];
    if (!avail(T, f, stage)) return null;
    const s = await field(T, f, stage); if (s.red || !Num.canStretch(s.rows, s.cols)) return null;
    return (T.spec[key] = Num.stretches(s.data, s.rows, s.cols));
  }
  function label(T, axis, idx) {
    const ax = axis === 0 ? T.axisR : T.axisC; if (!ax || !ax.labels) return null;
    const v = ax.labels === 'tokens' ? (T.sp.tokens || {})[String(idx)] : ax.labels[idx];
    return v === undefined ? null : JSON.stringify(v);
  }
  // a model from the provenance runs: a few matrices saved as 16-bit rasters by the GitHub runners (records/specimens)
  async function openPack(base, title, note, onStep) {
    const r = await fetch(base + 'specimen.json'); if (!r.ok) throw new Error('missing');
    const rec = await r.json(), sp = { id: 'pack:' + rec.repo, kind: 'file', title, note, stages: [], tokens: null, tensors: [], repo: rec.repo };
    for (let i = 0; i < rec.tensors.length; i++) {
      const e = rec.tensors[i]; if (onStep) onStep(i, rec.tensors.length, e.name);
      const f = await fetchRaster(base + e.file), [layer, fam] = layerOf(e.name);
      sp.tensors.push(mk(sp, { name: e.name, shape: e.shape, dtype: 'F16', kind: classify(e.name) === 'embedding' ? 'position table' : classify(e.name), layer, family: fam, mem: f, axisR: e.name === 'wpe.weight' ? { name: 'position' } : null, axisC: e.name === 'wpe.weight' ? { name: 'hidden dim' } : null }));
    }
    return finish(sp);
  }
  return { forget, finish, mk, openPack, loadSample, openFile, attachB, avail, field, thumb, surveyAll, tracks, spectrum, label, classify, layerOf, BENCH, stagesOf, halfBits, synth, bitsChanged };
})();
