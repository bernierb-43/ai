// ---- formats: read weight files where they are, a block of rows at a time ----------------------------------
const Formats = (() => {
  const DT = { F64: 8, F32: 4, F16: 2, BF16: 2, I64: 8, U64: 8, I32: 4, U32: 4, I16: 2, U16: 2, I8: 1, U8: 1, BOOL: 1 };
  function convert(buf, dtype) {                        // little-endian bytes of one dtype -> 32-bit floats
    switch (dtype) {
      case 'F32': return new Float32Array(buf);
      case 'F16': { const u = new Uint16Array(buf), H = Png.halfTable(), o = new Float32Array(u.length); for (let i = 0; i < u.length; i++) o[i] = H[u[i]]; return o; }
      case 'BF16': { const u = new Uint16Array(buf), o = new Float32Array(u.length), w = new Uint32Array(o.buffer); for (let i = 0; i < u.length; i++) w[i] = u[i] << 16; return o; }
      case 'F64': return Float32Array.from(new Float64Array(buf));
      case 'I64': { const u = new BigInt64Array(buf), o = new Float32Array(u.length); for (let i = 0; i < u.length; i++) o[i] = Number(u[i]); return o; }
      case 'U64': { const u = new BigUint64Array(buf), o = new Float32Array(u.length); for (let i = 0; i < u.length; i++) o[i] = Number(u[i]); return o; }
      case 'I32': return Float32Array.from(new Int32Array(buf));
      case 'U32': return Float32Array.from(new Uint32Array(buf));
      case 'I16': return Float32Array.from(new Int16Array(buf));
      case 'U16': return Float32Array.from(new Uint16Array(buf));
      case 'I8': return Float32Array.from(new Int8Array(buf));
      default: return Float32Array.from(new Uint8Array(buf));
    }
  }
  async function openSafetensors(file) {
    if (file.size < 16) throw new Error('This file is too short to be a safetensors file.');
    const n = Number(new DataView(await file.slice(0, 8).arrayBuffer()).getBigUint64(0, true));
    if (!(n > 1 && n < 3e8 && 8 + n <= file.size)) throw new Error('This does not look like a safetensors file: its first 8 bytes do not give a usable header length.');
    let json;
    try { json = JSON.parse(await file.slice(8, 8 + n).text()); } catch (e) { throw new Error('The header of this safetensors file is not readable JSON.'); }
    const base = 8 + n, out = [];
    for (const [name, t] of Object.entries(json)) {
      if (name === '__metadata__' || !t || !DT[t.dtype] || !Array.isArray(t.data_offsets)) continue;
      out.push({ name, dtype: t.dtype, shape: t.shape || [], begin: base + t.data_offsets[0], end: base + t.data_offsets[1] });
    }
    if (!out.length) throw new Error('No number tensors were found in this file.');
    out.sort((a, b) => a.begin - b.begin);
    return out;
  }
  async function openNpy(file) {
    const h = new Uint8Array(await file.slice(0, 12).arrayBuffer());
    if (h[0] !== 0x93 || String.fromCharCode(h[1], h[2], h[3], h[4], h[5]) !== 'NUMPY') throw new Error('This is not a .npy file.');
    const dv = new DataView(h.buffer), v1 = h[6] === 1, hl = v1 ? dv.getUint16(8, true) : dv.getUint32(8, true), off = v1 ? 10 : 12, txt = await file.slice(off, off + hl).text();
    const descr = (/'descr':\s*'([^']+)'/.exec(txt) || [])[1], shape = ((/'shape':\s*\(([^)]*)\)/.exec(txt) || [])[1] || '').split(',').map(s => s.trim()).filter(Boolean).map(Number);
    const map = { '<f4': 'F32', '<f2': 'F16', '<f8': 'F64', '<i8': 'I64', '<u8': 'U64', '<i4': 'I32', '<u4': 'U32', '<i2': 'I16', '<u2': 'U16', '|i1': 'I8', '|u1': 'U8', '|b1': 'BOOL' };
    if (!map[descr] || /'fortran_order':\s*True/.test(txt)) throw new Error('This .npy layout is not supported. It needs little-endian numbers stored in C order.');
    return [{ name: file.name.replace(/\.npy$/i, ''), dtype: map[descr], shape, begin: off + hl, end: file.size }];
  }
  // a tensor is shown as rows x columns: the first axis by everything else flattened; a vector is one row
  const dims = t => { const s = (t.shape || []).slice(); while (s.length > 2 && s[0] === 1) s.shift(); return !s.length ? [1, 1] : s.length === 1 ? [1, s[0]] : [s[0], s.slice(1).reduce((a, b) => a * b, 1)]; };
  async function stream(file, t, cb, opt = {}) {
    const [R, C] = dims(t), rowBytes = C * DT[t.dtype], m = opt.multiple || 1;
    let step = Math.max(1, Math.min(R, Math.floor(24e6 / rowBytes))); step = Math.max(m, step - step % m);
    for (let r = 0; r < R; r += step) {
      const n = Math.min(step, R - r), a = convert(await file.slice(t.begin + r * rowBytes, t.begin + (r + n) * rowBytes).arrayBuffer(), t.dtype);
      let b = null;
      if (opt.fileB) { const rb = C * DT[opt.tB.dtype]; b = convert(await opt.fileB.slice(opt.tB.begin + r * rb, opt.tB.begin + (r + n) * rb).arrayBuffer(), opt.tB.dtype); }
      cb(a, b, r, n);
      if (opt.tick) await opt.tick((r + n) / R);
    }
  }
  // want 'A' (this file), 'B' (second file) or 'D' (second minus first). Tensors above `cap` cells are reduced by whole
  // factors, each cell keeping the entry of largest size with its sign.
  async function read(file, t, want, opt = {}) {
    const [R, C] = dims(t), cap = opt.cap || 48e6;
    let f = 1; while (Math.ceil(R / Math.min(f, R)) * Math.ceil(C / Math.min(f, C)) > cap) f++;
    const fr = Math.min(f, R), fc = Math.min(f, C), rows = Math.ceil(R / fr), cols = Math.ceil(C / fc), out = new Float32Array(rows * cols), two = want === 'D';
    const src = want === 'B' ? opt.fileB : file, ts = want === 'B' ? opt.tB : t;
    await stream(src, ts, (a, b, r0, n) => {
      if (two) for (let i = 0; i < a.length; i++) a[i] = b[i] - a[i];
      if (f === 1) { out.set(a, r0 * C); return; }
      for (let i = 0; i < n; i++) {
        const oi = Math.floor((r0 + i) / fr) * cols, base = i * C;
        for (let j = 0; j < C; j++) { const v = a[base + j], k = oi + Math.floor(j / fc); if (Math.abs(v) > Math.abs(out[k])) out[k] = v; }
      }
    }, two ? { fileB: opt.fileB, tB: opt.tB, multiple: fr, tick: opt.tick } : { multiple: fr, tick: opt.tick });
    return { data: out, rows, cols, red: f > 1 ? { fr, fc, R, C } : null };
  }
  // one pass over a tensor: summary numbers, a 48 x 48 reduction, and the sum of squares along each axis
  async function survey(file, t, opt = {}) {
    const [R, C] = dims(t), th = Math.min(48, R), tw = Math.min(48, C), two = !!opt.fileB;
    const s = { n: R * C, min: Infinity, max: -Infinity, sum: 0, sq: 0, zeros: 0 }, thumb = new Float32Array(th * tw), rowSq = new Float64Array(R), colSq = new Float64Array(C);
    const d = two ? { sq: 0, same: 0, thumb: new Float32Array(th * tw), rowSq: new Float64Array(R), colSq: new Float64Array(C) } : null;
    const cj = new Int32Array(C); for (let j = 0; j < C; j++) cj[j] = Math.min(tw - 1, Math.floor(j * tw / C));
    await stream(file, t, (a, b, r0, n) => {
      for (let i = 0; i < n; i++) {
        const r = r0 + i, ti = Math.min(th - 1, Math.floor(r * th / R)) * tw, base = i * C; let rs = 0, rd = 0;
        for (let j = 0; j < C; j++) {
          const v = a[base + j], q = v * v, k = ti + cj[j];
          if (v < s.min) s.min = v; if (v > s.max) s.max = v; s.sum += v; rs += q; colSq[j] += q; if (v === 0) s.zeros++;
          if (Math.abs(v) > Math.abs(thumb[k])) thumb[k] = v;
          if (two) { const e = b[base + j] - v; if (e === 0) d.same++; else { const q2 = e * e; rd += q2; d.colSq[j] += q2; if (Math.abs(e) > Math.abs(d.thumb[k])) d.thumb[k] = e; } }
        }
        rowSq[r] = rs; s.sq += rs; if (two) { d.rowSq[r] = rd; d.sq += rd; }
      }
    }, two ? { fileB: opt.fileB, tB: opt.tB, tick: opt.tick } : { tick: opt.tick });
    const mean = s.sum / s.n;
    return { stats: { n: s.n, min: s.min, max: s.max, mean, sd: Math.sqrt(Math.max(0, s.sq / s.n - mean * mean)), zeros: s.zeros }, thumb, th, tw, rowSq, colSq, sq: s.sq,
      move: two ? { rel: Math.sqrt(d.sq / (s.sq || 1)), same: d.same / s.n, rms: Math.sqrt(d.sq / s.n), thumb: d.thumb, rowSq: d.rowSq, colSq: d.colSq } : null };
  }
  return { DT, dims, openSafetensors, openNpy, read, survey };
})();
