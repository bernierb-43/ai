// ---- png: weights stored losslessly as an image, and read back bit for bit ----------------------------------
const Png = (() => {
  const CRC = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; CRC[n] = c >>> 0; }
  const crc32 = u8 => { let c = 0xFFFFFFFF; for (let i = 0; i < u8.length; i++) c = CRC[(c ^ u8[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; };
  async function pipe(u8, stream) { return new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(stream)).arrayBuffer()); }
  const canUnpack = typeof DecompressionStream !== 'undefined';
  let HT = null;
  function halfTable() {                                 // every 16-bit float as a 32-bit float
    if (HT) return HT;
    HT = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      HT[h] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * Math.pow(2, e - 15);
    }
    return HT;
  }
  async function decode(buf) {
    const u = new Uint8Array(buf), dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
    if (![137, 80, 78, 71, 13, 10, 26, 10].every((b, i) => u[i] === b)) throw new Error('This is not a PNG file.');
    if (!canUnpack) throw new Error('This browser cannot unpack the rasters. Update it, or open the page in a current browser.');
    let p = 8, w = 0, h = 0, bd = 8, ct = 0, il = 0, meta = null;
    const idat = [], td = new TextDecoder('latin1');
    while (p + 12 <= u.length) {
      const n = dv.getUint32(p), tag = String.fromCharCode(u[p + 4], u[p + 5], u[p + 6], u[p + 7]), d = u.subarray(p + 8, p + 8 + n);
      if (tag === 'IHDR') { w = dv.getUint32(p + 8); h = dv.getUint32(p + 12); bd = u[p + 16]; ct = u[p + 17]; il = u[p + 20]; }
      else if (tag === 'IDAT') idat.push(d);
      else if (tag === 'tEXt') { const z = d.indexOf(0); if (z > 0 && td.decode(d.subarray(0, z)) === 'weights') { try { meta = JSON.parse(td.decode(d.subarray(z + 1))); } catch (e) { meta = null; } } }
      else if (tag === 'IEND') break;
      p += 12 + n;
    }
    const ch = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
    if (bd !== 8 || il || !ch) throw new Error('This PNG layout is not supported (needs 8 bits per channel, not interlaced).');
    let total = 0; for (const d of idat) total += d.length;
    const z = new Uint8Array(total); let o = 0; for (const d of idat) { z.set(d, o); o += d.length; }
    const raw = await pipe(z, new DecompressionStream('deflate')), stride = w * ch;
    if (raw.length < h * (stride + 1)) throw new Error('The PNG data is cut short.');
    const out = new Uint8Array(h * stride);
    for (let y = 0; y < h; y++) {
      const f = raw[y * (stride + 1)], src = y * (stride + 1) + 1, dst = y * stride;
      if (f === 0) { out.set(raw.subarray(src, src + stride), dst); continue; }
      for (let x = 0; x < stride; x++) {
        const a = x >= ch ? out[dst + x - ch] : 0, b = y ? out[dst + x - stride] : 0, c = x >= ch && y ? out[dst + x - stride - ch] : 0;
        let pr = 0;
        if (f === 1) pr = a; else if (f === 2) pr = b; else if (f === 3) pr = (a + b) >> 1;
        else if (f === 4) { const q = a + b - c, pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c); pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
        out[dst + x] = (raw[src + x] + pr) & 255;
      }
    }
    return { w, h, ch, bytes: out, meta };
  }
  function toFloat(dec) {
    const m = dec.meta;
    if (!m || !m.rows || !m.cols) throw new Error('This PNG does not carry weights. Only rasters saved by this page can be read back.');
    const rows = m.rows, cols = m.cols, n = rows * cols, B = dec.bytes, out = new Float32Array(n), u = new Uint32Array(out.buffer);
    if (m.enc === 'planes-f32') { if (B.length < 4 * n) throw new Error('The raster is cut short.'); for (let i = 0; i < n; i++) u[i] = ((B[i] << 24) | (B[n + i] << 16) | (B[2 * n + i] << 8) | B[3 * n + i]) >>> 0; }
    else if (m.enc === 'planes-f16') { if (B.length < 2 * n) throw new Error('The raster is cut short.'); const H = halfTable(), sc = Math.pow(2, -(m.pow2 || 0)); for (let i = 0; i < n; i++) out[i] = H[(B[i] << 8) | B[n + i]] * sc; }
    else if (m.enc === 'rgba-f32') { if (B.length < 4 * n) throw new Error('The raster is cut short.'); for (let i = 0, j = 0; i < n; i++, j += 4) u[i] = ((B[j] << 24) | (B[j + 1] << 16) | (B[j + 2] << 8) | B[j + 3]) >>> 0; }
    else throw new Error('Unknown raster encoding: ' + m.enc);
    return { data: out, rows, cols, meta: m };
  }
  // one weight = one pixel: #RRGGBBAA holds the 32 bits of the number, most significant byte first
  async function encodeFloat(f32, rows, cols, meta) {
    const u = new Uint32Array(f32.buffer, f32.byteOffset, rows * cols), stride = cols * 4, raw = new Uint8Array(rows * (stride + 1));
    for (let y = 0, i = 0; y < rows; y++) { let o = y * (stride + 1) + 1; for (let x = 0; x < cols; x++, i++) { const v = u[i]; raw[o++] = v >>> 24; raw[o++] = (v >>> 16) & 255; raw[o++] = (v >>> 8) & 255; raw[o++] = v & 255; } }
    const z = await pipe(raw, new CompressionStream('deflate'));
    const chunk = (tag, data) => { const b = new Uint8Array(12 + data.length), dv = new DataView(b.buffer); dv.setUint32(0, data.length); for (let i = 0; i < 4; i++) b[4 + i] = tag.charCodeAt(i); b.set(data, 8); dv.setUint32(8 + data.length, crc32(b.subarray(4, 8 + data.length))); return b; };
    const ihdr = new Uint8Array(13), dv = new DataView(ihdr.buffer); dv.setUint32(0, cols); dv.setUint32(4, rows); ihdr[8] = 8; ihdr[9] = 6;
    const txt = JSON.stringify(Object.assign({ enc: 'rgba-f32', rows, cols }, meta)).replace(/[\u0080-￿]/g, c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
    return new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('tEXt', new TextEncoder().encode('weights\0' + txt)), chunk('IDAT', z), chunk('IEND', new Uint8Array(0))], { type: 'image/png' });
  }
  return { decode, toFloat, encodeFloat, halfTable, canUnpack };
})();
