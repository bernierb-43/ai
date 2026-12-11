'use strict';
// Weight Petrography. Brigid Bernier and Claude (Anthropic), December 2026.
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const nextFrame = () => new Promise(r => requestAnimationFrame(() => r()));
const pause = () => new Promise(r => setTimeout(r, 0));
const fmtInt = n => Math.round(Number(n)).toLocaleString('en-US');
function fmtNum(v, sig = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return 'n/a';
  if (!isFinite(v)) return v > 0 ? '+inf' : '-inf';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e6 || a < 1e-3) return v.toExponential(Math.max(0, sig - 1));
  return String(Number(v.toPrecision(sig)));
}
const fmtPct = (f, d = 2) => (100 * f).toFixed(d) + '%';
function fmtBytes(b) { return b >= 1e9 ? (b / 1e9).toFixed(2) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(1) + ' MB' : b >= 1e3 ? (b / 1e3).toFixed(0) + ' kB' : b + ' B'; }
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k);
  return e;
}
function niceStep(span, target) {
  const raw = span / Math.max(1, target), p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}
function hexBits(u32) { return '0x' + (u32 >>> 0).toString(16).toUpperCase().padStart(8, '0'); }
const F32 = new Float32Array(1), U32 = new Uint32Array(F32.buffer);
function bitsOf(v) { F32[0] = v; return U32[0]; }
function argsort(keys, desc) {
  const idx = new Int32Array(keys.length);
  for (let i = 0; i < idx.length; i++) idx[i] = i;
  const a = Array.from(idx);
  a.sort(desc ? (p, q) => keys[q] - keys[p] : (p, q) => keys[p] - keys[q]);
  idx.set(a);
  return idx;
}
