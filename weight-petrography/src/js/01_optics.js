// ---- optics: the colours a birefringent plate shows between polarisers, computed from first principles ------
// Transmission between crossed polarisers, plate at 45 degrees: T(lambda) = sin^2(pi * Gamma / lambda),
// Gamma = thickness * birefringence [nm]. Colour = integral of source(lambda) * T(lambda) * colour-matching functions.
const Optics = (() => {
  const g = (l, mu, s1, s2) => { const t = (l - mu) / (l < mu ? s1 : s2); return Math.exp(-0.5 * t * t); };
  // CIE 1931 2-degree colour-matching functions, analytic fit of Wyman, Sloan and Shirley (2013)
  const xbar = l => 1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2);
  const ybar = l => 0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1);
  const zbar = l => 1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8);
  const planck = (l, T) => 1 / (Math.pow(l / 560, 5) * (Math.exp(1.4388e7 / (l * T)) - 1));   // lamp: black body, 6500 K
  const LAM = []; for (let l = 380; l <= 780; l += 4) LAM.push(l);
  const SX = LAM.map(l => planck(l, 6500) * xbar(l)), SY = LAM.map(l => planck(l, 6500) * ybar(l)), SZ = LAM.map(l => planck(l, 6500) * zbar(l));
  const toRGB = (x, y, z) => [3.2406 * x - 1.5372 * y - 0.4986 * z, -0.9689 * x + 1.8758 * y + 0.0415 * z, 0.0557 * x - 0.2040 * y + 1.0570 * z];
  const sum = a => a.reduce((p, q) => p + q, 0);
  const WHITE = toRGB(sum(SX), sum(SY), sum(SZ));                                              // camera balanced on the lamp
  function linear(gamma) {
    let x = 0, y = 0, z = 0;
    for (let i = 0; i < LAM.length; i++) { const s = Math.sin(Math.PI * gamma / LAM[i]), t = s * s; x += t * SX[i]; y += t * SY[i]; z += t * SZ[i]; }
    const c = toRGB(x, y, z);
    return [clamp(c[0] / WHITE[0], 0, 1), clamp(c[1] / WHITE[1], 0, 1), clamp(c[2] / WHITE[2], 0, 1)];
  }
  const enc = v => (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055);
  const GMAX = 2750;                                    // five orders of 550 nm
  const LIN = new Float32Array((GMAX + 1) * 3), XPL = new Uint8ClampedArray((GMAX + 1) * 3);
  for (let G = 0; G <= GMAX; G++) { const c = linear(G); for (let k = 0; k < 3; k++) { LIN[G * 3 + k] = c[k]; XPL[G * 3 + k] = Math.round(255 * enc(c[k])); } }
  const GAM = new Uint8ClampedArray(4097); for (let i = 0; i <= 4096; i++) GAM[i] = Math.round(255 * enc(i / 4096));
  // plane light: a dark-centred two-colour scale. Size is lightness, sign is hue (amber below zero, blue above),
  // the same convention as the accessory plate: addition goes blue, subtraction goes yellow.
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  function ramp(stops) {
    const S = stops.map(([t, h]) => [t, hex(h)]);
    return t => { let i = 1; while (i < S.length - 1 && t > S[i][0]) i++; const [t0, a] = S[i - 1], [t1, b] = S[i], u = clamp((t - t0) / (t1 - t0), 0, 1); return [0, 1, 2].map(k => a[k] + (b[k] - a[k]) * u); };
  }
  const POS = ramp([[0, '#0b0d10'], [0.28, '#17335c'], [0.6, '#3b86e6'], [1, '#e2f2ff']]);
  const NEG = ramp([[0, '#0b0d10'], [0.28, '#553110'], [0.6, '#d48a22'], [1, '#fff3c2']]);
  const PPL = new Uint8ClampedArray(1024 * 3);
  for (let i = 0; i < 1024; i++) { const t = (i - 511.5) / 511.5, c = t >= 0 ? POS(t) : NEG(-t); for (let k = 0; k < 3; k++) PPL[i * 3 + k] = Math.round(c[k]); }
  const SEQ = ramp([[0, '#2a3a4f'], [0.5, '#5aa0d8'], [1, '#e8f6ff']]);                    // one hue, dim to bright, for order along an axis
  const order = G => (G <= 0 ? 0 : Math.floor(G / 550) + 1);
  const ROMAN = ['', 'I', 'II', 'III', 'IV', 'V', 'VI'];
  return { GMAX, LIN, XPL, GAM, PPL, SEQ, linear, enc, order, ROMAN, PLATE: 550 };
})();
