#!/usr/bin/env python3
# Thin-section specimens for Weight Petrography: a few weight matrices of each model, saved as 16-bit rasters
# (the app's "planes-f16" PNG: high bytes, then low bytes, one row of pixels per row of weights).
# src: internal (open-weight models only). Only the named tensors are read, by byte range.
#   python specimens.py --ids a/b,c/d --dir records/specimens [--deadline T]
import argparse, json, os, re, struct, sys, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weightprov as wp


def png_planes_f16(a, meta):
    """2-D float array -> PNG bytes (8-bit grey, two planes). Values are scaled by 2**pow2 so they use the f16 range well."""
    a = np.asarray(a, np.float32)
    m = float(np.abs(a).max()) or 1.0
    pow2 = int(np.floor(np.log2(30000.0 / m)))              # largest power of two that keeps |a| * 2**pow2 under 30,000
    pow2 = max(-20, min(20, pow2))
    h = (a * np.float32(2.0 ** pow2)).astype(np.float16).view(np.uint16)
    rows, cols = a.shape
    img = np.concatenate([(h >> 8).astype(np.uint8), (h & 255).astype(np.uint8)], 0)   # (2*rows, cols)
    raw = b''.join(b'\x00' + img[r].tobytes() for r in range(img.shape[0]))
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    meta = dict(meta, enc='planes-f16', rows=rows, cols=cols, pow2=pow2)
    txt = json.dumps(meta).encode('ascii', 'backslashreplace')
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', cols, 2 * rows, 8, 0, 0, 0, 0)) +
            chunk(b'tEXt', b'weights\x00' + txt) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))


def pick(shapes):
    L = 0
    while 'h.%d.attn.c_proj.weight' % L in shapes:
        L += 1
    want = ['wpe.weight', 'h.0.attn.c_proj.weight']
    if L > 1:
        want.append('h.%d.attn.c_proj.weight' % (L - 1))
    return [w for w in want if w in shapes], L


def run(repo, out_dir, log):
    t0 = time.time()
    mdl, info, cfg = wp.open_model(dict(repo=repo), mode='http', log=log)
    shapes = {wp.canon(k): e.shape for k, e in mdl.entries.items()}
    names, L = pick(shapes)
    turned = wp.stored_turned(mdl.shapes())
    T = wp.Loaded(mdl, repo, cfg, info, names=names).t
    d = os.path.join(out_dir, re.sub(r'[^A-Za-z0-9._-]', '_', repo.replace('/', '__')))
    os.makedirs(d, exist_ok=True)
    rec = dict(repo=repo, sha=info.get('sha') or '', layers=L, turned=bool(turned), src='internal', tensors=[])
    for k in names:
        a = np.asarray(T[k], np.float32)
        if turned and a.ndim == 2 and k != 'wpe.weight':
            a = a.T
        fn = k.replace('.', '_') + '.png'
        open(os.path.join(d, fn), 'wb').write(png_planes_f16(a, dict(name=k, model=repo, src='internal')))
        q = np.abs(a).ravel()
        rec['tensors'].append(dict(name=k, shape=list(a.shape), file=fn, stats=dict(
            n=int(a.size), min=float(a.min()), max=float(a.max()), mean=float(a.mean()), sd=float(a.std()),
            w99=float(np.quantile(q, 0.99)), zeros=int((a == 0).sum()))))
    json.dump(rec, open(os.path.join(d, 'specimen.json'), 'w'), indent=1)
    log('%s: %s in %.0f s' % (repo, ', '.join(names), time.time() - t0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True)
    ap.add_argument('--dir', default='records/specimens')
    ap.add_argument('--deadline', type=float, default=0)
    a = ap.parse_args(argv)
    log = lambda *x: print(time.strftime('%H:%M:%S'), *x, flush=True)
    left = 0
    for repo in [s for s in a.ids.split(',') if s]:
        if os.path.exists(os.path.join(a.dir, re.sub(r'[^A-Za-z0-9._-]', '_', repo.replace('/', '__')), 'specimen.json')):
            continue
        if a.deadline and time.time() > a.deadline:
            left += 1
            continue
        try:
            run(repo, a.dir, log)
        except Exception as ex:
            log('%s: not read (%s: %s)' % (repo, type(ex).__name__, ex))
    return 3 if left else 0


if __name__ == '__main__':
    sys.exit(main())
