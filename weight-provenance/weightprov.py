#!/usr/bin/env python3
# weightprov.py - provenance readings for open-weight model files
# src: internal. Open-weight models only; nothing here touches or describes an API model.
# Brigid Bernier and Claude (Anthropic), December 2026
"""
Reads safetensors files and PyTorch zip checkpoints without running any code from
them, from disk or over HTTP byte ranges (Hugging Face `resolve` links), and
measures one model (B) against a reference (A):

  angle       theta = angle between the two weight vectors, in degrees
  stretch     ln(|B| / |A|)
  kind        bits changed, trailing zero bits, distinct values, rank of the change
  order-free  singular values; query-key, value-output and MLP in-out products
  restore     renumbered MLP neurons and rotated head channels put back, then angle
  layer map   which reference layer each layer of B resembles

Needs numpy. scipy is used for neuron matching when it is installed.

  python weightprov.py pair  A B                 (each a file path or  owner/name[@rev][:file])
  python weightprov.py batch manifest.json out.jsonl [--mode file|range] [--cache DIR]
"""
import collections, io, json, math, os, pickle, re, struct, sys, threading, time, zipfile
import urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:                      # scipy is optional
    _lsa = None

VERSION = '0.2'
ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://huggingface.co')
CH = 1 << 22                           # elements per chunk in the long sums


# ---------------------------------------------------------------- byte sources

class FileSource:
    kind = 'file'

    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        self._f = open(path, 'rb')
        self._lock = threading.Lock()
        self.nbytes = 0
        self.nreq = 0
        self.etag = None

    def read(self, start, end):
        with self._lock:
            self._f.seek(start)
            b = self._f.read(end - start)
        self.nbytes += len(b)
        self.nreq += 1
        return b

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass


_PACE = {'lock': threading.Lock(), 'next': 0.0, 'gap': float(os.environ.get('WP_HUB_GAP', '0.12'))}


def _pace():
    """At most about eight requests a second to the hub itself (signed file links are not counted)."""
    with _PACE['lock']:
        now = time.time()
        wait = _PACE['next'] - now
        _PACE['next'] = max(now, _PACE['next']) + _PACE['gap']
    if wait > 0:
        time.sleep(wait)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HttpSource:
    """Byte ranges over HTTP. Redirects are followed by hand, so that a token is
    sent only to the host it was given for."""
    kind = 'http'

    def __init__(self, url, token=None, timeout=120, retries=6):
        self.url = url
        self.token = token
        self.timeout = timeout
        self.retries = retries
        self._opener = urllib.request.build_opener(_NoRedirect)
        self._final = None
        self.size = None
        self.nbytes = 0
        self.nreq = 0
        self.etag = None
        self.read(0, 1)

    def _once(self, start, end):
        url = self._final or self.url
        fresh = self._final is None
        home = urllib.parse.urlsplit(self.url).netloc
        hops = 0
        while True:
            req = urllib.request.Request(url, headers={'Range': 'bytes=%d-%d' % (start, end - 1),
                                                       'User-Agent': 'weightprov/' + VERSION})
            if urllib.parse.urlsplit(url).netloc == home:
                _pace()
                if self.token:
                    req.add_header('Authorization', 'Bearer ' + self.token)
            try:
                r = self._opener.open(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                if e.code in (301, 302, 303, 307, 308) and hops < 8:
                    for h in ('X-Linked-Etag', 'ETag'):
                        if e.headers.get(h) and not self.etag:
                            self.etag = e.headers.get(h).strip('"')
                    url = urllib.parse.urljoin(url, e.headers.get('Location'))
                    hops += 1
                    continue
                if e.code in (401, 403, 404) and not fresh:      # the signed link ran out
                    self._final = None
                    url = self.url
                    hops = 0
                    fresh = True
                    continue
                raise
            with r:
                if r.status != 206:
                    raise IOError('the server ignored the byte range (HTTP %s)' % r.status)
                total = int(r.headers.get('Content-Range', 'bytes 0-0/0').rsplit('/', 1)[1])
                if not self.etag and r.headers.get('ETag'):
                    self.etag = r.headers.get('ETag').strip('"')
                data = r.read()
            if hops:
                self._final = url
            if self.size is None:
                self.size = total
            return data

    def read(self, start, end):
        if end <= start:
            return b''
        err = None
        for k in range(self.retries + 1):
            try:
                data = self._once(start, end)
                if len(data) != end - start:
                    raise IOError('short read: %d of %d bytes' % (len(data), end - start))
                self.nbytes += len(data)
                self.nreq += 1
                return data
            except urllib.error.HTTPError as e:
                if e.code in (400, 401, 403, 404, 416):
                    raise
                err = e
                if e.code == 429:
                    time.sleep(_retry_after(e, k))
                    continue
            except (urllib.error.URLError, OSError) as e:
                err = e
            time.sleep(min(20, 1.5 * 2 ** k))
        raise err

    def close(self):
        pass


def _retry_after(e, k):
    try:
        w = float(e.headers.get('Retry-After') or 0)
    except (TypeError, ValueError):
        w = 0.0
    return min(180.0, max(w, 5.0 * (k + 1)))


class _SrcFile(io.RawIOBase):
    """Seekable file view of a source, for zipfile."""

    def __init__(self, src, block=1 << 18):
        self.src = src
        self.pos = 0
        self.block = block
        self.cache = collections.OrderedDict()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.src.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.src.size - self.pos
        n = max(0, min(n, self.src.size - self.pos))
        out = bytearray()
        while n > 0:
            bi = self.pos // self.block
            if bi not in self.cache:
                s = bi * self.block
                self.cache[bi] = self.src.read(s, min(self.src.size, s + self.block))
                if len(self.cache) > 64:
                    self.cache.popitem(last=False)
            o = self.pos - bi * self.block
            take = self.cache[bi][o:o + n]
            if not take:
                break
            out += take
            self.pos += len(take)
            n -= len(take)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def fetch_to_file(src, path, chunk=64 << 20, threads=4):
    """Copy a whole source to disk in parallel byte ranges."""
    tmp = path + '.part'
    n = src.size
    with open(tmp, 'wb') as f:
        f.truncate(n)
    spans = [(s, min(n, s + chunk)) for s in range(0, n, chunk)]

    def one(span):
        b = src.read(*span)
        with open(tmp, 'r+b') as g:
            g.seek(span[0])
            g.write(b)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, spans))
    os.replace(tmp, path)
    return path


def hub_url(repo, filename, revision='main', endpoint=None):
    return '%s/%s/resolve/%s/%s' % ((endpoint or ENDPOINT).rstrip('/'), repo,
                                    urllib.parse.quote(revision, safe=''), urllib.parse.quote(filename))


def http_get(url, token=None, timeout=60, limit=4 << 20, want_headers=False):
    """A small GET with the same by-hand redirects. Returns bytes."""
    opener = urllib.request.build_opener(_NoRedirect)
    home = urllib.parse.urlsplit(url).netloc
    tries = 0
    for _ in range(40):
        req = urllib.request.Request(url, headers={'User-Agent': 'weightprov/' + VERSION})
        if urllib.parse.urlsplit(url).netloc == home:
            _pace()
            if token:
                req.add_header('Authorization', 'Bearer ' + token)
        try:
            with opener.open(req, timeout=timeout) as r:
                if want_headers:
                    return r.read(limit), r.headers
                return r.read(limit)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                url = urllib.parse.urljoin(url, e.headers.get('Location'))
                continue
            if e.code == 429 and tries < 8:
                time.sleep(_retry_after(e, tries))
                tries += 1
                continue
            raise
    raise IOError('too many redirects')


def hub_info(repo, endpoint=None, token=None):
    return json.loads(http_get('%s/api/models/%s' % ((endpoint or ENDPOINT).rstrip('/'), repo), token).decode('utf-8'))


# ---------------------------------------------------------------- file formats

_ITEM = {'f8': 8, 'f4': 4, 'f2': 2, 'bf16': 2, 'i8': 8, 'i4': 4, 'i2': 2, 'i1': 1, 'u1': 1, 'b1': 1,
         'u2': 2, 'u4': 4, 'u8': 8}
_NP = {'i8': '<i8', 'i4': '<i4', 'i2': '<i2', 'i1': 'i1', 'u1': 'u1', 'b1': '?', 'u2': '<u2', 'u4': '<u4', 'u8': '<u8'}
_ST = {'F64': 'f8', 'F32': 'f4', 'F16': 'f2', 'BF16': 'bf16', 'I64': 'i8', 'I32': 'i4', 'I16': 'i2',
       'I8': 'i1', 'U8': 'u1', 'BOOL': 'b1', 'U16': 'u2', 'U32': 'u4', 'U64': 'u8'}
_TORCH = {'DoubleStorage': 'f8', 'FloatStorage': 'f4', 'HalfStorage': 'f2', 'BFloat16Storage': 'bf16',
          'LongStorage': 'i8', 'IntStorage': 'i4', 'ShortStorage': 'i2', 'CharStorage': 'i1',
          'ByteStorage': 'u1', 'BoolStorage': 'b1'}
_FLOAT = ('f8', 'f4', 'f2', 'bf16')
Entry = collections.namedtuple('Entry', 'name dtype shape start end')


class _Stub(object):
    __slots__ = ('dtype', 'key', 'offset', 'shape', 'stride')

    def __init__(self, dtype, key, offset, shape, stride):
        self.dtype, self.key, self.offset, self.shape, self.stride = dtype, key, offset, shape, stride


def _rebuild_tensor(storage, offset, size, stride, *rest):
    return _Stub(storage[0], storage[1], int(offset), tuple(int(x) for x in size), tuple(int(x) for x in stride))


def _rebuild_parameter(data, *rest):
    return data


class _Safe(pickle.Unpickler):
    """Builds dictionaries and tensor descriptions, and refuses everything else.
    No object from the file is ever called, so the file cannot run code."""

    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return _rebuild_tensor
        if module == 'torch._utils' and name in ('_rebuild_parameter', '_rebuild_parameter_with_state'):
            return _rebuild_parameter
        if module == 'torch' and name in _TORCH:
            return _TORCH[name]
        raise pickle.UnpicklingError('refused: the file asks for %s.%s, which is not a plain tensor container'
                                     % (module, name))

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == 'storage' and isinstance(pid[1], str)):
            raise pickle.UnpicklingError('refused: unknown storage record')
        return (pid[1], str(pid[2]))


def _flatten(obj, prefix, out):
    if isinstance(obj, _Stub):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, _Stub)):
                _flatten(v, (prefix + '.' if prefix else '') + str(k), out)


def _decode(buf, dt, shape):
    if dt == 'f4':
        a = np.frombuffer(buf, '<f4')
    elif dt == 'f2':
        a = np.frombuffer(buf, '<f2').astype(np.float32)
    elif dt == 'bf16':
        a = (np.frombuffer(buf, '<u2').astype(np.uint32) << 16).view(np.float32)
    elif dt == 'f8':
        a = np.frombuffer(buf, '<f8').astype(np.float32)
    else:
        a = np.frombuffer(buf, _NP[dt])
    return a.reshape(shape)


_PREFIX = ('module.', 'model.', 'state_dict.', 'transformer.', 'base_model.')
_SKIP = re.compile(r'(^|\.)(attn|attention)\.(bias|masked_bias)$')


def canon(name):
    """Tensor name without the wrappers that libraries add in front."""
    again = True
    while again:
        again = False
        for p in _PREFIX:
            if name.startswith(p):
                name = name[len(p):]
                again = True
    return name


class Model:
    """Table of contents of one weight file: name -> dtype, shape and byte range."""

    def __init__(self, src, label=''):
        self.src = src
        self.label = label
        self.meta = {}
        self.notes = []
        self.entries = collections.OrderedDict()
        head = src.read(0, 16)
        if head[:4] == b'PK\x03\x04':
            self.fmt = 'torch-zip'
            self._zip()
        else:
            n = struct.unpack('<Q', head[:8])[0]
            if not (2 <= n <= (1 << 28) and 8 + n <= src.size and head[8:9] == b'{'):
                raise ValueError('not a safetensors file or a PyTorch zip file (older pickle formats are not read)')
            self.fmt = 'safetensors'
            self._st(n)
        self.canon = collections.OrderedDict((canon(k), k) for k in self.entries)

    def _st(self, n):
        h = json.loads(self.src.read(8, 8 + n).decode('utf-8'))
        base = 8 + n
        self.meta = h.pop('__metadata__', None) or {}
        for k, v in h.items():
            dt = _ST.get(v['dtype'])
            shape = tuple(int(x) for x in v['shape'])
            b, e = v['data_offsets']
            if dt is None:
                self.notes.append('skipped %s: dtype %s' % (k, v['dtype']))
                continue
            cnt = 1
            for x in shape:
                cnt *= x
            if e - b != cnt * _ITEM[dt] or b < 0 or base + e > self.src.size:
                raise ValueError('bad byte range for ' + k)
            if cnt:
                self.entries[k] = Entry(k, dt, shape, base + b, base + e)

    def _zip(self):
        zf = zipfile.ZipFile(_SrcFile(self.src))
        names = zf.namelist()
        pk = [n for n in names if n == 'data.pkl' or n.endswith('/data.pkl')]
        if len(pk) != 1:
            raise ValueError('not a PyTorch zip checkpoint')
        prefix = pk[0][:-len('data.pkl')]
        if prefix + 'byteorder' in names and zf.read(prefix + 'byteorder').strip() != b'little':
            raise ValueError('big-endian checkpoint')
        obj = _Safe(io.BytesIO(zf.read(pk[0]))).load()
        flat = collections.OrderedDict()
        _flatten(obj, '', flat)
        self._members = {}
        self._late = {}
        for name, s in flat.items():
            if s.dtype not in _ITEM:
                continue
            member = prefix + 'data/' + s.key
            if member not in self._members:
                zi = zf.getinfo(member)
                if zi.compress_type != 0:
                    raise ValueError('compressed storage')
                self._members[member] = [zi.header_offset, zi.file_size, None]
            size = self._members[member][1]
            item = _ITEM[s.dtype]
            cnt = 1
            for x in s.shape:
                cnt *= x
            want, acc = [], 1
            for x in reversed(s.shape):
                want.append(acc)
                acc *= x
            if cnt == 0:
                continue
            if cnt > 1 and tuple(reversed(want)) != s.stride:
                self.notes.append('skipped %s: not stored row by row' % name)
                continue
            if (s.offset + cnt) * item > size:
                raise ValueError('bad byte range for ' + name)
            self.entries[name] = Entry(name, s.dtype, s.shape, None, None)
            self._late[name] = (member, s.offset * item, cnt * item)

    def _locate(self, name):
        e = self.entries[name]
        if e.start is not None:
            return e
        member, rel, nbytes = self._late[name]
        m = self._members[member]
        if m[2] is None:                      # read the member's local header once
            lh = self.src.read(m[0], m[0] + 30)
            if lh[:4] != b'PK\x03\x04':
                raise ValueError('bad zip member')
            fl, xl = struct.unpack('<HH', lh[26:30])
            m[2] = m[0] + 30 + fl + xl
        e = Entry(name, e.dtype, e.shape, m[2] + rel, m[2] + rel + nbytes)
        self.entries[name] = e
        return e

    def shapes(self):
        return collections.OrderedDict((canon(k), (e.dtype, e.shape)) for k, e in self.entries.items())

    def load(self, names=None, floats_only=True, max_run=256 << 20, gap=1 << 16, rows=None):
        """Read tensors, joining neighbours into one read. Returns raw name -> array (float32 for floats).
        rows: raw name -> number of leading rows to read of a table."""
        want = [self.entries[n] for n in (names if names is not None else self.entries)]
        if floats_only:
            want = [e for e in want if e.dtype in _FLOAT]
        want = [self._locate(e.name) if e.start is None else e for e in want]
        for i, e in enumerate(want):
            r = (rows or {}).get(e.name)
            if r and len(e.shape) == 2 and e.shape[0] > r:
                want[i] = Entry(e.name, e.dtype, (r, e.shape[1]), e.start, e.start + r * e.shape[1] * _ITEM[e.dtype])
        want.sort(key=lambda e: e.start)
        out = {}
        i = 0
        while i < len(want):
            j, s, t = i, want[i].start, want[i].end
            while j + 1 < len(want) and want[j + 1].start - t <= gap and want[j + 1].end - s <= max_run:
                j += 1
                t = max(t, want[j].end)
            buf = memoryview(self.src.read(s, t))
            for e in want[i:j + 1]:
                out[e.name] = _decode(buf[e.start - s:e.end - s], e.dtype, e.shape)
            i = j + 1
        return out


class Loaded:
    """A model's float tensors in memory, under canonical names."""

    def __init__(self, model, label='', config=None, info=None, names=None, rows=None):
        if names is not None:
            names = [model.canon[n] for n in names if n in model.canon]
        raw = model.load(names, rows={model.canon[k]: v for k, v in (rows or {}).items() if k in model.canon})
        self.full_shape = {canon(k): e.shape for k, e in model.entries.items()}
        self.label = label or model.label
        self.fmt = model.fmt
        self.meta = model.meta
        self.notes = list(model.notes)
        self.config = config or {}
        self.info = info or {}
        self.size = model.src.size
        self.etag = getattr(model.src, 'etag', None)
        self.t = collections.OrderedDict()
        self.dtype = {}
        for k, a in raw.items():
            c = canon(k)
            if _SKIP.search(c):
                continue
            self.t[c] = a
            self.dtype[c] = model.entries[k].dtype
        if 'wte.weight' not in self.t and 'lm_head.weight' in self.t:
            self.t['wte.weight'] = self.t.pop('lm_head.weight')
            self.dtype['wte.weight'] = self.dtype.pop('lm_head.weight')
        self.n_all = len(model.entries)
        self.cache = {}

    @classmethod
    def from_arrays(cls, arrays, label='', config=None, dtype='f4'):
        self = cls.__new__(cls)
        self.label, self.fmt, self.meta, self.notes = label, 'memory', {}, []
        self.config, self.info, self.size, self.etag = config or {}, {}, 0, None
        self.t = collections.OrderedDict(arrays)
        self.full_shape = {k: a.shape for k, a in arrays.items()}
        self.dtype = {k: dtype for k in arrays}
        self.n_all = len(arrays)
        self.cache = {}
        return self

    def dtypes(self):
        return dict(collections.Counter(self.dtype.values()))


# ---------------------------------------------------------------- readings

def _sums(a, b):
    """|a|^2, |b|^2 and |b - a|^2 in float64."""
    af, bf = a.reshape(-1), b.reshape(-1)
    sa = sb = sd = 0.0
    for i in range(0, af.size, CH):
        x = af[i:i + CH].astype(np.float64)
        y = bf[i:i + CH].astype(np.float64)
        sa += float(x @ x)
        sb += float(y @ y)
        y -= x
        sd += float(y @ y)
    return sa, sb, sd


def angle_from_sums(sa, sb, sd):
    """Angle in degrees from the three sums. Uses the chord between the two unit
    vectors, |a/|a| - b/|b||^2 = (|b-a|^2 - (|a|-|b|)^2) / (|a||b|), which stays
    exact when the angle is tiny."""
    if not (sa > 0 and sb > 0):
        return float('nan')
    na, nb = math.sqrt(sa), math.sqrt(sb)
    c2 = max(0.0, (sd - (na - nb) ** 2) / (na * nb))
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(c2) / 2)))


def _sample(x, n=1 << 20):
    f = x.reshape(-1)
    return f[::max(1, f.size // n)]


def _bf16_bits(u):
    r = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return r & np.uint32(0xFFFF0000)


def bit_readings(a, b):
    """Bit-level readings on up to a million weights of two float32 arrays."""
    sa, sb = np.ascontiguousarray(_sample(a, 1 << 18)), np.ascontiguousarray(_sample(b, 1 << 18))
    xa, xb = sa.view(np.uint32), sb.view(np.uint32)
    bl = np.frexp((xa ^ xb).astype(np.float64))[1]          # 0 = same, 32 = sign differs
    q = np.percentile(bl, [5, 50, 95])
    with np.errstate(over='ignore', invalid='ignore'):
        f16 = sa.astype(np.float16).astype(np.float32).view(np.uint32)
    return dict(bits_p5=float(q[0]), bits_med=float(q[1]), bits_p95=float(q[2]),
                tz13=float(np.mean((xb & np.uint32(0x1FFF)) == 0)), tz16=float(np.mean((xb & np.uint32(0xFFFF)) == 0)),
                tz13_ref=float(np.mean((xa & np.uint32(0x1FFF)) == 0)),
                distinct=int(np.unique(xb).size), n_sample=int(xb.size),
                f16_exact=float(np.mean(f16 == xb)), bf16_exact=float(np.mean(_bf16_bits(xa) == xb)))


def _gram_eigs(x):
    """Squared singular values of a matrix, largest first, through the smaller Gram matrix in float64."""
    m, n = x.shape
    if m <= n:
        y = x.astype(np.float64)
        g = y @ y.T
    else:
        g = np.zeros((n, n))
        step = max(1, (1 << 23) // n)
        for i in range(0, m, step):
            y = x[i:i + step].astype(np.float64)
            g += y.T @ y
    return np.clip(np.linalg.eigvalsh(g)[::-1], 0, None)


def change_readings(a, b):
    """Shape of the change B - A for a matrix: rank, rows and columns touched, tails."""
    m, n = a.shape
    step = max(1, (1 << 23) // n)
    g = np.zeros((n, n)) if m > n else None
    rows = np.zeros(m, bool)
    cols = np.zeros(n, bool)
    s2 = s4 = 0.0
    cnt = 0
    parts = []
    for i in range(0, m, step):
        d = b[i:i + step].astype(np.float64) - a[i:i + step].astype(np.float64)
        nz = d != 0
        rows[i:i + step] = nz.any(1)
        cols |= nz.any(0)
        v = d[nz]
        s2 += float(v @ v)
        s4 += float((v * v) @ (v * v))
        cnt += v.size
        if g is not None:
            g += d.T @ d
        else:
            parts.append(d)
    if cnt == 0:
        return dict(rank=0.0, noise_rank=0.0, rows_moved=0.0, cols_moved=0.0, kurt=float('nan'))
    if g is None:
        d = np.concatenate(parts)
        g = d @ d.T
    w = np.clip(np.linalg.eigvalsh(g)[::-1], 0, None)
    mr, nc = int(rows.sum()), int(cols.sum())
    return dict(rank=float(w.sum() / w[0]) if w[0] > 0 else 0.0,
                noise_rank=float(mr * nc / (math.sqrt(mr) + math.sqrt(nc)) ** 2),
                rows_moved=mr / m, cols_moved=nc / n,
                kurt=float(cnt * s4 / (s2 * s2)) if s2 > 0 else float('nan'))


def split_role(name):
    """('h.*.attn.c_attn.weight', 3) for 'h.3.attn.c_attn.weight'; (name, None) with no layer number."""
    parts = name.split('.')
    for i, p in enumerate(parts):
        if p.isdigit():
            return '.'.join(parts[:i] + ['*'] + parts[i + 1:]), int(p)
    return name, None


def _fit(a, b, flipped):
    """Bring b to a's layout. Returns (a, b, note) or None when the two cannot be compared."""
    if a.shape == b.shape:
        if flipped and a.ndim == 2:                      # square matrix in a file that stores matrices turned
            return a, np.ascontiguousarray(b.T), 't?'
        return a, b, ''
    if a.ndim == 2 and b.ndim == 2:
        if b.shape == a.shape[::-1]:
            return a, np.ascontiguousarray(b.T), 't'
        if a.shape[1] == b.shape[1]:
            r = min(a.shape[0], b.shape[0])
            return a[:r], b[:r], 'rows %d' % r
    return None


def reconcile(A, B):
    """Tensors of B laid out like A's, for every name the two share. name -> (a, b, note)."""
    shared = [k for k in A.t if k in B.t]
    flipped = any(A.t[k].ndim == 2 and A.t[k].shape[0] != A.t[k].shape[1] and B.t[k].shape == A.t[k].shape[::-1]
                  for k in shared) or bool(getattr(A, 'turned', False)) != bool(getattr(B, 'turned', False))
    out = collections.OrderedDict()
    for k in shared:
        f = _fit(A.t[k], B.t[k], flipped)
        if f is None:
            continue
        a, b, note = f
        if note == 't?':                                  # keep whichever way round is closer
            s1, s2 = _sums(a, B.t[k]), _sums(a, b)
            if angle_from_sums(*s1) <= angle_from_sums(*s2):
                b, note = B.t[k], ''
            else:
                note = 't'
        out[k] = (a, b, note)
    return out, flipped


def layer_map(A, B, pairs):
    """For each layer of B, the layer of A whose largest matrix it is closest to."""
    roles = collections.defaultdict(dict)
    for k, (a, b, _) in pairs.items():
        role, li = split_role(k)
        if li is not None and a.ndim == 2 and a.shape == b.shape:
            roles[role][li] = a.size
    if not roles:
        return None
    role = max(sorted(roles), key=lambda r: (len(roles[r]), max(roles[r].values())))
    la = sorted(int(split_role(k)[1]) for k in A.t if split_role(k)[0] == role)
    lb = sorted(int(split_role(k)[1]) for k in B.t if split_role(k)[0] == role)
    name = lambda i: role.replace('*', str(i), 1)
    shape = A.t[name(la[0])].shape
    flip = pairs[name(lb[0])][2] == 't' if name(lb[0]) in pairs else False

    def unit(T, i, turn):
        x = T[name(i)]
        if turn:
            x = x.T
        if x.shape != shape:
            return None
        v = x.reshape(-1).astype(np.float64)
        return v / max(1e-300, math.sqrt(float(v @ v)))

    ua = [unit(A.t, i, False) for i in la]
    out = []
    for i in lb:
        v = unit(B.t, i, flip)
        if v is None:
            out.append(None)
            continue
        cs = [float(v @ u) if u is not None else -2.0 for u in ua]
        j = int(np.argmax(cs))
        here = cs[la.index(i)] if i in la else None
        out.append(dict(layer=i, best=la[j], best_deg=math.degrees(math.acos(max(-1.0, min(1.0, cs[j])))),
                        here_deg=None if here is None else math.degrees(math.acos(max(-1.0, min(1.0, here))))))
    return dict(role=role, rows=out)


# ---- GPT-2 layout: the order-free quantities and the restoration

def gpt2_layout(T, config=None):
    L = 0
    while 'h.%d.attn.c_attn.weight' % L in T and 'h.%d.mlp.c_fc.weight' % L in T:
        L += 1
    if L == 0:
        return None
    w = T['h.0.attn.c_attn.weight']
    if w.ndim != 2 or w.shape[1] != 3 * w.shape[0]:
        return None
    d = w.shape[0]
    H = int((config or {}).get('n_head') or max(1, d // 64))
    if d % H:
        return None
    return L, d, H


def _heads(T, i, d, H):
    """Per head: (Wq, Wk, Wv, Wo^T), each d x d/H, in float64."""
    w = T['h.%d.attn.c_attn.weight' % i].astype(np.float64)
    o = T['h.%d.attn.c_proj.weight' % i].astype(np.float64)
    r = d // H
    return [(w[:, h * r:(h + 1) * r], w[:, d + h * r:d + (h + 1) * r], w[:, 2 * d + h * r:2 * d + (h + 1) * r],
             o[h * r:(h + 1) * r].T) for h in range(H)]


def _pc(Pa, Qa, Pb, Qb):
    """Cosine between the products Pa Qa^T and Pb Qb^T without forming them."""
    num = float(np.sum((Pa.T @ Pb) * (Qa.T @ Qb)))
    na = float(np.sum((Pa.T @ Pa) * (Qa.T @ Qa)))
    nb = float(np.sum((Pb.T @ Pb) * (Qb.T @ Qb)))
    return num / math.sqrt(na * nb) if na > 0 and nb > 0 else float('nan')


def _ps(P, Q):
    """Singular values of P Q^T, largest first."""
    w = np.linalg.eigvals((P.T @ P) @ (Q.T @ Q)).real
    return np.sqrt(np.clip(np.sort(w)[::-1], 0, None))


def _assign(c):
    """Pairing that maximises the summed score: scipy when present, else greedy."""
    if _lsa is not None:
        r, k = _lsa(-c)
        p = np.empty(c.shape[0], int)
        p[r] = k
        return p
    p = -np.ones(c.shape[0], int)
    used = np.zeros(c.shape[1], bool)
    for i in np.argsort(-c.max(1)):
        row = np.where(used, -np.inf, c[i])
        p[i] = int(np.argmax(row))
        used[p[i]] = True
    return p


def invariants(A, B, lay, lmap=None):
    """Quantities that no renumbering of neurons or re-mixing of head channels changes."""
    L, d, H = lay
    La, Lb = gpt2_layout(A.t, A.config)[0], gpt2_layout(B.t, B.config)[0]
    qk, ov, mlp, qks, ovs, mls, inplace = [], [], [], [], [], [], []
    for i in range(Lb):
        j = lmap[i] if lmap else i
        if j is None or j >= La:
            continue
        ha, hb = _heads(A.t, j, d, H), _heads(B.t, i, d, H)
        c = np.array([[_pc(pa[0], pa[1], pb[0], pb[1]) for pb in hb] for pa in ha])
        p = _assign(np.nan_to_num(c))
        inplace.append(float(np.mean(p == np.arange(H))))
        for h in range(H):
            pa, pb = ha[h], hb[p[h]]
            qk.append(float(c[h, p[h]]))
            ov.append(_pc(pa[2], pa[3], pb[2], pb[3]))
            sa, sb = _ps(pa[0], pa[1]), _ps(pb[0], pb[1])
            qks.append(float(np.linalg.norm(sb - sa) / np.linalg.norm(sa)))
            sa, sb = _ps(pa[2], pa[3]), _ps(pb[2], pb[3])
            ovs.append(float(np.linalg.norm(sb - sa) / np.linalg.norm(sa)))
        ma = A.t['h.%d.mlp.c_fc.weight' % j].astype(np.float64) @ A.t['h.%d.mlp.c_proj.weight' % j].astype(np.float64)
        mb = B.t['h.%d.mlp.c_fc.weight' % i].astype(np.float64) @ B.t['h.%d.mlp.c_proj.weight' % i].astype(np.float64)
        mlp.append(float(np.sum(ma * mb) / math.sqrt(np.sum(ma * ma) * np.sum(mb * mb))))
        sa, sb = np.linalg.svd(ma, compute_uv=False), np.linalg.svd(mb, compute_uv=False)
        mls.append(float(np.linalg.norm(sb - sa) / np.linalg.norm(sa)))
    med = lambda v: float(np.median(v)) if len(v) else float('nan')
    return dict(qk_cos_med=med(qk), qk_cos_min=float(np.min(qk)) if qk else float('nan'), ov_cos_med=med(ov),
                mlp_cos_med=med(mlp), mlp_cos_min=float(np.min(mlp)) if mlp else float('nan'),
                qk_spec_med=med(qks), ov_spec_med=med(ovs), mlp_spec_med=med(mls), heads_in_place=med(inplace))


def restore(A, B, lay, lmap=None):
    """Undo renumbered MLP neurons and rotated or reordered head channels in B, then measure the angle to A."""
    L, d, H = lay
    La, Lb = gpt2_layout(A.t, A.config)[0], gpt2_layout(B.t, B.config)[0]
    r = d // H
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    mutual, mcos, rawacc = [], [], collections.defaultdict(lambda: [0.0, 0.0, 0.0])

    def add(role, x, y, y_raw):
        for store, yy in ((acc, y), (rawacc, y_raw)):
            s = _sums(x, yy)
            for q in range(3):
                store[role][q] += s[q]

    for i in range(Lb):
        j = lmap[i] if lmap else i
        if j is None or j >= La:
            continue
        # MLP: match neurons on their input weights, bias and output weights together
        fa, fb = A.t['h.%d.mlp.c_fc.weight' % j], B.t['h.%d.mlp.c_fc.weight' % i]
        pa, pb = A.t['h.%d.mlp.c_proj.weight' % j], B.t['h.%d.mlp.c_proj.weight' % i]
        ba, bb = A.t.get('h.%d.mlp.c_fc.bias' % j), B.t.get('h.%d.mlp.c_fc.bias' % i)
        sig = lambda f, b_, p: np.concatenate([f, (b_ if b_ is not None else np.zeros(f.shape[1], np.float32))[None], p.T])
        sa, sb = sig(fa, ba, pa).astype(np.float64), sig(fb, bb, pb).astype(np.float64)
        sa /= np.maximum(1e-300, np.linalg.norm(sa, axis=0))
        sb /= np.maximum(1e-300, np.linalg.norm(sb, axis=0))
        c = sa.T @ sb                                         # A neuron x B neuron
        best_b, best_a = c.argmax(1), c.argmax(0)
        mu = best_a[best_b] == np.arange(c.shape[0])
        mutual.append(float(mu.mean()))
        p = best_b if mu.all() else _assign(c)
        mcos.append(float(np.median(c[np.arange(c.shape[0]), p])))
        add('mlp.c_fc', fa, np.ascontiguousarray(fb[:, p]), fb)
        add('mlp.c_proj', pa, np.ascontiguousarray(pb[p]), pb)
        # attention: pair heads on their query-key products, then rotate each head's channels back
        ha, hb = _heads(A.t, j, d, H), _heads(B.t, i, d, H)
        ch = np.array([[_pc(x[0], x[1], y[0], y[1]) for y in hb] for x in ha])
        hp = _assign(np.nan_to_num(ch))
        wa = A.t['h.%d.attn.c_attn.weight' % j]
        wb = B.t['h.%d.attn.c_attn.weight' % i]
        oa, ob = A.t['h.%d.attn.c_proj.weight' % j], B.t['h.%d.attn.c_proj.weight' % i]
        w2 = np.empty(wb.shape, np.float64)
        o2 = np.empty(ob.shape, np.float64)
        for h in range(H):
            (qa, ka, va, ta), (qb, kb, vb, tb) = ha[h], hb[hp[h]]
            u, _, vt = np.linalg.svd(qb.T @ qa + kb.T @ ka)
            R = u @ vt
            u, _, vt = np.linalg.svd(vb.T @ va + tb.T @ ta)
            R2 = u @ vt
            w2[:, h * r:(h + 1) * r] = qb @ R
            w2[:, d + h * r:d + (h + 1) * r] = kb @ R
            w2[:, 2 * d + h * r:2 * d + (h + 1) * r] = vb @ R2
            o2[h * r:(h + 1) * r] = (tb @ R2).T
        add('attn.c_attn', wa, w2.astype(np.float32), wb)
        add('attn.c_proj', oa, o2.astype(np.float32), ob)
    out = {}
    tot, raw = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    for role in acc:
        out[role] = dict(restored_deg=angle_from_sums(*acc[role]), raw_deg=angle_from_sums(*rawacc[role]))
        for q in range(3):
            tot[q] += acc[role][q]
            raw[q] += rawacc[role][q]
    out['blocks'] = dict(restored_deg=angle_from_sums(*tot), raw_deg=angle_from_sums(*raw))
    out['mlp_mutual'] = float(np.mean(mutual)) if mutual else float('nan')
    out['mlp_match_cos'] = float(np.median(mcos)) if mcos else float('nan')
    return out


CODE = os.environ.get('WP_CODE', '')        # the commit of the code that wrote a row (set by the workflow when a job starts)


def append_rows(path, cols, rows):
    """Append rows (dictionaries) to a CSV file under the header `cols`.
    If the file already has another header, it is first rewritten under the union of both headers, every old value
    kept under its own column name, so a value can never land under the wrong column. A file holding a row that
    does not fit its own header is refused and left untouched."""
    import csv
    cols = list(cols)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    cell = lambda r, c: '' if r.get(c) is None else (_r(r[c], 5) if isinstance(r.get(c), float) else r[c])
    header = cols
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline='') as f:
            rd = csv.reader(f)
            old = next(rd)
            if old != cols:
                prev = list(rd)
                bad = [i + 2 for i, r in enumerate(prev) if len(r) != len(old)]
                if bad:
                    raise ValueError('%s: line %d does not fit the header of the file; repair the file before adding to it' % (path, bad[0]))
                header = cols + [c for c in old if c not in cols]
                tmp = path + '.tmp'
                with open(tmp, 'w', newline='') as g:
                    w = csv.writer(g)
                    w.writerow(header)
                    for r in prev:
                        dct = dict(zip(old, r))
                        w.writerow([dct.get(c, '') for c in header])
                os.replace(tmp, path)
        with open(path, 'a', newline='') as f:
            w = csv.writer(f)
            for r in rows:
                w.writerow([cell(r, c) for c in header])
        return header
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([cell(r, c) for c in header])
    return header


def _r(x, n=6):
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, float):
        return None if (math.isnan(x) or math.isinf(x)) else float('%.*g' % (n, x))
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, n) for v in x]
    if isinstance(x, np.generic):
        return _r(x.item(), n)
    return x


def pair_readings(A, B, deep=True, do_restore='auto', do_invariants=True, deep_names=None):
    """All readings of model B against reference A. Returns one JSON-ready record."""
    t0 = time.time()
    pairs, flipped = reconcile(A, B)
    rec = dict(src='internal', tool='weightprov ' + VERSION,
               cand=dict(label=B.label, fmt=B.fmt, dtypes=B.dtypes(), tensors=len(B.t), size=B.size, etag=B.etag,
                         sha=B.info.get('sha'), tags=[t for t in B.info.get('tags', []) if t.startswith('base_model')],
                         notes=B.notes[:5]),
               ref=dict(label=A.label, fmt=A.fmt, dtypes=A.dtypes(), tensors=len(A.t), sha=A.info.get('sha')),
               shared=len(pairs), only_ref=[k for k in A.t if k not in B.t][:6], only_cand=[k for k in B.t if k not in A.t][:6],
               n_only_ref=sum(k not in B.t for k in A.t), n_only_cand=sum(k not in A.t for k in B.t),
               turned=bool(flipped))
    mats = [k for k, (a, b, n) in pairs.items() if a.ndim >= 2]
    if not mats:
        rec.update(comparable=False, why='no weight matrix has the same name and a matching shape',
                   shapes=dict(ref={k: list(A.t[k].shape) for k in list(A.t)[:3]}, cand={k: list(B.t[k].shape) for k in list(B.t)[:3]}))
        return _r(rec)
    rec['comparable'] = True
    # layer map first: a distilled or re-stacked model keeps its layers under other numbers
    lm = layer_map(A, B, pairs)
    lmap, remap = None, False
    if lm:
        rows = [r_ for r_ in lm['rows'] if r_]
        lmap = {r_['layer']: r_['layer'] for r_ in rows}
        for r_ in rows:
            if r_['best'] != r_['layer'] and r_['best_deg'] < 60 and (r_['here_deg'] is None or r_['here_deg'] - r_['best_deg'] > 10):
                lmap[r_['layer']] = r_['best']
                remap = True
        rec['layer_map'] = dict(role=lm['role'], best=[r_['best'] for r_ in rows], best_deg=[r_['best_deg'] for r_ in rows],
                                here_deg=[r_['here_deg'] for r_ in rows], used=[lmap[r_['layer']] for r_ in rows], remapped=remap)
    # per tensor
    roles = collections.OrderedDict()
    tens = {}
    tot = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    bits_all, chg_all, sv_all, same_n, all_n = [], [], [], 0, 0
    notes = collections.Counter()
    for k in B.t:
        role, li = split_role(k)
        ka = k
        if remap and li is not None and lmap.get(li, li) != li:
            ka = role.replace('*', str(lmap[li]), 1)
        if ka not in A.t:
            continue
        f = (pairs[k] if ka == k and k in pairs else _fit(A.t[ka], B.t[k], flipped))
        if f is None:
            continue
        a, b, note = f
        if note == 't?':
            b, note = B.t[k], ''
        if note:
            notes[note.split(' ')[0]] += 1
        a = np.ascontiguousarray(a)
        b = np.ascontiguousarray(b)
        sa, sb, sd = _sums(a, b)
        th = angle_from_sums(sa, sb, sd)
        same = int(np.count_nonzero(a.view(np.uint32) == b.view(np.uint32)))
        same_n += same
        all_n += a.size
        e = dict(deg=th, moved=math.sqrt(sd / sa) if sa > 0 else None, stretch=math.log(sb / sa) / 2 if sa > 0 and sb > 0 else None,
                 same=same / a.size, n=a.size, note=note)
        is_block = li is not None and a.ndim >= 2
        kind = 'blocks' if is_block else ('tables' if a.ndim >= 2 else 'vectors')
        for g in (role, kind, 'all'):
            for q, v in enumerate((sa, sb, sd)):
                tot[g][q] += v
        if a.ndim >= 2 and a.size >= 4096 and (deep_names is None or k in deep_names):
            br = bit_readings(a, b)
            e.update(br)
            if is_block:
                bits_all.append(br)
            if deep and a.ndim == 2 and min(a.shape) >= 8:
                if sd > 0:
                    cr = change_readings(a, b)
                    e.update(cr)
                    if is_block:
                        chg_all.append(cr)
                key = ('sv', ka, a.shape)
                if key not in A.cache:
                    A.cache[key] = np.sqrt(_gram_eigs(a))
                s1, s2 = A.cache[key], np.sqrt(_gram_eigs(b))
                e['sv_rel'] = float(np.linalg.norm(s2 - s1) / np.linalg.norm(s1))
                if is_block:
                    sv_all.append(e['sv_rel'])
        r_ = roles.setdefault(role, dict(layers=[], deg=[], ndim=a.ndim))
        r_['layers'].append(li)
        r_['deg'].append(th)
        if li is None:
            tens[k] = e
    for role, r_ in roles.items():
        r_['pooled_deg'] = angle_from_sums(*tot[role])
        sa, sb, sd = tot[role]
        r_['moved'] = math.sqrt(sd / sa) if sa > 0 else None
        r_['stretch'] = math.log(sb / sa) / 2 if sa > 0 and sb > 0 else None
    blk = [d_ for role, r_ in roles.items() if r_['ndim'] >= 2 and r_['layers'][0] is not None for d_ in r_['deg']]
    med = lambda v: float(np.median(v)) if len(v) else None
    rec['roles'] = roles
    rec['tensors'] = tens
    rec['angle'] = dict(blocks=angle_from_sums(*tot['blocks']) if 'blocks' in tot else None,
                        blocks_med=med(blk), blocks_min=float(np.min(blk)) if blk else None, blocks_max=float(np.max(blk)) if blk else None,
                        tables=angle_from_sums(*tot['tables']) if 'tables' in tot else None,
                        all=angle_from_sums(*tot['all']), n_blocks=len(blk))
    for g in ('blocks', 'all'):
        if g in tot:
            sa, sb, sd = tot[g]
            rec['angle'][g + '_moved'] = math.sqrt(sd / sa) if sa > 0 else None
            rec['angle'][g + '_stretch'] = math.log(sb / sa) / 2 if sa > 0 and sb > 0 else None
    rec['same'] = same_n / max(1, all_n)
    rec['notes'] = dict(notes)
    if bits_all:
        rec['kind'] = {k: med([b_[k] for b_ in bits_all]) for k in ('bits_p5', 'bits_med', 'bits_p95', 'tz13', 'tz16', 'tz13_ref', 'f16_exact', 'bf16_exact')}
        rec['kind']['distinct_min'] = int(min(b_['distinct'] for b_ in bits_all))
        rec['kind']['distinct_med'] = med([b_['distinct'] / b_['n_sample'] for b_ in bits_all])
    if chg_all:
        rec.setdefault('kind', {}).update(rank_med=med([c_['rank'] for c_ in chg_all]), noise_rank_med=med([c_['noise_rank'] for c_ in chg_all]),
                                          kurt_med=med([c_['kurt'] for c_ in chg_all if c_['kurt'] == c_['kurt']]),
                                          rows_moved_med=med([c_['rows_moved'] for c_ in chg_all]))
    if sv_all:
        rec['sv_rel_med'] = med(sv_all)
        rec['sv_rel_max'] = float(np.max(sv_all))
    lay = gpt2_layout(B.t, B.config)
    laya = gpt2_layout(A.t, A.config)
    if lay and laya and lay[1:] == laya[1:] and not flipped:
        lm_ = lmap if lmap else None
        try:
            if do_invariants:
                rec['invariants'] = invariants(A, B, lay, lm_)
            if do_restore is True or (do_restore == 'auto' and rec['angle']['blocks_med'] is not None and rec['angle']['blocks_med'] > 30):
                rec['restore'] = restore(A, B, lay, lm_)
        except Exception as ex:                                  # never lose the plain readings
            rec['layout_error'] = '%s: %s' % (type(ex).__name__, ex)
    rec['seconds'] = time.time() - t0
    return _r(rec)


def two_rulers(A, B):
    """Both weight angles of B against A, in degrees, on the definitions pair_readings uses (without its layer map):
      deg_all         the angle of the whole model: every shared tensor pooled into one vector;
      deg_blocks_med  the median over block matrices (tensors with a layer number and two or more axes) of each one's angle.
    Use only matching measures on any axis that mixes models."""
    pairs, flipped = reconcile(A, B)
    tot, blk = [0.0, 0.0, 0.0], []
    for k, (a, b, note) in pairs.items():
        if note == 't?':
            b = B.t[k]
        sa, sb, sd = _sums(np.ascontiguousarray(a), np.ascontiguousarray(b))
        tot = [tot[0] + sa, tot[1] + sb, tot[2] + sd]
        if split_role(k)[1] is not None and a.ndim >= 2:
            blk.append(angle_from_sums(sa, sb, sd))
    is_blk = lambda T: sum(1 for k, a in T.items() if split_role(k)[1] is not None and a.ndim >= 2)
    ok = bool(blk) and len(blk) == is_blk(A.t) == is_blk(B.t)        # every block matrix of both models was matched
    return dict(comparable=ok, deg_all=angle_from_sums(*tot) if ok else None, deg_blocks_med=float(np.median(blk)) if ok else None,
                n_blocks=len(blk), shared=len(pairs), turned=bool(flipped), moved_all=math.sqrt(tot[2] / tot[0]) if ok and tot[0] > 0 else None)


# ---------------------------------------------------------------- copies with a known history

def make_control(A, kind, seed=7):
    """A copy of A changed in a known way: 'noise' (0.1% of each tensor's rms), 'f16', 'levels' (256 values),
    'laundered' (MLP neurons renumbered, head channels rotated; outputs unchanged)."""
    rng = np.random.default_rng(seed)
    out = collections.OrderedDict()
    if kind in ('noise', 'f16', 'levels'):
        for k, a in A.t.items():
            if kind == 'noise':
                rms = math.sqrt(float(np.mean(a.astype(np.float64) ** 2)))
                out[k] = (a + rng.standard_normal(a.shape, dtype=np.float32) * np.float32(1e-3 * rms)).astype(np.float32)
            elif kind == 'f16':
                out[k] = a.astype(np.float16).astype(np.float32)
            else:
                lo, hi = float(a.min()), float(a.max())
                q = np.round((a - lo) / max(1e-30, hi - lo) * 255)
                out[k] = (q * np.float32((hi - lo) / 255) + np.float32(lo)).astype(np.float32)
        return Loaded.from_arrays(out, '%s [%s]' % (A.label, kind), A.config)
    if kind != 'laundered':
        raise ValueError(kind)
    lay = gpt2_layout(A.t, A.config)
    L, d, H = lay
    r = d // H
    out.update((k, a) for k, a in A.t.items())
    for i in range(L):
        p = rng.permutation(A.t['h.%d.mlp.c_fc.weight' % i].shape[1])
        out['h.%d.mlp.c_fc.weight' % i] = np.ascontiguousarray(A.t['h.%d.mlp.c_fc.weight' % i][:, p])
        out['h.%d.mlp.c_fc.bias' % i] = np.ascontiguousarray(A.t['h.%d.mlp.c_fc.bias' % i][p])
        out['h.%d.mlp.c_proj.weight' % i] = np.ascontiguousarray(A.t['h.%d.mlp.c_proj.weight' % i][p])
        w = A.t['h.%d.attn.c_attn.weight' % i].astype(np.float64).copy()
        b = A.t['h.%d.attn.c_attn.bias' % i].astype(np.float64).copy()
        o = A.t['h.%d.attn.c_proj.weight' % i].astype(np.float64).copy()
        for h in range(H):
            R = np.linalg.qr(rng.standard_normal((r, r)))[0]
            R2 = np.linalg.qr(rng.standard_normal((r, r)))[0]
            for off, rot in ((0, R), (d, R), (2 * d, R2)):
                sl = slice(off + h * r, off + (h + 1) * r)
                w[:, sl] = w[:, sl] @ rot
                b[sl] = b[sl] @ rot
            o[h * r:(h + 1) * r] = R2.T @ o[h * r:(h + 1) * r]
        out['h.%d.attn.c_attn.weight' % i] = w.astype(np.float32)
        out['h.%d.attn.c_attn.bias' % i] = b.astype(np.float32)
        out['h.%d.attn.c_proj.weight' % i] = o.astype(np.float32)
    return Loaded.from_arrays(out, '%s [laundered]' % A.label, A.config)


# ---------------------------------------------------------------- batch runner

def _pick_file(info):
    files = [s.get('rfilename') for s in info.get('siblings', [])]
    for f in ('model.safetensors', 'pytorch_model.bin'):
        if f in files:
            return f
    st = [f for f in files if f and f.endswith('.safetensors')]
    return st[0] if st else None


def open_model(m, endpoint=None, token=None, mode='file', cache='wp_cache', threads=4, log=None):
    """m: {'path': ...} or {'repo': ..., 'file': ..., 'revision': ...}. Returns (Model, info, config)."""
    if 'path' in m:
        return Model(FileSource(m['path']), m.get('label', m['path'])), {}, m.get('config') or {}
    ep = endpoint or ENDPOINT
    info, config = {}, {}
    try:
        info = hub_info(m['repo'], ep, token)
    except Exception as ex:
        info = {'error': str(ex)}
    rev = m.get('revision') or 'main'
    fn = m.get('file') or _pick_file(info) or 'model.safetensors'
    try:
        config = json.loads(http_get(hub_url(m['repo'], 'config.json', rev, ep), token).decode('utf-8'))
    except Exception:
        config = {}
    src = HttpSource(hub_url(m['repo'], fn, rev, ep), token)
    if mode == 'file':
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, re.sub(r'[^A-Za-z0-9._-]+', '_', '%s_%s_%s' % (m['repo'], rev, fn)))
        if not (os.path.exists(path) and os.path.getsize(path) == src.size):
            t0 = time.time()
            fetch_to_file(src, path, threads=threads)
            if log:
                log('  fetched %s (%.0f MB in %.0f s)' % (m['repo'], src.size / 1e6, time.time() - t0))
        fs = FileSource(path)
        fs.etag = src.etag
        src = fs
    info = dict(info, file=fn, revision=rev)
    return Model(src, m.get('label', m['repo'])), info, config


def run_batch(man, out_path, mode='file', cache='wp_cache', deep=True, token=None, keep=False, log=print, threads=4,
              max_seconds=None):
    """Run every pair of a manifest and append one JSON line per pair to out_path. Returns the number left
    when max_seconds ran out."""
    t_start = time.time()
    left = 0
    ep = man.get('endpoint') or ENDPOINT
    models, pairs = man['models'], [tuple(p) for p in man['pairs']]
    refs = set(r for _, r in pairs)
    last = {}
    for n, (c, r) in enumerate(pairs):
        last[c] = n
        last[r] = n
    for ctl in man.get('controls', []):
        last[ctl['of']] = len(pairs) + 1
    held = {}
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(json.loads(line)['pair'])
            except Exception:
                pass

    def get(mid):
        if mid not in held:
            mdl, info, cfg = open_model(models[mid], ep, token, mode, cache, threads, log)
            held[mid] = Loaded(mdl, models[mid].get('label', mid), cfg, info)
            mdl.src.close()
            if mode == 'file' and not keep and 'path' not in models[mid] and getattr(mdl.src, 'path', None):
                try:
                    os.remove(mdl.src.path)
                except OSError:
                    pass
        return held[mid]

    def emit(rec):
        with open(out_path, 'a') as f:
            rec.setdefault('code', CODE)
            f.write(json.dumps(rec, separators=(',', ':')) + '\n')

    for n, (c, r) in enumerate(pairs):
        pid = '%s|%s' % (c, r)
        if pid in done:
            continue
        if max_seconds and time.time() - t_start > max_seconds:
            left += 1
            continue
        t0 = time.time()
        try:
            A, B = get(r), get(c)
            rec = pair_readings(A, B, deep=deep)
        except Exception as ex:
            rec = dict(src='internal', error='%s: %s' % (type(ex).__name__, ex))
        rec.update(pair=pid, cand_id=c, ref_id=r, declared=models[c].get('declared'), repo=models[c].get('repo'),
                   ref_repo=models[r].get('repo'), when=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        emit(rec)
        a = (rec.get('angle') or {})
        log('%2d/%d %-34s vs %-10s blocks %s deg  all %s deg  %.0f s%s' % (
            n + 1, len(pairs), c, r, a.get('blocks_med'), a.get('all'), time.time() - t0,
            '  ERROR ' + rec['error'] if 'error' in rec else ('' if rec.get('comparable', True) else '  not comparable')))
        for mid in list(held):
            if last.get(mid, -1) <= n and not (mid in refs and last.get(mid, -1) > n):
                del held[mid]
    for ctl in man.get('controls', []):
        if max_seconds and time.time() - t_start > max_seconds:
            left += len(ctl.get('kinds', []))
            continue
        A = get(ctl['of'])
        for kind in ctl.get('kinds', ['noise', 'f16', 'levels', 'laundered']):
            pid = '%s[%s]|%s' % (ctl['of'], kind, ctl['of'])
            if pid in done:
                continue
            if max_seconds and time.time() - t_start > max_seconds:
                left += 1
                continue
            t0 = time.time()
            try:
                B = make_control(A, kind, ctl.get('seed', 7))
                rec = pair_readings(A, B, deep=deep, do_restore=(kind == 'laundered') or 'auto')
                del B
            except Exception as ex:
                rec = dict(src='internal', error='%s: %s' % (type(ex).__name__, ex))
            rec.update(pair=pid, cand_id='%s[%s]' % (ctl['of'], kind), ref_id=ctl['of'], declared='control:' + kind,
                       repo=models[ctl['of']].get('repo'), ref_repo=models[ctl['of']].get('repo'),
                       when=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            emit(rec)
            log('ctl %-12s blocks %s deg  %.0f s' % (kind, (rec.get('angle') or {}).get('blocks_med'), time.time() - t0))
    log('done' if not left else '%d left' % left)
    return left


# ---------------------------------------------------------------- quick probe and large sweeps

def stored_turned(shapes):
    """True when a file stores its matrices the other way round from GPT-2's own files (out x in instead of in x out).
    Read from the shapes alone: the first MLP matrix is (width, hidden) in GPT-2's layout and (hidden, width) when turned.
    A pruned model, whose hidden side is shorter than its width, is not mistaken for a turned one."""
    sq, fc = shapes.get('h.0.attn.c_proj.weight'), shapes.get('h.0.mlp.c_fc.weight')
    if not sq or not fc or len(fc[1]) != 2 or len(sq[1]) != 2:
        return False
    d = sq[1][0]
    return bool(fc[1][1] == d and fc[1][0] != d)


def probe_plan(shapes, wte_rows=4096, max_bytes=320 << 20):
    """Tensors to read for a quick lineage reading of a GPT-2-layout file: the attention output matrix
    of up to twelve layers, three layers of the other matrices, the position table and the first rows
    of the token table. shapes: canonical name -> (dtype, shape). Returns (names, rows, deep) or None."""
    L = 0
    while 'h.%d.attn.c_proj.weight' % L in shapes:
        L += 1
    if L == 0:
        return None
    every = list(range(L)) if L <= 12 else sorted(set(int(round(i * (L - 1) / 11.0)) for i in range(12)))
    pick = sorted(set([0, L // 2, L - 1]))
    names = ['h.%d.attn.c_proj.weight' % i for i in sorted(set(every + pick))]
    big = []
    for i in pick:
        big += ['h.%d.%s' % (i, r) for r in ('attn.c_attn.weight', 'attn.c_attn.bias', 'mlp.c_fc.weight',
                                               'mlp.c_fc.bias', 'mlp.c_proj.weight')]
    tail = ['wpe.weight', 'ln_f.weight', 'ln_f.bias', 'wte.weight' if 'wte.weight' in shapes else 'lm_head.weight']
    size = lambda n: (1 if n not in shapes else int(np.prod(shapes[n][1], dtype=np.int64)) * _ITEM[shapes[n][0]])
    if sum(size(n) for n in names + big) > max_bytes:
        big = []
    names = [n for n in names + big + tail if n in shapes]
    deep = set(n for n in names if split_role(n)[1] == pick[len(pick) // 2] and n.endswith('.weight'))
    return names, {'wte.weight': wte_rows, 'lm_head.weight': wte_rows}, deep


_SK = {}


def sketch(L_, k=256, seed=20261207):
    """A short fingerprint: a count-sketch of each layer's attention output matrix, scaled to unit
    length. The dot product of two models' rows estimates the cosine between the two matrices, to
    about 1/sqrt(k). Returns layers x k, float32."""
    out = []
    turned = bool(getattr(L_, 'turned', False))
    for i in sorted(int(k.split('.')[1]) for k in L_.t if re.match(r'h\.\d+\.attn\.c_proj\.weight$', k)):
        m = L_.t['h.%d.attn.c_proj.weight' % i]
        v = (m.T if turned else m).reshape(-1).astype(np.float64)
        n = v.size
        if n not in _SK:
            rng = np.random.default_rng(seed + n)
            _SK[n] = (rng.integers(0, k, n), rng.integers(0, 2, n) * 2.0 - 1.0)
        h, sg = _SK[n]
        out.append(np.bincount(h, weights=v * sg, minlength=k) / max(math.sqrt(float(v @ v)), 1e-300))
    return np.array(out, dtype=np.float32) if out else None


def list_models(filt, limit=1000, endpoint=None, token=None, sort='downloads'):
    """Models carrying a hub tag, most downloaded first, with their file lists and tags."""
    ep = (endpoint or ENDPOINT).rstrip('/')
    url = '%s/api/models?filter=%s&sort=%s&direction=-1&limit=%d&full=true' % (
        ep, urllib.parse.quote(filt, safe=':'), sort, min(1000, limit))
    out = []
    while url and len(out) < limit:
        body, headers = http_get(url, token, limit=256 << 20, want_headers=True)
        page = json.loads(body.decode('utf-8'))
        out += page
        m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get('Link') or '')
        url = m.group(1) if (m and page) else None
    return out[:limit]


def declared(tags):
    """[(relation, parent)] from a model's base_model tags; relation is finetune, adapter, merge, quantized or ''."""
    out, seen = [], set()
    for t in tags or []:
        if not t.startswith('base_model:'):
            continue
        rest = t[len('base_model:'):]
        rel = ''
        for r in ('finetune', 'adapter', 'merge', 'quantized'):
            if rest.startswith(r + ':'):
                rel, rest = r, rest[len(r) + 1:]
        if rel or rest not in seen:
            out.append((rel, rest))
        seen.add(rest)
    with_rel = set(p for r, p in out if r)
    return [(r, p) for r, p in out if r or p not in with_rel]


COLS = ['repo', 'sha', 'file', 'fmt', 'dtype', 'size_mb', 'downloads', 'likes', 'created', 'modified',
        'declared_rel', 'declared_parent', 'n_layer', 'width', 'vocab_rows', 'ctx_rows', 'status',
        'ref', 'ref_is', 'deg_blocks_med', 'deg_blocks_min', 'deg_blocks_max', 'deg_attn_out', 'deg_attn_qkv',
        'deg_mlp_in', 'deg_mlp_out', 'deg_positions', 'deg_tokens', 'deg_final_norm', 'same', 'stretch_blocks',
        'bits_med', 'tz13', 'tz16', 'f16_exact', 'bf16_exact', 'distinct_med', 'rank_med', 'noise_rank_med',
        'kurt_med', 'rows_moved_med', 'sv_rel_med', 'qk_cos', 'ov_cos', 'mlp_cos', 'restored_deg', 'layer_used',
        'best_root', 'best_root_deg', 'next_root_deg', 'bytes_mb', 'requests', 'seconds', 'when', 'note', 'src', 'code']


def _row_from(rec, base):
    a = rec.get('angle') or {}
    ro = rec.get('roles') or {}
    kd = rec.get('kind') or {}
    iv = rec.get('invariants') or {}
    pd = lambda r: (ro.get(r) or {}).get('pooled_deg')
    te = rec.get('tensors') or {}
    lm = rec.get('layer_map') or {}
    row = dict(base)
    row.update(deg_blocks_med=a.get('blocks_med'), deg_blocks_min=a.get('blocks_min'), deg_blocks_max=a.get('blocks_max'),
               deg_attn_out=pd('h.*.attn.c_proj.weight'), deg_attn_qkv=pd('h.*.attn.c_attn.weight'),
               deg_mlp_in=pd('h.*.mlp.c_fc.weight'), deg_mlp_out=pd('h.*.mlp.c_proj.weight'),
               deg_positions=(te.get('wpe.weight') or {}).get('deg'), deg_tokens=(te.get('wte.weight') or {}).get('deg'),
               deg_final_norm=(te.get('ln_f.weight') or {}).get('deg'), same=rec.get('same'), stretch_blocks=a.get('blocks_stretch'),
               bits_med=kd.get('bits_med'), tz13=kd.get('tz13'), tz16=kd.get('tz16'), f16_exact=kd.get('f16_exact'),
               bf16_exact=kd.get('bf16_exact'), distinct_med=kd.get('distinct_med'), rank_med=kd.get('rank_med'),
               noise_rank_med=kd.get('noise_rank_med'), kurt_med=kd.get('kurt_med'), rows_moved_med=kd.get('rows_moved_med'),
               sv_rel_med=rec.get('sv_rel_med'), qk_cos=iv.get('qk_cos_med'), ov_cos=iv.get('ov_cos_med'), mlp_cos=iv.get('mlp_cos_med'),
               restored_deg=((rec.get('restore') or {}).get('blocks') or {}).get('restored_deg'),
               layer_used=' '.join(str(x) for x in lm.get('used', [])) if lm.get('remapped') else '')
    return row


class Sweep:
    """Quick readings for many hub models: each against its declared parent, and against a set of roots."""

    def __init__(self, out_dir, roots, endpoint=None, token=None, workers=6, log=print, parent_cache=24, name='records'):
        self.out, self.ep, self.token, self.workers, self.log = out_dir, endpoint or ENDPOINT, token, workers, log
        self.name = name
        os.makedirs(os.path.join(out_dir, 'sketches'), exist_ok=True)
        os.makedirs(os.path.join(out_dir, 'parts'), exist_ok=True)
        self.csv = os.path.join(out_dir, 'parts', name + '.csv')
        self.lock = threading.Lock()
        self.plock = collections.defaultdict(threading.Lock)
        self.parents = collections.OrderedDict()
        self.ncache = parent_cache
        self.roots = collections.OrderedDict()
        self.done = set()
        self.sk, self.sk_ids = [], []
        import csv, glob
        for path in glob.glob(os.path.join(out_dir, 'parts', '*.csv')) + glob.glob(os.path.join(out_dir, 'records.csv')):
            try:
                for r in csv.DictReader(open(path, newline='')):
                    if 'sha' in r and 'impact' not in r:
                        self.done.add((r['repo'], r['sha']))
            except Exception:
                pass
        for rid, repo in roots:
            try:
                p = self._probe(repo, None, 'main')
                if p[0] is not None:
                    self.roots[rid] = p[0]
                    self.parents[repo] = p
                    log('root %-12s %s  %d layers' % (rid, repo, p[1].get('n_layer') or 0))
                else:
                    log('root %s unreadable: %s' % (repo, p[1].get('note')))
            except Exception as ex:
                log('root %s failed: %s: %s' % (repo, type(ex).__name__, ex))

    def _file(self, repo, siblings):
        files = [x.get('rfilename') for x in siblings or []]
        if not files:
            try:
                files = [x.get('rfilename') for x in hub_info(repo, self.ep, self.token).get('siblings', [])]
            except Exception:
                files = ['model.safetensors']
        for f in ('model.safetensors', 'pytorch_model.bin'):
            if f in files:
                return f
        return None

    def _probe(self, repo, siblings, rev):
        """(Loaded or None, facts) for one repository, reading only the probe tensors."""
        facts = dict(file='', fmt='', dtype='', size_mb=None, n_layer=None, width=None, vocab_rows=None, ctx_rows=None,
                     note='', bytes_mb=0.0, requests=0)
        fn = self._file(repo, siblings)
        if fn is None:
            kinds = sorted(set(os.path.splitext(x.get('rfilename', ''))[1] for x in siblings or []) & {'.gguf', '.onnx', '.bin', '.safetensors', '.h5', '.msgpack', '.mlmodel', '.tflite'})
            facts['note'] = 'no model.safetensors or pytorch_model.bin (%s)' % ' '.join(kinds)
            return None, facts
        facts['file'] = fn
        src = HttpSource(hub_url(repo, fn, rev, self.ep), self.token)
        try:
            mdl = Model(src, repo)
        except Exception as ex:
            facts.update(note='%s' % ex, size_mb=round(src.size / 1e6, 1), bytes_mb=src.nbytes / 1e6, requests=src.nreq)
            return None, facts
        sh = mdl.shapes()
        facts.update(fmt=mdl.fmt, size_mb=round(src.size / 1e6, 1),
                     dtype='+'.join(sorted(set(d for d, _ in sh.values() if d in _FLOAT))))
        if 'wte.weight' in sh:
            facts['vocab_rows'] = sh['wte.weight'][1][0]
        if 'wpe.weight' in sh:
            facts['ctx_rows'] = sh['wpe.weight'][1][0]
        plan = probe_plan(sh)
        if plan is None:
            facts.update(note='not a GPT-2 layout (%d tensors)' % len(sh), bytes_mb=src.nbytes / 1e6, requests=src.nreq)
            return None, facts
        names, rows, deep = plan
        L = Loaded(mdl, repo, {}, {}, names=names, rows=rows)
        L.deep = deep
        L.etag = src.etag
        L.turned = stored_turned(sh)
        if L.turned:
            facts['note'] = 'matrices stored turned'
        n = 0
        while 'h.%d.attn.c_proj.weight' % n in sh:
            n += 1
        facts.update(n_layer=n, width=sh['h.0.attn.c_proj.weight'][1][0], bytes_mb=src.nbytes / 1e6, requests=src.nreq)
        return L, facts

    def _parent(self, repo):
        with self.plock[repo]:
            if repo not in self.parents:
                try:
                    self.parents[repo] = self._probe(repo, None, 'main')
                except Exception as ex:
                    self.parents[repo] = (None, dict(note='%s: %s' % (type(ex).__name__, ex)))
                with self.lock:
                    keep = set(id(v) for v in self.roots.values())
                    while len(self.parents) > self.ncache + len(self.roots):
                        for k in list(self.parents):
                            if self.parents[k][0] is None or id(self.parents[k][0]) not in keep:
                                del self.parents[k]
                                break
                        else:
                            break
            return self.parents.get(repo, (None, {}))[0]

    def _roots(self, B):
        """Median angle between B's attention output matrices and each root's, layer by layer."""
        out = {}
        turned = bool(getattr(B, 'turned', False))
        for rid, A in self.roots.items():
            degs = []
            for k, b in B.t.items():
                if not re.match(r'h\.\d+\.attn\.c_proj\.weight$', k) or k not in A.t:
                    continue
                a = A.t[k]
                if turned:
                    b = np.ascontiguousarray(b.T)
                if a.shape != b.shape:
                    degs = []
                    break
                degs.append(angle_from_sums(*_sums(a, b)))
            if degs:
                out[rid] = float(np.median(degs))
        return out

    def one(self, m):
        t0 = time.time()
        repo = m.get('id') or m.get('modelId')
        dec = declared(m.get('tags'))
        base = dict(repo=repo, sha=m.get('sha') or '', downloads=m.get('downloads'), likes=m.get('likes'),
                    created=(m.get('createdAt') or '')[:10], modified=(m.get('lastModified') or '')[:10],
                    declared_rel='|'.join(r for r, _ in dec), declared_parent='|'.join(p for _, p in dec), src='internal')
        sk = None
        try:
            B, facts = self._probe(repo, m.get('siblings'), m.get('sha') or 'main')
            base.update(facts)
            if B is None:
                base['status'] = 'unread'
            else:
                B.info = dict(sha=m.get('sha'), tags=m.get('tags') or [])
                sk = sketch(B)
                rd = self._roots(B)
                if rd:
                    order = sorted(rd, key=rd.get)
                    base.update(best_root=order[0], best_root_deg=rd[order[0]], next_root_deg=rd[order[1]] if len(order) > 1 else None)
                ref, ref_is = None, ''
                for rel, par in dec:
                    if par == repo:
                        continue
                    A = self._parent(par)
                    if A is not None and A.t.get('h.0.attn.c_proj.weight') is not None \
                            and A.t['h.0.attn.c_proj.weight'].shape == B.t['h.0.attn.c_proj.weight'].shape:
                        ref, ref_is, base['ref'] = A, 'declared', par
                        break
                if ref is None and rd:
                    rid = sorted(rd, key=rd.get)[0]
                    ref, ref_is, base['ref'] = self.roots[rid], 'nearest root', rid
                base['ref_is'] = ref_is
                if ref is None:
                    base['status'] = 'no reference of this shape'
                else:
                    rec = pair_readings(ref, B, deep=True, deep_names=getattr(B, 'deep', None))
                    if rec.get('comparable'):
                        base = _row_from(rec, base)
                        base['status'] = 'read'
                    else:
                        base['status'] = 'not comparable'
        except Exception as ex:
            base['status'] = 'error'
            base['note'] = ('%s: %s' % (type(ex).__name__, ex))[:200]
        base['seconds'] = round(time.time() - t0, 2)
        base['when'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        for k in ('bytes_mb',):
            if isinstance(base.get(k), float):
                base[k] = round(base[k], 1)
        self._write(base, sk)
        return base

    def _write(self, row, sk):
        import csv
        with self.lock:
            row.setdefault('code', CODE)
            append_rows(self.csv, COLS, [row])
            self.done.add((row['repo'], row['sha']))
            if sk is not None:
                self.sk.append(sk.astype(np.float16))
                self.sk_ids.append('%s@%s' % (row['repo'], row['sha']))

    def flush_sketches(self, tag=None):
        with self.lock:
            if not self.sk:
                return
            L = max(x.shape[0] for x in self.sk)
            k = self.sk[0].shape[1]
            arr = np.full((len(self.sk), L, k), np.nan, np.float16)
            for i, x in enumerate(self.sk):
                arr[i, :x.shape[0]] = x
            path = os.path.join(self.out, 'sketches', '%s-%s.npz' % (self.name, tag or time.strftime('%Y%m%dT%H%M%S', time.gmtime())))
            np.savez_compressed(path, ids=np.array(self.sk_ids), sk=arr)
            self.sk, self.sk_ids = [], []

    def root_table(self):
        """Median angle between every pair of roots (attention output matrices), written beside the records."""
        import csv
        ids = list(self.roots)
        path = os.path.join(self.out, 'roots_matrix.csv')
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['root'] + ids)
            for a in ids:
                row = [a]
                for b in ids:
                    B = self.roots[b]
                    save, self.roots = self.roots, {a: self.roots[a]}
                    try:
                        d = self._roots(B).get(a)
                    finally:
                        self.roots = save
                    row.append('' if d is None else '%.4g' % d)
                w.writerow(row)
        return path

    def run(self, models, max_seconds=None, redo=False):
        t0 = time.time()
        todo = [m for m in models if redo or ((m.get('id') or m.get('modelId')), m.get('sha') or '') not in self.done]
        self.log('%d models listed, %d to do' % (len(models), len(todo)))
        n = 0
        with ThreadPoolExecutor(self.workers) as ex:
            futs = []
            for m in todo:
                futs.append(ex.submit(self.one, m))
            for f in futs:
                try:
                    row = f.result()
                    n += 1
                    if n % 25 == 0 or n == len(todo):
                        self.log('%5d/%d  %.0f s  last %s %s %s' % (n, len(todo), time.time() - t0, row['repo'], row.get('status'), row.get('deg_blocks_med')))
                except Exception as exn:
                    self.log('worker failed: %s' % exn)
                if max_seconds and time.time() - t0 > max_seconds:
                    for g in futs:
                        g.cancel()
                    break
        self.flush_sketches()
        left = len(todo) - n
        self.log('wrote %d rows in %.0f s; %d left' % (n, time.time() - t0, left))
        return left



def save_safetensors(path, tensors, metadata=None):
    """Write float32 arrays to a safetensors file (name -> array)."""
    head, off = {}, 0
    for k, a in tensors.items():
        n = int(a.size) * 4
        head[k] = {'dtype': 'F32', 'shape': list(a.shape), 'data_offsets': [off, off + n]}
        off += n
    if metadata:
        head['__metadata__'] = {str(k): str(v) for k, v in metadata.items()}
    hb = json.dumps(head, separators=(',', ':')).encode('utf-8')
    hb += b' ' * ((8 - len(hb) % 8) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hb)))
        f.write(hb)
        for a in tensors.values():
            f.write(np.ascontiguousarray(a, dtype='<f4').tobytes())
    return path


def _spec(s):
    if os.path.exists(s):
        return {'path': s, 'label': os.path.basename(s)}
    repo, _, fn = s.partition(':')
    repo, _, rev = repo.partition('@')
    m = {'repo': repo}
    if fn:
        m['file'] = fn
    if rev:
        m['revision'] = rev
    return m


def main(argv):
    if len(argv) >= 3 and argv[0] == 'pair':
        tok = os.environ.get('HF_TOKEN')
        mode = 'range' if '--range' in argv else 'file'
        la = []
        for s in argv[1:3]:
            mdl, info, cfg = open_model(_spec(s), None, tok, mode, 'wp_cache', 4, print)
            la.append(Loaded(mdl, s, cfg, info))
        rec = pair_readings(la[0], la[1])
        a = rec.get('angle', {})
        print(json.dumps({k: rec.get(k) for k in ('comparable', 'angle', 'same', 'kind', 'sv_rel_med', 'invariants', 'restore', 'layer_map')}, indent=1))
        return 0
    if argv and argv[0] == 'sweep':
        opt = lambda k, d=None: (argv[argv.index(k) + 1] if k in argv else d)
        roots = json.load(open(opt('--roots')))
        sw = Sweep(opt('--out', 'records'), [(r['id'], r['repo']) for r in roots], token=os.environ.get('HF_TOKEN'),
                   workers=int(opt('--workers', '6')))
        models, seen = [], set()
        for filt in (opt('--filter', 'gpt2')).split(','):
            for m in list_models(filt, int(opt('--limit', '500')), token=os.environ.get('HF_TOKEN')):
                rid = m.get('id') or m.get('modelId')
                if rid not in seen:
                    seen.add(rid)
                    models.append(m)
        if '--ids' in argv:
            want = set(x.strip() for x in open(opt('--ids')) if x.strip())
            have = set(m.get('id') for m in models)
            models += [dict(id=x, sha='', tags=[]) for x in sorted(want - have)]
        left = sw.run(models, float(opt('--max-seconds', '0')) or None)
        return 3 if left else 0
    if len(argv) >= 3 and argv[0] == 'batch':
        man = json.load(open(argv[1]))
        mode = argv[argv.index('--mode') + 1] if '--mode' in argv else 'file'
        cache = argv[argv.index('--cache') + 1] if '--cache' in argv else 'wp_cache'
        run_batch(man, argv[2], mode=mode, cache=cache, token=os.environ.get('HF_TOKEN'), keep='--keep' in argv)
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
