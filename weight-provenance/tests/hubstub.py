# A local stand-in for the Hugging Face hub, for tests: resolve links that redirect to a
# second host with a signed-looking address, byte ranges, model info and a model listing.
# src: internal
import http.server, json, os, re, threading, urllib.parse

HITS = {'resolve': 0, 'cdn': 0, 'api': 0, 'slow': 0}
REPOS = {}          # repo -> (path, file name, tags)
STATE = {'cdn': None, 'throttle_first': 0}


class Hub(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _json(self, obj, extra=None):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def _info(self, r):
        return {'id': r, 'sha': 'sha-' + r.replace('/', '-'), 'tags': REPOS[r][2], 'downloads': 10, 'likes': 1,
                'createdAt': '2026-01-01T00:00:00.000Z', 'lastModified': '2026-02-01T00:00:00.000Z',
                'siblings': [{'rfilename': REPOS[r][1]}, {'rfilename': 'config.json'}]}

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(u.path)
        if path == '/api/models':
            HITS['api'] += 1
            return self._json([self._info(r) for r in REPOS if not r.startswith('openai-community/')])
        if path.startswith('/api/models/'):
            HITS['api'] += 1
            r = path[len('/api/models/'):]
            return self._json(self._info(r)) if r in REPOS else self.send_error(404)
        m = re.match(r'/(.+?/.+?)/resolve/([^/]+)/(.+)$', path)
        if m and m.group(1) in REPOS:
            HITS['resolve'] += 1
            if STATE['throttle_first'] > 0:               # ask the client to slow down, once in a while
                STATE['throttle_first'] -= 1
                HITS['slow'] += 1
                self.send_response(429)
                self.send_header('Retry-After', '1')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            if m.group(3) == 'config.json':
                return self._json({'n_head': 12, 'n_layer': 12})
            if m.group(3) != REPOS[m.group(1)][1]:
                return self.send_error(404)
            self.send_response(302)
            self.send_header('Location', STATE['cdn'] + '/cdn/' + m.group(1) + '?sig=abc')
            self.send_header('X-Linked-Etag', '"etag-%s"' % m.group(1))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        self.send_error(404)


class Cdn(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if not (path.startswith('/cdn/') and path[5:] in REPOS):
            return self.send_error(404)
        HITS['cdn'] += 1
        if self.headers.get('Authorization'):
            return self.send_error(400, 'token leaked to the file host')
        fp = REPOS[path[5:]][0]
        n = os.path.getsize(fp)
        rg = re.match(r'bytes=(\d+)-(\d+)', self.headers.get('Range') or '')
        if not rg:
            return self.send_error(400)
        a, b = int(rg.group(1)), min(n - 1, int(rg.group(2)))
        with open(fp, 'rb') as f:
            f.seek(a)
            data = f.read(b - a + 1)
        self.send_response(206)
        self.send_header('Content-Range', 'bytes %d-%d/%d' % (a, b, n))
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start(repos):
    REPOS.clear()
    REPOS.update(repos)
    hub = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Hub)
    cdn = http.server.ThreadingHTTPServer(('localhost', 0), Cdn)
    STATE['cdn'] = 'http://localhost:%d' % cdn.server_address[1]
    for s in (hub, cdn):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    return 'http://127.0.0.1:%d' % hub.server_address[1]
