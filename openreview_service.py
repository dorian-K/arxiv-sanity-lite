"""
The only process that holds the OpenReview login (user request: a breach of the web service must not
reach the admin's account). In docker it is its own container, arxiv_resanity_openreview (profile
"openreview"), the only one given OPENREVIEW_USERNAME/OPENREVIEW_PASSWORD (from openreview.env, never in
.env or the image). The web service and the updater ask it, over the project's docker network
(OPENREVIEW_PROXY), for what they used to fetch themselves, and get public data only:

    GET /paper?id=<forum id>   a paper, as sources.OpenReview.fetch makes it (404: none)
    GET /pdf?id=<forum id>     its PDF
    GET /health

It never hands out the password or its token, nor anything that isn't public (the admin's account may
read confidential submissions and reviews: sources.public), and every request to OpenReview goes through its slot
(one per sources.OpenReview.pause seconds), so whoever asks can't make it hammer OpenReview. With
OPENREVIEW_SYNC=1 it also runs openreview_sync.py's rounds (statuses and ratings for the cards).

    docker compose exec arxiv_resanity_openreview python openreview_sync.py --venue ICLR.cc/2026/Conference --dry-run
"""

import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from aslite import db, sources

PORT = int(os.environ.get('OPENREVIEW_SERVICE_PORT', '8100'))
MAX_PDF = 50 * 1024 * 1024
FORUM_ID = re.compile(r'[A-Za-z0-9_-]{5,24}')

o = sources.OPENREVIEW


def paper(fid):
    """(status, body) for /paper"""
    with o.slot():
        found = o.fetch(['openreview:' + fid])
    p = found.get('openreview:' + fid)
    return (200, {'paper': p}) if p else (404, {'error': 'not found'})


def pdf(fid):
    """(status, bytes or error dict, headers) for /pdf"""
    with o.slot():  # only a public paper's: the account may read confidential ones (sources.public)
        notes = o.api(o.API[0], '/notes', {'id': fid}).get('notes') or []
    if not notes or not sources.public(notes[0]):
        return 404, {'error': 'not found'}, {}
    url = f'{o.API[0]}/pdf?id={fid}'
    req = urllib.request.Request(url, headers={'User-Agent': sources.USER_AGENT, **o.headers(url)})
    with o.slot():
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read(MAX_PDF + 1)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = sources.retry_after(e.headers, 600, sources.MAX_WAIT)
                db.host_backoff(o.name, wait)
                return 429, {'error': 'OpenReview asked us to wait'}, {'Retry-After': str(int(wait))}
            return (404 if e.code in (403, 404, 410) else 502), {'error': f'OpenReview: {e.code}'}, {}
    if len(body) > MAX_PDF:
        return 413, {'error': 'too big'}, {}
    return 200, body, {'Content-Type': 'application/pdf'}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        fid = (urllib.parse.parse_qs(url.query).get('id') or [''])[0]
        headers = {}
        try:
            if url.path == '/health':
                status, body = 200, {'ok': True}
            elif url.path not in ('/paper', '/pdf') or not FORUM_ID.fullmatch(fid):
                status, body = 404, {'error': 'no such thing'}
            elif db.host_backoff_left(o.name):
                left = int(db.host_backoff_left(o.name)) + 1
                status, body, headers = 429, {'error': 'OpenReview asked us to wait'}, {'Retry-After': str(left)}
            elif url.path == '/paper':
                status, body = paper(fid)
            else:
                status, body, headers = pdf(fid)
        except Exception as e:  # OpenReview down: the caller says it couldn't be reached
            print(f"{url.path} {fid}: {e}", flush=True)
            status, body = 502, {'error': 'OpenReview could not be reached'}
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        headers.setdefault('Content-Type', 'application/json')
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # no ips or ids in the logs, only failures above
        pass


def main():
    if not o.has_login():
        raise SystemExit("openreview_service.py needs OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD (openreview.env)")
    if os.environ.get('OPENREVIEW_SYNC', '0') == '1':
        import openreview_sync

        threading.Thread(target=openreview_sync.loop, daemon=True).start()
    server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    print(
        f"openreview service on :{PORT}, sync {'on' if os.environ.get('OPENREVIEW_SYNC') == '1' else 'off'}", flush=True
    )
    server.serve_forever()


if __name__ == '__main__':
    main()
