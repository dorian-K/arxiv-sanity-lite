"""
The only process with the OpenReview login (the admin's own account: OpenReview allows one per person).
In docker it is a container of its own with nothing but Python's standard library and this file, and it
sees only data/openreview: a breach elsewhere can't reach the login (user request). It talks to the rest
through openreview.sqlite there and never parses papers; aslite/sources.py and openreview_ingest.py do.

- wanted: forum ids others asked for (a link added on the site, a PDF): fetched into notes and pdfs/
- with OPENREVIEW_SYNC=1, every venue's public submissions with their reviews, the bulk way OpenReview's
  docs ask for (pages, one request at a time): a venue under review daily, a decided one monthly, one
  whose submissions are hidden weekly, a past one (no longer active) yearly (ICML and NeurIPS make the reviews
  of accepted papers public some time after their decisions): the first round takes a day or more

Only what everyone may read is kept: the account can read confidential submissions and reviews (ones the
admin reviews, their own). Reviews are trimmed to their short fields (ratings, decision). One request per
PAUSE seconds; a 429 waits as long as its Retry-After says.

    python openreview_agent.py [--venue ICLR.cc/2026/Conference [--dry-run]]
"""

import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = ('https://api2.openreview.net', 'https://api.openreview.net')  # API 2 (2023 on), API 1 (older venues)
DIR = os.environ.get('OPENREVIEW_DIR', 'data/openreview')
PAUSE, PAGE, ROUND = 5, 1000, 3600
DUE = {'open': 86400, 'done': 30 * 86400, 'hidden': 7 * 86400, 'past': 365 * 86400}
SCHEMA = """
CREATE TABLE IF NOT EXISTS wanted (id TEXT PRIMARY KEY, pdf INTEGER NOT NULL, t REAL NOT NULL);
-- public notes as OpenReview gives them (reviews trimmed); json NULL: none, or not public
CREATE TABLE IF NOT EXISTS notes (id TEXT PRIMARY KEY, venue TEXT, t REAL NOT NULL, json TEXT);
CREATE INDEX IF NOT EXISTS notes_t ON notes(t);
CREATE TABLE IF NOT EXISTS venues (id TEXT PRIMARY KEY, t REAL NOT NULL, info TEXT, n INTEGER, open INTEGER);
"""
token, last = None, 0.0


def connect(d=DIR):
    os.makedirs(os.path.join(d, 'pdfs'), exist_ok=True)
    con = sqlite3.connect(os.path.join(d, 'openreview.sqlite'), timeout=60)
    con.execute('PRAGMA journal_mode = WAL')
    con.executescript(SCHEMA)
    return con


def get(url, params=None, raw=False, login=False):
    """one request, PAUSE after the last; logged in; a 429 waits as long as it says (3 times at most)"""
    global token, last
    for attempt in range(4):
        time.sleep(max(0.0, last + PAUSE - time.time()))
        last = time.time()
        if login or token is None:
            body = {'id': os.environ['OPENREVIEW_USERNAME'], 'password': os.environ['OPENREVIEW_PASSWORD']}
            req = urllib.request.Request(
                API[0] + '/login', json.dumps(body).encode(), {'Content-Type': 'application/json'}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                token, login = json.load(r)['token'], False
            continue
        full = url + ('?' + urllib.parse.urlencode(params) if params else '')
        req = urllib.request.Request(full, headers={'Authorization': 'Bearer ' + token, 'User-Agent': 'arxiv-resanity'})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read() if raw else json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 401:
                login = True
            elif e.code == 429 and attempt < 3:
                try:
                    time.sleep(min(3600, float(e.headers.get('Retry-After'))))
                except (TypeError, ValueError):
                    time.sleep(600)
            else:
                raise
    raise RuntimeError('OpenReview: no answer')


def public(note):
    return 'everyone' in (note.get('readers') or [])


def trim(note):
    """a public submission with its public replies, only their short fields (ratings, decision)"""
    replies = (note.pop('details', None) or {}).get('replies') or []
    short = lambda c: {k: v for k, v in (c or {}).items() if len(json.dumps(v)) < 200}  # noqa: E731
    note['replies'] = [
        {'invitations': r.get('invitations'), 'content': short(r.get('content'))} for r in replies if public(r)
    ]
    return note


def serve_wanted(con):
    """the papers and PDFs others asked for"""
    for fid, pdf in con.execute('SELECT id, pdf FROM wanted ORDER BY t').fetchall():
        try:
            row = con.execute('SELECT json FROM notes WHERE id = ?', (fid,)).fetchone()
            note = json.loads(row[0]) if row and row[0] else None
            if row is None:
                for base in API:
                    try:
                        notes = get(base + '/notes', {'id': fid}).get('notes') or []
                    except urllib.error.HTTPError as e:
                        if e.code not in (400, 403, 404):
                            raise
                        notes = []
                    note = next((n for n in notes if public(n)), None)
                    if note:
                        break
                with con:
                    con.execute(
                        'INSERT OR REPLACE INTO notes VALUES (?, NULL, ?, ?)',
                        (fid, time.time(), note and json.dumps(note)),
                    )
            if pdf and note:
                body = get(API[0] + '/pdf', {'id': fid}, raw=True)
                with open(os.path.join(DIR, 'pdfs', fid + '.pdf'), 'wb') as f:
                    f.write(body)
        except urllib.error.HTTPError as e:
            print(f'{fid}: {e}', flush=True)
        with con:
            con.execute('DELETE FROM wanted WHERE id = ?', (fid,))


def sync_venue(con, vid, dry_run=False):
    """one venue's public submissions, a page at a time (others' wishes in between): (submissions, under review)"""
    groups = get(API[0] + '/groups', {'id': vid}).get('groups') or []
    info = {
        k: v.get('value') if isinstance(v, dict) else v for k, v in ((groups or [{}])[0].get('content') or {}).items()
    }
    inv = info.get('submission_id') or f"{vid}/-/{info.get('submission_name') or 'Submission'}"
    n = still_open = 0
    for offset in range(0, 10**6, PAGE):
        page = get(API[0] + '/notes', {'invitation': inv, 'details': 'replies', 'offset': offset, 'limit': PAGE})
        got = page.get('notes') or []
        notes = [trim(x) for x in got if public(x)]
        n += len(notes)
        still_open += sum(
            ((x.get('content') or {}).get('venueid') or {}).get('value') == info['submission_venue_id']
            for x in notes
            if info.get('submission_venue_id')  # a venue that doesn't say: none counts as open
        )
        if dry_run:
            print(f'{vid}: page at {offset}, {len(notes)} public', flush=True)
        else:
            with con:
                con.executemany(
                    'INSERT OR REPLACE INTO notes VALUES (?, ?, ?, ?)',
                    [(x['id'], vid, time.time(), json.dumps(x)) for x in notes],
                )
            serve_wanted(con)
        if len(got) < PAGE:  # the page as given: one hidden note in it is no end (ICML 2026 stopped at 999)
            break
    if not dry_run:
        with con:
            con.execute(
                'INSERT OR REPLACE INTO venues VALUES (?, ?, ?, ?, ?)',
                (vid, time.time(), json.dumps(info), n, still_open),
            )
    return n, still_open


def due(con, vid, active):
    row = con.execute('SELECT t, n, open FROM venues WHERE id = ?', (vid,)).fetchone()
    if row is None:
        return True
    t, n, still_open = row
    # this or last year's venues count as running even off the active list: many show their papers and
    # reviews only after the decisions, when they have left it (ICML 2026, read hidden, waited a year)
    recent = max(re.findall(r'(?:19|20)\d\d', vid) or ['0']) >= str(time.gmtime().tm_year - 1)
    kind = 'past' if vid not in active and not recent else 'open' if still_open else 'done' if n else 'hidden'
    return time.time() - t >= DUE[kind]


def sync_round(con):
    """every venue that is due, the running ones first; one that fails waits its turn, the others go on"""
    try:
        active = get(API[0] + '/groups', {'id': 'active_venues'})['groups'][0]['members']
        past = get(API[0] + '/groups', {'id': 'venues'})['groups'][0]['members']
        past.sort(key=lambda v: max(re.findall(r'(?:19|20)\d\d', v) or ['0']), reverse=True)  # newest first
        for vid in dict.fromkeys(active + past):  # the running ones first
            if due(con, vid, set(active)):
                try:
                    print(vid, sync_venue(con, vid), flush=True)
                except urllib.error.HTTPError as e:  # this venue's trouble, not the others'
                    print(f'{vid}: {e}', flush=True)
                    if e.code in (403, 404):  # not readable: asked again when it is due, not every round
                        with con:
                            con.execute(
                                'INSERT INTO venues VALUES (?, ?, NULL, 0, 0) ON CONFLICT(id) DO UPDATE SET t = excluded.t',
                                (vid, time.time()),
                            )
    except Exception as e:  # OpenReview down: the next round
        print(f'sync: {e}', flush=True)


def main(args):
    con = connect()
    if '--venue' in args:
        vid = args[args.index('--venue') + 1]
        print(vid, sync_venue(con, vid, '--dry-run' in args))
        return
    sync, next_round = os.environ.get('OPENREVIEW_SYNC') == '1', 0.0
    while True:
        open(os.path.join(DIR, 'alive'), 'w').close()  # the others see it runs (sources.OpenReview.unavailable)
        try:
            serve_wanted(con)
        except Exception as e:  # OpenReview unreachable: asked again in the next turn
            print(f'wanted: {e}', flush=True)
        if sync and time.time() >= next_round:
            next_round = time.time() + ROUND
            sync_round(con)
        time.sleep(2)


if __name__ == '__main__':
    main(sys.argv[1:])
