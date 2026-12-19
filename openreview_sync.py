"""
Where papers stand on OpenReview, for every venue whose submissions are public there: under review,
accepted, rejected or withdrawn, with the reviewers' public ratings, shown on the paper cards
(serve.py review_info). Off unless OPENREVIEW_SYNC=1; in docker it runs inside the openreview container
(openreview_service.py), the only one with the login (OPENREVIEW_USERNAME/OPENREVIEW_PASSWORD: the
admin's own, since OpenReview's terms allow one account per person). Reviews and ratings are CC BY 4.0 under those terms: cards credit OpenReview and link the forum.

Done the way OpenReview's docs ask for bulk data (docs.openreview.net, "best practices for API
scripts" and "how to get all notes for submissions, reviews, ..."): a venue's submissions in pages,
each with its replies (details=replies), one request at a time, never in parallel, through the same
slot as every other OpenReview request (one per sources.OpenReview.pause seconds across processes).
A 429 makes every process wait as long as its Retry-After says (db.host_backoff).

Venues: OpenReview's `active_venues` group (those running now). A venue is read again once a day while
any of its submissions is under review, else once a month; one whose submissions we can't read
(ACL Rolling Review, NeurIPS and ICML keep theirs hidden until decided) once a week.
--all also goes through every venue OpenReview lists (`venues`, the past ones), once, for the scores
of older papers: thousands of venues, so a day or more of slow requests; start it by hand.

Submissions are matched to papers by title (the titles table of every arXiv paper, then ours), as
refs.arxiv_twin does: a title under refs.SHORT_TITLE words only with an author in common, which
anonymous submissions don't show, so those stay unmatched. Papers not here yet are kept too (by
their arXiv id), and show once they come.

    docker compose exec arxiv_resanity_openreview python openreview_sync.py --venue ICLR.cc/2026/Conference --dry-run
    uv run python openreview_sync.py --once                 # locally: the venues that are due, then exit
"""

import argparse
import time
import urllib.error

from aslite import db, sources
from aslite.refs import SHORT_TITLE, Matcher, norm, same_paper, title_hash

PAGE = 200  # submissions per request: with their replies, a page of 1000 can be tens of MB
DUE_OPEN = 86400  # s: a venue with submissions under review is read again after this
DUE_DONE = 30 * 86400  # one whose submissions are all decided
DUE_HIDDEN = 7 * 86400  # one whose submissions we can't read (yet)
ROUND = 3600  # s between rounds (--loop)

o = sources.OPENREVIEW


def call(fn, *args):
    """one request to OpenReview, in its slot; after a 429 every process waits as long as it says, then once more"""
    for attempt in range(3):
        wait = db.host_backoff_left(o.name)
        if wait:
            print(f"OpenReview asked us to wait, {wait:.0f}s", flush=True)
            time.sleep(wait)
        try:
            with o.slot():
                return fn(*args)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 2:
                raise
            db.host_backoff(o.name, sources.retry_after(e.headers, 600 * (attempt + 1), sources.MAX_WAIT))
    return None


def match(pdb, rdb, matcher, note):
    """our (or arXiv's) paper id of a submission, or None"""
    content = note.get('content') or {}
    title = ' '.join(str(o._value(content, 'title', False) or '').split())
    if not norm(title):
        return None
    pid = rdb.lookup_title(title_hash(title)) or matcher._ours_by_title(title, min_words=1)
    if not pid or len(norm(title).split()) >= SHORT_TITLE:
        return pid
    authors = [{'name': a} for a in o._value(content, 'authors', False) or []]
    known = pdb.get_many([pid]).get(pid)
    return pid if known and same_paper(known, title, authors) else None


def due(rdb, venue, now, active):
    """whether to read a venue now: a past one (not active) only once"""
    row = rdb.venue_synced(venue)
    if row is None:
        return True
    if venue not in active:
        return False
    t, n, still_open = row
    return now - t >= (DUE_OPEN if still_open else DUE_DONE if n else DUE_HIDDEN)


def sync_venue(pdb, rdb, venue_id, dry_run=False):
    """reads one venue's public submissions and stores what they say of our papers: (submissions, matched, open)"""
    info = call(o.venue_info, venue_id)
    if info is None:
        if not dry_run:
            rdb.put_venue(venue_id, 0, 0)
        return 0, 0, 0
    matcher = Matcher(pdb, rdb)
    n = still_open = 0
    found = {}
    offset = 0
    while True:
        notes = call(o.submissions, info, offset, PAGE)
        for note in notes:
            if note.get('id') != note.get('forum', note.get('id')) or not sources.public(note):
                continue  # a reply, or a submission only the admin's account may read
            n += 1
            sub = o.review_of(note, (note.get('details') or {}).get('replies') or [], info)
            still_open += sub['status'] == 'review'
            pid = match(pdb, rdb, matcher, note)
            if pid:
                found.setdefault(pid, []).append(sub)
        if len(notes) < PAGE:
            break
        offset += PAGE
    if not dry_run:
        rdb.put_reviews(found)
        rdb.put_venue(venue_id, n, still_open)
    return n, len(found), still_open


def run(venues=None, every=False, dry_run=False):
    t0 = time.time()
    pdb, rdb = db.get_papers_db(), db.get_refs_db()
    explicit = bool(venues)
    active = set()
    if not venues:
        venues = call(o.venue_ids, 'active_venues')
        active = set(venues)
        if every:
            venues += [v for v in call(o.venue_ids, 'venues') if v not in venues]
    done = subs = papers = 0
    for v in venues:
        if not explicit and not due(rdb, v, time.time(), active):
            continue
        try:
            n, m, still_open = sync_venue(pdb, rdb, v, dry_run)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise
            print(f"{v}: {e}", flush=True)  # one venue's trouble, not the others'
            continue
        done, subs, papers = done + 1, subs + n, papers + m
        if n or explicit:
            print(f"{v}: {n} public submissions, {still_open} under review, {m} of our papers", flush=True)
    db.put_job('openreview', time.time() - t0, venues=done, submissions=subs, papers=papers)
    return done


def loop(venues=None, every=False, once=False, dry_run=False):
    """rounds of run() every ROUND seconds (once: one); OpenReview down only skips a round"""
    while True:
        try:
            run(venues, every, dry_run)
        except Exception as e:
            print(f"openreview_sync: {e}", flush=True)
        if once or venues or dry_run:
            return
        time.sleep(ROUND)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--venue', action='append', help='only this venue id (repeatable); read even if not due')
    ap.add_argument('--all', action='store_true', help='also every past venue OpenReview lists (slow: a day or more)')
    ap.add_argument('--once', action='store_true', help='one round, then exit (default: a round every hour)')
    ap.add_argument('--dry-run', action='store_true', help='read and match, store nothing')
    args = ap.parse_args()
    if not o.has_login():  # never through the proxy: the bulk work belongs where the login is
        raise SystemExit(
            "openreview_sync.py needs OPENREVIEW_USERNAME/OPENREVIEW_PASSWORD (in docker: run it in the openreview container)"
        )
    loop(args.venue, args.all, args.once, args.dry_run)
