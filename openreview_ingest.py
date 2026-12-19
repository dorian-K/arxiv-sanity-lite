"""
Statuses and reviewers' ratings for the paper cards, from the venues openreview_agent.py read (its own
container, data/openreview): new submissions there are matched to papers by title, as refs.arxiv_twin
does (all of arXiv's titles, then ours; a title under refs.SHORT_TITLE words only with an author in
common, which anonymous submissions don't show), and stored in refs.sqlite (reviews). Papers not here
yet are kept by their arXiv id and show once they come. Run by docker/update.sh every few minutes.
"""

import json

from aslite import db, sources
from aslite.refs import SHORT_TITLE, Matcher, norm, same_paper, title_hash


def match(pdb, rdb, matcher, paper):
    title = paper['title']
    pid = rdb.lookup_title(title_hash(title)) or matcher._ours_by_title(title, min_words=1)
    if not pid or len(norm(title).split()) >= SHORT_TITLE:
        return pid
    known = pdb.get_many([pid]).get(pid)
    return pid if known and same_paper(known, title, paper['authors']) else None


def ingest():
    """the submissions fetched since the last run: (read, matched)"""
    since = mark = db.openreview_ingested()
    con = db.openreview_store()
    venues = {v: dict(json.loads(info or '{}'), id=v) for v, info in con.execute('SELECT id, info FROM venues')}
    rows = con.execute(
        'SELECT venue, json, t FROM notes WHERE venue IS NOT NULL AND json IS NOT NULL AND t > ?', (since,)
    )
    pdb, rdb = db.get_papers_db(), db.get_refs_db()
    matcher, found, n = Matcher(pdb, rdb), {}, 0
    for venue, raw, t in rows:  # the agent alone writes, one transaction at a time: t only grows
        note, n, mark = json.loads(raw), n + 1, max(mark, t)
        paper = sources.OPENREVIEW.paper(note, remember=False)
        pid = paper and match(pdb, rdb, matcher, paper)
        if pid:
            found.setdefault(pid, []).append(
                sources.OPENREVIEW.review_of(note, note.get('replies') or [], venues.get(venue))
            )
    rdb.put_reviews(found)
    db.openreview_ingested(mark)
    return n, len(found)


if __name__ == '__main__':
    print("openreview: %d submissions read, %d papers matched" % ingest())
