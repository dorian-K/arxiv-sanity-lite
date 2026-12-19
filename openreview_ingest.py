"""
Statuses and reviewers' ratings for the paper cards, from the venues openreview_agent.py read (its own
container, data/openreview), stored in refs.sqlite (reviews). Run by docker/update.sh every few minutes.
Matched by title, as refs.arxiv_twin does (a title under refs.SHORT_TITLE words only with an author in
common, which anonymous submissions don't show), both ways round:
- submissions read since the last run, against all of arXiv's titles and ours (a paper not here yet is
  kept by its arXiv id and shows once it comes)
- papers new here since the last run (put on arXiv after the submission was read), against the titles of
  every submission read so far (review_titles)
A paper added from OpenReview and later found on arXiv takes its reviews along (RefsDB.move_paper).
"""

import json

from aslite import db, sources
from aslite.refs import SHORT_TITLE, Matcher, norm, same_paper, title_hash

RECHECK = 7 * 86400  # s: papers this much older than the newest seen are looked at again (late arrivals)
o = sources.OPENREVIEW


def short_ok(title, ours, theirs):
    """a short title is only the same paper with an author in common"""
    return len(norm(title).split()) >= SHORT_TITLE or same_paper(ours, theirs['title'], theirs['authors'])


def ingest():
    """(submissions read, papers matched)"""
    marks = db.openreview_marks()
    con = db.openreview_store()
    venues = {v: dict(json.loads(info or '{}'), id=v) for v, info in con.execute('SELECT id, info FROM venues')}
    pdb, rdb = db.get_papers_db(), db.get_refs_db()
    matcher, found, titles, n = Matcher(pdb, rdb), {}, [], 0

    def add(pid, venue, note):
        found.setdefault(pid, {})[note['id']] = o.review_of(note, note.get('replies') or [], venues.get(venue))

    rows = con.execute(
        'SELECT venue, json, t FROM notes WHERE venue IS NOT NULL AND json IS NOT NULL AND t > ?', (marks['notes'],)
    )
    for venue, raw, t in rows:  # the agent alone writes, one transaction at a time: t only grows
        note, n, marks['notes'] = json.loads(raw), n + 1, max(marks['notes'], t)
        paper = o.paper(note, remember=False)
        if not paper:
            continue
        titles.append((title_hash(paper['title']), note['id']))
        pid = rdb.lookup_title(title_hash(paper['title'])) or matcher._ours_by_title(paper['title'], min_words=1)
        known = pid and pdb.get_many([pid]).get(pid)
        if pid and (
            len(norm(paper['title']).split()) >= SHORT_TITLE or known and short_ok(paper['title'], known, paper)
        ):
            add(pid, venue, note)
    rdb.put_review_titles(titles)

    newest = marks['papers']
    for pid, title, authors, t in pdb.con.execute(
        'SELECT id, title, authors, time FROM papers WHERE time > ?', (marks['papers'] - RECHECK,)
    ):
        newest = max(newest, t)
        ours = {'title': title, 'authors': [{'name': a} for a in json.loads(authors)]}
        for fid in rdb.review_ids(title_hash(title)):
            row = con.execute('SELECT venue, json FROM notes WHERE id = ? AND venue IS NOT NULL', (fid,)).fetchone()
            note = json.loads(row[1]) if row and row[1] else None
            paper = note and o.paper(note, remember=False)
            if paper and short_ok(title, ours, paper):
                add(pid, row[0], note)
    marks['papers'] = newest

    rdb.put_reviews({pid: list(subs.values()) for pid, subs in found.items()})
    db.openreview_marks(marks)
    return n, len(found)


if __name__ == '__main__':
    print("openreview: %d submissions read, %d papers matched" % ingest())
