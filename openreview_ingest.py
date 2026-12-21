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
import sys
import time
import traceback

from aslite import db, sources
from aslite.refs import SHORT_TITLE, Matcher, norm, same_paper, title_hash

RECHECK = 7 * 86400  # s: papers this much older than the newest seen are looked at again (late arrivals)
# raised when matching changes so that notes read before match differently: the next run then matches every
# note again, once (2: notes skipped for authors given as dicts, 2026-12; nothing to run by hand after a pull)
MATCH_VERSION = 2
BATCH = 2000  # submissions per step: what was matched is stored and the mark moves on, so a run cut short
# (a crash, a restart, a re-read of many venues) loses only its last step, never all of them (user: MoshiRAG's
# ICML reviews were read but never shown, every run since had failed and started over from the same mark)
o = sources.OPENREVIEW


def short_ok(title, ours, theirs):
    """a short title is only the same paper with an author in common"""
    return len(norm(title).split()) >= SHORT_TITLE or same_paper(ours, theirs['title'], theirs['authors'])


def ingest(skipped=None):
    """(submissions read, papers matched); skipped: a list that gets the ids of notes that failed"""
    skipped = [] if skipped is None else skipped
    marks = db.openreview_marks()
    if marks.get('version', 1) < MATCH_VERSION:
        print('openreview: matching every note again (matching changed)')
        marks.update(notes=0.0, version=MATCH_VERSION)
    con = db.openreview_store()
    venues = {v: dict(json.loads(info or '{}'), id=v) for v, info in con.execute('SELECT id, info FROM venues')}
    pdb, rdb = db.get_papers_db(), db.get_refs_db()
    matcher, found, titles, n, matched = Matcher(pdb, rdb), {}, [], 0, set()

    def add(pid, venue, note):
        found.setdefault(pid, {})[note['id']] = o.review_of(note, note.get('replies') or [], venues.get(venue))

    def store(mark):
        """what was matched so far, and the mark past it"""
        rdb.put_review_titles(titles)
        rdb.put_reviews({pid: list(subs.values()) for pid, subs in found.items()})
        matched.update(found)
        titles.clear()
        found.clear()
        marks['notes'] = mark
        db.openreview_marks(marks)

    # ids first (small), each note's json read on its own: a run over every venue re-read is ~100k notes
    todo = con.execute(
        'SELECT id, t FROM notes WHERE venue IS NOT NULL AND json IS NOT NULL AND t > ? ORDER BY t', (marks['notes'],)
    ).fetchall()
    last, step = marks['notes'], 0
    for fid, t in todo:
        # a step ends between two fetch times only: the notes of one time all go in the same step
        if step >= BATCH and t > last:
            store(last)
            step = 0
        last, step, n = t, step + 1, n + 1
        try:
            row = con.execute('SELECT venue, json FROM notes WHERE id = ?', (fid,)).fetchone()
            if not row or not row[1]:
                continue
            venue, note = row[0], json.loads(row[1])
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
        except Exception as e:  # one odd note never stops the rest
            print('openreview: note %s skipped: %r' % (fid, e))
            skipped.append('%s: %r' % (fid, e))
    store(last)

    newest = marks['papers']
    for pid, title, authors, t in pdb.con.execute(
        'SELECT id, title, authors, time FROM papers WHERE time > ?', (marks['papers'] - RECHECK,)
    ):
        newest = max(newest, t)
        ours = {'title': title, 'authors': [{'name': a} for a in json.loads(authors)]}
        for fid in rdb.review_ids(title_hash(title)):
            try:
                row = con.execute('SELECT venue, json FROM notes WHERE id = ? AND venue IS NOT NULL', (fid,)).fetchone()
                note = json.loads(row[1]) if row and row[1] else None
                paper = note and o.paper(note, remember=False)
                if paper and short_ok(title, ours, paper):
                    add(pid, row[0], note)
            except Exception as e:
                print('openreview: note %s skipped for %s: %r' % (fid, pid, e))
                skipped.append('%s: %r' % (fid, e))
    marks['papers'] = newest
    store(marks['notes'])
    return n, len(matched)


def behind():
    """s between the newest note the agent stored and the newest one matched: more than a run's worth means
    runs fail (as for two days in 2026-12, unseen until a paper's reviews were missing)"""
    newest = db.openreview_store().execute('SELECT max(t) FROM notes WHERE json IS NOT NULL').fetchone()[0]
    return max(0.0, (newest or 0) - db.openreview_marks()['notes'])


def main():
    """a run, put on /stats when it read something or went wrong (it runs every few minutes)"""
    t0, skipped = time.time(), []
    try:
        n, matched = ingest(skipped)
    except Exception as e:
        traceback.print_exc()
        db.put_job('openreview', time.time() - t0, ok=False, error=repr(e)[:300], behind=behind())
        sys.exit(1)
    print("openreview: %d submissions read, %d papers matched" % (n, matched))
    if n or skipped:
        db.put_job('openreview', time.time() - t0, ok=True, read=n, matched=matched, skipped=skipped[:5],
                   n_skipped=len(skipped), behind=behind())  # fmt: skip


if __name__ == '__main__':
    main()
