import io
import json
import urllib.error
import urllib.request

from conftest import run_script

import openreview_agent as agent


def test_agent_and_ingest(corpus, monkeypatch):
    """the agent: logged in, only public notes, reviews trimmed, PDFs, venues in pages, 429s waited out;
    openreview_ingest.py: the venues' submissions matched to our papers, statuses and ratings on refs.sqlite"""
    from aslite import db

    pdb = db.PapersDB()
    a, b, c = (pdb.get_many([p])[p] for p in ('2601.00003', '2601.00004', '2601.00005'))
    monkeypatch.setenv('OPENREVIEW_USERNAME', 'me@example.org')
    monkeypatch.setenv('OPENREVIEW_PASSWORD', 'pw')
    monkeypatch.setattr(agent, 'token', None)
    slept = []
    monkeypatch.setattr(agent.time, 'sleep', slept.append)
    pub = ['everyone']

    def sub(i, title, venueid, replies, readers=pub):
        return {
            'id': f'Sub{i:07d}',
            'forum': f'Sub{i:07d}',
            'readers': readers,
            'cdate': 1790000000000 + i,
            'content': {'title': {'value': title}, 'venueid': {'value': venueid}},
            'details': {'replies': replies},
        }

    def rev(r, readers=pub):
        long = {'value': 'a long review ' * 50}
        inv = ['ICLR.cc/2027/Conference/Submission1/-/Official_Review']
        return {'readers': readers, 'invitations': inv, 'content': {'rating': {'value': r}, 'review': long}}

    decision = {'readers': pub, 'invitations': ['x/-/Decision'], 'content': {'decision': {'value': 'Accept (oral)'}}}
    page = [
        # a review only area chairs (and so maybe the admin) may read: not kept
        sub(1, a['title'], 'ICLR.cc/2027/Conference/Submission', [rev(6), rev(3), rev(1, ['ICLR/Area_Chairs'])]),
        sub(2, b['title'], 'ICLR.cc/2027/Conference', [rev('8: strong accept'), decision]),
        sub(3, 'A paper that is nowhere here at all', 'ICLR.cc/2027/Conference/Submission', []),
        # confidential (the admin reviews it): never kept
        sub(4, c['title'], 'ICLR.cc/2027/Conference/Submission', [rev(9)], readers=['ICLR/Reviewers']),
    ]
    venue = {
        'submission_name': {'value': 'Submission'},
        'submission_venue_id': {'value': 'ICLR.cc/2027/Conference/Submission'},
    }
    calls = []

    def fake(req, timeout=None):
        url = req.full_url
        calls.append(url)
        if url.endswith('/login'):
            return io.BytesIO(json.dumps({'token': 'tok%d' % len(calls)}).encode())
        assert req.get_header('Authorization', '').startswith('Bearer tok')
        if len(calls) == 2:
            raise urllib.error.HTTPError(url, 401, 'expired', {}, None)
        if len(calls) == 5:
            raise urllib.error.HTTPError(url, 429, 'slow down', {'Retry-After': '120'}, None)
        q = url.split('?', 1)[-1]
        if '/pdf' in url:
            return io.BytesIO(b'%PDF-1.4')
        if '/groups' in url:
            return io.BytesIO(json.dumps({'groups': [{'content': venue}]}).encode())
        if 'invitation=' in q:
            return io.BytesIO(json.dumps({'notes': page}).encode())
        if url.startswith('https://api2.') and 'id=Pub0000001' in q:
            return io.BytesIO(json.dumps({'notes': [dict(page[2], id='Pub0000001', forum='Pub0000001')]}).encode())
        if url.startswith('https://api.') and 'id=Old0000001' in q:
            return io.BytesIO(
                json.dumps({'notes': [{'id': 'Old0000001', 'readers': pub, 'content': {'title': 'Old'}}]}).encode()
            )
        if 'id=Sec0000001' in q:
            return io.BytesIO(json.dumps({'notes': [dict(page[3], id='Sec0000001', forum='Sec0000001')]}).encode())
        return io.BytesIO(b'{"notes": []}')

    monkeypatch.setattr(urllib.request, 'urlopen', fake)
    con = agent.connect('data/openreview')
    monkeypatch.setattr(agent, 'DIR', 'data/openreview')
    assert agent.sync_venue(con, 'ICLR.cc/2027/Conference') == (3, 2)
    assert calls[2].endswith('/login') and 120 in slept  # logged in again after the 401, waited out the 429
    kept = {i: json.loads(j) for i, j in con.execute('SELECT id, json FROM notes')}
    assert sorted(kept) == ['Sub0000001', 'Sub0000002', 'Sub0000003']
    assert [r['content'] for r in kept['Sub0000001']['replies']] == [{'rating': {'value': 6}}, {'rating': {'value': 3}}]

    # what the others asked for: a paper (API 2, else API 1), its PDF, and a confidential one: none
    for fid, pdf in [('Pub0000001', 1), ('Old0000001', 0), ('Sec0000001', 1)]:
        con.execute('INSERT INTO wanted VALUES (?, ?, 0)', (fid, pdf))
    con.commit()
    agent.serve_wanted(con)
    got = dict(con.execute("SELECT id, json IS NOT NULL FROM notes WHERE id NOT LIKE 'Sub%'"))
    assert got == {'Pub0000001': 1, 'Old0000001': 1, 'Sec0000001': 0}
    assert db.openreview_pdf('Pub0000001') == b'%PDF-1.4' and con.execute('SELECT count(*) FROM wanted').fetchone() == (
        0,
    )
    assert db.openreview_pdf('Sec0000001') is None  # asked again, and the agent will find nothing again

    # the updater's side
    with db.get_refs_db() as rdb:  # a submission found before, at another venue: it stays
        rdb.put_reviews(
            {a['_id']: [{'id': 'Old0000001', 'venue': 'ICLR 2026', 'status': 'rejected', 'ratings': [], 't': 1}]}
        )
    code, out = run_script('openreview_ingest.py')
    assert code == 0 and '3 submissions read, 2 papers matched' in out, out
    with db.get_refs_db() as rdb:
        got = rdb.reviews_of([a['_id'], b['_id'], c['_id']])
    (new_a, old_a), (sb,) = got[a['_id']]['matches'], got[b['_id']]['matches']
    assert (new_a['venue'], new_a['status'], new_a['ratings'], old_a['id']) == (
        'ICLR 2027',
        'review',
        [6, 3],
        'Old0000001',
    )
    assert (sb['status'], sb['decision'], sb['ratings']) == ('accepted', 'Accept (oral)', [8])
    assert c['_id'] not in got
    assert '0 submissions read' in run_script('openreview_ingest.py')[1]  # only new ones each time

    # on arXiv only after its submission was read: found when it comes
    late = dict(
        a, _id='2601.99999', _idv='2601.99999v1', title='A paper that is nowhere here at all', _time=a['_time'] + 1
    )
    with db.get_papers_db() as w:
        w.upsert([late])
    assert '0 submissions read' in run_script('openreview_ingest.py')[1]  # (last week's papers are looked at again)
    with db.get_refs_db() as rdb:
        (s3,) = rdb.reviews_of(['2601.99999'])['2601.99999']['matches']
        assert (s3['id'], s3['status']) == ('Sub0000003', 'review')
        # a paper added from OpenReview and later found on arXiv: its reviews go along
        rdb.move_paper('2601.99999', b['_id'])
        got = rdb.reviews_of(['2601.99999', b['_id']])
    assert '2601.99999' not in got and {s['id'] for s in got[b['_id']]['matches']} == {'Sub0000002', 'Sub0000003'}


def test_recent_venues_are_read_again_after_leaving_the_active_list(tmp_path):
    """a venue read while its papers were hidden (ICML 2026 before its decisions) is read again within a
    week even once it has left the active list; old venues stay at once a year"""
    import time

    import openreview_agent as agent

    con = agent.connect(str(tmp_path))
    year = time.gmtime().tm_year
    now = time.time()
    rows = [
        (f'ICML.cc/{year}/Conference', now - 8 * 86400, None, 0, 0),  # hidden then: weekly
        (f'ICLR.cc/{year - 1}/Conference', now - 8 * 86400, None, 500, 0),  # read: monthly
        (f'ICLR.cc/{year - 1}/Workshop', now - 31 * 86400, None, 50, 0),
        ('ICLR.cc/2019/Conference', now - 200 * 86400, None, 0, 0),  # old: yearly
    ]
    con.executemany('INSERT INTO venues VALUES (?, ?, ?, ?, ?)', rows)
    assert [agent.due(con, r[0], set()) for r in rows] == [True, False, True, False]


def test_a_hidden_note_does_not_end_a_venues_pages(tmp_path, monkeypatch):
    """a full page with one confidential note in it is not the last (ICML 2026 stopped at 999 of 1000)"""
    import openreview_agent as agent

    pub = ['everyone']
    notes = [{'id': f'N{i}', 'readers': pub if i != 1 else ['ICML/Reviewers'], 'content': {}} for i in range(5)]

    def get(url, params=None, **kw):
        if url.endswith('/groups'):
            return {'groups': [{'content': {}}]}
        return {'notes': notes[params['offset'] : params['offset'] + params['limit']]}

    monkeypatch.setattr(agent, 'get', get)
    monkeypatch.setattr(agent, 'PAGE', 2)
    con = agent.connect(str(tmp_path))
    assert agent.sync_venue(con, 'ICML.cc/2026/Conference') == (4, 0)
    assert {r[0] for r in con.execute('SELECT id FROM notes')} == {'N0', 'N2', 'N3', 'N4'}


def test_ingest_keeps_its_progress_and_skips_an_odd_note(corpus, monkeypatch):
    """the store is matched in steps, each stored with its mark, and a note that fails is skipped (user: every
    run had failed since a day, so MoshiRAG's ICML reviews, read hours before, never reached its card)"""
    import openreview_ingest as ing
    from aslite import db

    pdb = db.PapersDB()
    papers = [pdb.get_many([p])[p] for p in ('2601.00006', '2601.00007', '2601.00008')]
    con = db.openreview_store()
    t0 = max(db.openreview_marks()['notes'], con.execute('SELECT max(t) FROM notes').fetchone()[0] or 0) + 10
    with con:
        for i, p in enumerate(papers):
            note = {'id': f'Odd{i:07d}', 'forum': f'Odd{i:07d}', 'readers': ['everyone'], 'cdate': 1790000000000,
                    'content': {'title': {'value': p['title']}, 'venueid': {'value': 'ICML.cc/2026/Conference'}},
                    'replies': []}  # fmt: skip
            con.execute(
                'INSERT INTO notes VALUES (?, ?, ?, ?)',
                (note['id'], 'ICML.cc/2026/Conference', t0 + i, json.dumps(note)),
            )
    monkeypatch.setattr(ing, 'BATCH', 1)
    real, marks = ing.o.paper, []
    monkeypatch.setattr(ing.o, 'paper', lambda n, **k: 1 / 0 if n['id'] == 'Odd0000001' else real(n, **k))
    keep = db.openreview_marks
    monkeypatch.setattr(db, 'openreview_marks', lambda m=None: (m is not None and marks.append(m['notes'])) or keep(m))
    n, matched = ing.ingest()
    assert n == 3 and matched == 2
    assert marks[:2] == [t0, t0 + 1] and keep()['notes'] == t0 + 2  # stored after each step
    with db.get_refs_db() as rdb:
        got = rdb.reviews_of([p['_id'] for p in papers])
        assert sorted(got) == ['2601.00006', '2601.00008']
    # matching changed since (MATCH_VERSION): every note is matched again, the one skipped too, no command needed
    monkeypatch.setattr(ing.o, 'paper', real)
    keep(dict(keep(), version=1))
    n, matched = ing.ingest()
    assert n == con.execute('SELECT count(*) FROM notes WHERE venue IS NOT NULL AND json IS NOT NULL').fetchone()[0]
    with db.get_refs_db() as rdb:
        assert '2601.00007' in rdb.reviews_of(['2601.00007'])
        with rdb.con:
            rdb.con.execute("DELETE FROM reviews WHERE pid IN ('2601.00006', '2601.00007', '2601.00008')")
    assert keep()['version'] == ing.MATCH_VERSION and ing.ingest()[0] == 0


def test_authors_given_as_dicts_are_names():
    from aslite import sources

    o = sources.OPENREVIEW
    note = {'id': 'X', 'forum': 'X', 'content': {'title': {'value': 'T'}, 'authors': {'value': [
        'Ann Lee', {'fullname': 'Bo Chen'}, {'name': {'first': 'Cy', 'last': 'Du'}}, {'id': '~x1'}, 7]}}}  # fmt: skip
    assert [a['name'] for a in o.paper(note, remember=False)['authors']] == ['Ann Lee', 'Bo Chen', 'Cy Du']


def test_notes_of_any_shape_never_raise():
    """every field of a note and its replies in shapes OpenReview might send (a venue's form decides them): read
    or left out, never an exception (user: four notes with unusual authors stopped the matching for two days)"""
    import itertools

    from aslite import sources

    o = sources.OPENREVIEW
    shapes = [None, '', 'Text 7', 7, 7.5, True, [], ['a', 'b'], [{'x': 1}], {}, {'value': None}, {'value': 'v 6'},
              {'value': ['a', {'fullname': 'B C'}]}, {'value': {'value': 'deep'}}, {'first': 'A', 'last': 'B'}]  # fmt: skip
    fields = ['title', 'authors', 'abstract', 'TL;DR', 'venue', 'venueid', 'rating', 'decision']
    venue = {'id': 'V', 'submission_venue_id': 'V/Submission', 'rejected_venue_id': 'V/Rejected'}
    for field, shape in itertools.product(fields, shapes):
        content = {'title': {'value': 'A title'}, field: shape}
        for note in (
            {'id': 'N', 'forum': 'N', 'content': content, 'cdate': 1790000000000},
            {'id': 'N', 'forum': 'N', 'content': content, 'license': shape, 'pdate': shape if isinstance(shape, int) else None},
            {'id': 'N', 'content': shape if isinstance(shape, dict) else None},
        ):  # fmt: skip
            replies = [{'invitations': ['x/-/Official_Review'], 'content': content},
                       {'invitations': shape, 'invitation': shape, 'content': content},
                       {'invitations': ['x/-/Decision'], 'content': {'decision': shape}}]  # fmt: skip
            p = o.paper(note, remember=False)
            assert p is None or (isinstance(p['title'], str) and all(isinstance(a['name'], str) for a in p['authors']))
            for v in (venue, None, {}):
                r = o.review_of(note, replies, v)
                assert isinstance(r['venue'], str) and all(isinstance(x, (int, float)) for x in r['ratings']), (
                    field,
                    shape,
                )


def test_a_venue_that_answers_403_or_404_waits_its_turn(tmp_path, monkeypatch):
    """ICCV 2023 (403) or a removed workshop (404) once got a request every round, i.e. hourly"""
    import urllib.error

    import openreview_agent as agent

    con = agent.connect(str(tmp_path))
    asked = []

    def get(url, params):
        if url.endswith('/groups'):
            return {
                'groups': [
                    {'members': ['Gone/2026/W'] if params['id'] == 'active_venues' else ['ICCV/2023/Conference']}
                ]
            }
        asked.append(params.get('id') or params.get('invitation'))
        raise urllib.error.HTTPError(url, 404 if 'Gone' in str(asked[-1]) else 403, 'no', {}, None)

    monkeypatch.setattr(agent, 'get', get)
    agent.sync_round(con)
    first = len(asked)
    assert first and con.execute('SELECT count(*) FROM venues').fetchone() == (2,)
    agent.sync_round(con)
    assert len(asked) == first  # nothing asked again before it is due
