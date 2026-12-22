import mmap
import os
import sqlite3

import pytest

from aslite import db


def test_upsert_keeps_the_newest_version(corpus):
    pid = next(iter(corpus))
    p = dict(corpus[pid])
    with db.get_papers_db() as pdb:
        assert len(pdb) == len(corpus)
        assert pdb[pid]['title'] == p['title']
        # an older version is ignored, a newer one replaces it, and search follows along
        assert pdb.upsert([dict(p, title='stale', _time=p['_time'] - 10)]) == 0
        # same version with a time an hour later (another machine's timezone): not an update either
        assert pdb.upsert([dict(p, title='same version', _time=p['_time'] + 3600)]) == 0
        assert pdb.upsert([dict(p, title='zebra crossing', _version=2, _time=p['_time'] + 10)]) == 1
        assert pdb[pid]['_idv'] == pid + 'v2'
        assert pdb.search('zebra')[0] == [pid]
        assert pid not in pdb.search('stale')[0]
        assert pdb.get_many([pid, 'nope']).keys() == {pid}
        assert pdb.times()[pid] == p['_time'] + 10


def test_tags_are_exclusive(corpus):
    pid = next(iter(corpus))
    db.tag_paper('alice', pid, 'cv')
    db.tag_paper('alice', pid, 'cv', neg=True)  # downvoting replaces the like
    assert db.get_tags('alice') == {}
    assert db.get_tags('alice', neg=True) == {'cv': {pid}}
    assert not db.untag_paper('alice', pid, 'cv')
    assert db.untag_paper('alice', pid, 'cv', neg=True)
    db.tag_paper('alice', pid, 'cv')
    db.tag_paper('bob', pid, 'nlp')
    assert db.get_all_tags() == {'alice': {'cv': {pid}}, 'bob': {'nlp': {pid}}}
    assert db.delete_tag('alice', 'cv') and not db.delete_tag('alice', 'cv')


def is_mapped(a):
    while a is not None and not isinstance(a, mmap.mmap):
        a = getattr(a, 'base', None)
    return a is not None


def test_features_are_memory_mapped_and_versioned(features):
    # mapped, not copied: web workers then share one copy through the page cache
    assert is_mapped(features['x'].data) and is_mapped(features['x'].indices)
    first = os.path.realpath(os.path.join(db.FEATURES_DIR, 'current'))
    db.save_features({k: v for k, v in features.items() if k != 'ptoi'})
    again = db.load_features()
    assert again is not features  # a new version gets picked up
    assert (again['x'] != features['x']).nnz == 0
    assert not os.path.exists(first)  # old versions are cleaned up


def test_backup_users(corpus):
    import sqlite3
    import time

    db.tag_paper('alice', next(iter(corpus)), 'cv')
    db.log_fetch('alice', 'old')
    db._run('UPDATE fetches SET time = ?', (time.time() - 3 * 86400,))
    db.log_fetch('alice', 'new')
    path = db.backup_users()
    assert path.endswith('backups/users.sqlite')
    con = sqlite3.connect(path)
    assert con.execute('SELECT user, tag FROM tags').fetchall() == [('alice', 'cv')]
    assert [r[0] for r in con.execute('SELECT pid FROM fetches')] == ['new']  # old log rows pruned
    db.backup_users()  # replaces the one copy


def test_old_embedding_layout_is_compacted(corpus):
    import sqlite3

    import numpy as np

    # a cache in the first layout (WITHOUT ROWID, 4 KB pages)
    con = sqlite3.connect(db.EMBEDDINGS_DB_FILE)
    con.execute('CREATE TABLE embeddings (model TEXT, pid TEXT, vec BLOB, PRIMARY KEY (model, pid)) WITHOUT ROWID')
    vecs = np.random.default_rng(0).normal(size=(50, 768)).astype(np.float16)
    with con:
        con.executemany(
            'INSERT INTO embeddings VALUES (?, ?, ?)', [('m', f'p{i}', v.tobytes()) for i, v in enumerate(vecs)]
        )
    con.close()
    with db.EmbeddingCache('m') as cache:
        assert len(cache.pids()) == 50
        assert np.allclose(cache.matrix(['p3']), vecs[3].astype(np.float32))
    con = sqlite3.connect(db.EMBEDDINGS_DB_FILE)
    assert 'WITHOUT ROWID' not in con.execute("SELECT sql FROM sqlite_master WHERE name='embeddings'").fetchone()[0]
    assert con.execute('PRAGMA page_size').fetchone()[0] == 8192
    assert con.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'


def test_search_wants_every_word_then_any(corpus, monkeypatch):
    a, b, c = sorted(corpus)[:3]
    with db.get_papers_db() as pdb:
        for pid, title, v in ((a, 'zebra quokka', 2), (b, 'zebra alone', 2), (c, 'quokka alone', 2)):
            pdb.upsert([dict(corpus[pid], title=title, _version=v, _time=corpus[pid]['_time'] + 10)])
        pids, scores = pdb.search('the zebra of a quokka')  # stopwords would match every paper
        assert pids[0] == a and set(pids) == {a, b, c} and scores == sorted(scores, reverse=True)
        monkeypatch.setattr(db, 'SEARCH_MIN_ALL', 1)  # enough papers with both words: only those
        assert pdb.search('zebra quokka')[0] == [a]


def test_opening_the_database_is_not_a_change(corpus):
    """SQLite creates an empty WAL on open and deletes it on close: that mustn't look like new papers"""
    from aslite import db

    path = db.PAPERS_DB_FILE
    before = db.db_mtime(path)
    with db.get_papers_db() as pdb:
        pdb.times()
        assert db.db_mtime(path) == before
    assert db.db_mtime(path) == before
    with db.get_papers_db() as pdb:
        p = next(iter(corpus.values()))
        pdb.upsert([{**p, 'title': 'changed', '_version': 2}])
    assert db.db_mtime(path) != before


def test_old_papers_db_gets_columns_and_covering_indexes(tmp_path):
    import sqlite3

    path = str(tmp_path / 'old_papers.sqlite')
    con = sqlite3.connect(path)
    con.execute(
        """CREATE TABLE papers (n INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, version INTEGER NOT NULL,
        time REAL NOT NULL, time_str TEXT NOT NULL, published TEXT NOT NULL, title TEXT NOT NULL,
        summary TEXT NOT NULL, authors TEXT NOT NULL, categories TEXT NOT NULL, comment TEXT NOT NULL DEFAULT '')"""
    )
    con.execute(
        "INSERT INTO papers (id, version, time, time_str, published, title, summary, authors, categories, comment)"
        " VALUES ('2601.00001', 1, 5.0, '', '', 'a title', 'an abstract', '[]', '[\"cs.LG\"]', 'Accepted at ICML 2025')"
    )
    con.commit()
    con.close()
    with db.PapersDB(path) as pdb:
        assert pdb.times() == {'2601.00001': 5.0}
        assert pdb.venues() == {'2601.00001': 'Accepted at ICML 2025'}  # backfilled
        plan = lambda q: ' '.join(str(r[-1]) for r in pdb.con.execute('EXPLAIN QUERY PLAN ' + q))  # noqa: E731
        assert 'COVERING INDEX papers_id_time' in plan('SELECT id, time FROM papers')
        assert 'COVERING INDEX papers_id_venue' in plan("SELECT id, venue FROM papers WHERE venue != ''")


def test_search_results_are_cached_until_the_papers_change(corpus, monkeypatch):
    a = sorted(corpus)[0]
    calls = []
    real = db.PapersDB._search
    monkeypatch.setattr(db.PapersDB, '_search', lambda self, w, n: calls.append(w) or real(self, w, n))
    with db.get_papers_db() as pdb:
        first = pdb.search('paper')
        assert pdb.search('the Paper') == first and len(calls) == 1  # same words: from the cache
        first[0].clear()  # callers get their own lists
        assert pdb.search('paper')[0] and len(calls) == 1
        pdb.upsert([dict(corpus[a], title='okapi', _version=2, _time=corpus[a]['_time'] + 10)])
        assert pdb.search('okapi')[0] == [a]
        assert pdb.search('paper')[0] and len(calls) == 3  # a write empties it
    # another process's write: the files' state is part of the key
    con = sqlite3.connect(db.PAPERS_DB_FILE)
    with con:
        con.execute("UPDATE papers SET title = 'okapi' WHERE id = ?", (sorted(corpus)[1],))
    con.close()
    with db.get_papers_db() as pdb:
        assert set(pdb.search('okapi')[0]) == {a, sorted(corpus)[1]}


def test_user_reads_share_one_connection_per_thread(corpus):
    import threading

    db.tag_paper('alice', 'p1', 'cv')
    con = db._reader_con()
    assert db.get_tags('alice') == {'cv': {'p1'}} and db._reader_con() is con
    db.tag_paper('alice', 'p2', 'cv')  # a commit on another connection is seen at once
    assert db.get_tags('alice') == {'cv': {'p1', 'p2'}} and db._reader_con() is con
    with pytest.raises(sqlite3.OperationalError):
        db._query('DELETE FROM tags')  # reads only
    other = []
    t = threading.Thread(target=lambda: other.append(db._reader_con()))
    t.start()
    t.join()
    assert other[0] is not con
    # the file replaced by another one (a restored backup): opened anew
    path = db.USERS_DB_FILE
    new = sqlite3.connect(path + '.new')
    new.executescript(db.USERS_SCHEMA)
    new.execute("INSERT INTO tags (user, tag, pid, neg) VALUES ('alice', 'nlp', 'p3', 0)")
    new.commit()
    new.close()
    os.replace(path + '.new', path)
    for f in (path + '-wal', path + '-shm'):
        if os.path.exists(f):
            os.remove(f)
    assert db.get_tags('alice') == {'nlp': {'p3'}}


def test_searches_made_ahead_match_the_index(corpus):
    """compute.py's warm_search: one word from search_cache.sqlite, papers added since scored with the same
    bm25 as FTS5's, gives what the index itself gives"""
    pids = sorted(corpus)
    with db.get_papers_db() as pdb:
        words = ['pap', 'paper', 'vision']
        assert pdb.warm_search(words, 60) == 3
        assert pdb.warm_search(words, 60) == 0  # fresh ones are kept
        # new papers after it: one with the word in the title, in the abstract, with accents, and without it
        base = corpus[pids[0]]
        new = [
            dict(base, _id='2612.00001', title='Paper on papers', _time=base['_time'] + 1),
            dict(base, _id='2612.00002', title='Other', summary='a paper, Pápers and more', _time=base['_time'] + 2),
            dict(base, _id='2612.00003', title='Nothing', summary='no such word', _time=base['_time'] + 3),
        ]
        pdb.upsert(new)
        for w in words:
            db._search_cache_clear()
            shared = pdb._shared([w], 2000)
            assert shared is not None
            direct = pdb._search([w], 2000)
            assert shared[0] == direct[0], w
            # the made-ahead scores use the index statistics of then: 3 papers more (of 120) shift them a little
            assert max(abs(a - b) / b for a, b in zip(shared[1], direct[1], strict=True)) < 0.05
        # with the index's statistics of now, the Python bm25 is FTS5's own
        nrow, avgdl = pdb._fts_stats()
        term = pdb._terms(['pap'])[0]
        nhit = pdb.con.execute('SELECT count(*) FROM papers_fts WHERE papers_fts MATCH ?', (term,)).fetchone()[0]
        index = db._NewPapers(pdb.con, 0)
        ours = {
            index.pids[i]: db._bm25(f, index.length[i], nrow, avgdl, nhit)
            for i, f in index.matches('pap', True, 0).items()
        }
        theirs = dict(pdb._run(term, 10000))
        assert ours.keys() == theirs.keys() and '2612.00002' in ours and '2612.00003' not in ours
        assert max(abs(ours[p] - theirs[p]) / theirs[p] for p in ours) < 1e-12
        assert pdb._shared(['paper', 'vision'], 2000) is None  # one word only
        pdb.warm_new_papers()


def test_author_search_is_by_whole_names(tmp_path):
    """author:"Song Han" (the authors on a card link to it): the words in one author's name, not across two"""
    from aslite import db

    con = db.PapersDB(str(tmp_path / 'p.sqlite'))
    who = [
        ['Song Han', 'Ann Lee'],
        ['Yifan Han', 'Song Li'],
        ['Aidan N. Gomez'],
        ['Aidan Gomez', 'Song Han'],
        ['Bernhard Schölkopf'],
    ]
    rows = [
        {'_id': f'2601.0000{i}', '_idv': f'2601.0000{i}v1', '_version': 1, '_time': 100.0 + i, '_time_str': '', 'published': '',
         'title': 'Pruning nets' if i == 0 else 'Other', 'summary': 'Song Han is thanked', 'authors': [{'name': n} for n in names],
         'tags': [{'term': 'cs.LG'}], 'arxiv_comment': '', 'arxiv_journal_ref': ''}
        for i, names in enumerate(who)
    ]  # fmt: skip
    con.upsert(rows)
    find = lambda q: [int(p[-1]) for p in con.search_authors(*db.split_authors(q))[0]]
    assert find('author:"Song Han"') == [3, 0]  # newest first
    assert find('author:"Song Han" pruning') == [0] and find('pruning AUTHOR:han author:"ann lee"') == [0]
    assert (
        sorted(find('author:"Aidan N. Gomez"')) == sorted(find('author:"aidan gom')) == [2, 3]
    )  # an initial, half a name
    assert find('author:"A. Gomez"') == [3, 2] and find('author:gomez') == [3, 2]
    assert find('author:"Song Ha"') == [] and find('au:scholkopf') == [4]
    assert db.split_authors('author: "" the author of x') == ([], 'the author of x')
    assert db.split_authors('coauthor:x')[0] == []
