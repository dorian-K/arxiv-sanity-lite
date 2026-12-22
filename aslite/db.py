"""
Database support functions.
The idea is that none of the individual scripts deal directly with the file system.
Any of the file system I/O and the associated settings are in this single file.

Storage, all in DATA_DIR:
    papers.sqlite      papers, one row each, plus an FTS5 index for search that triggers
                       keep in sync. written by the fetch/import scripts, read by everything
    users.sqlite       accounts, tags and downvotes, written by serve.py
    embeddings.sqlite  per-paper embedding cache of compute.py, per model
    models.sqlite      the trained ranking model per user and tag(s), a cache that serve.py
                       fills and that can be deleted any time
    features/          what compute.py produces for ranking: .npy arrays that every reader
                       memory-maps, so web workers share one copy in the page cache
All databases run in WAL mode, so the web server keeps reading while the updater writes.
"""

import io
import os
import math
import re
import json
import time
import pickle
import hashlib
import fcntl
import shutil
import sqlite3
import unicodedata
import secrets
import threading
import contextvars
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sp

from aslite.arxiv import venue
from aslite.sources import ARXIV, abs_url

# -----------------------------------------------------------------------------
# global configuration

# override to keep several corpora apart, e.g. ARXIV_SANITY_DATA=data/5y for a bulk import
DATA_DIR = os.environ.get('ARXIV_SANITY_DATA', 'data')

PAPERS_DB_FILE = os.path.join(DATA_DIR, 'papers.sqlite')
USERS_DB_FILE = os.path.join(DATA_DIR, 'users.sqlite')
EMBEDDINGS_DB_FILE = os.path.join(DATA_DIR, 'embeddings.sqlite')
FEATURES_DIR = os.path.join(DATA_DIR, 'features')
MODELS_DB_FILE = os.path.join(DATA_DIR, 'models.sqlite')
SEARCH_TERMS_FILE = os.path.join(DATA_DIR, 'search_terms.json')  # aslite/spell.py
METRICS_DB_FILE = os.path.join(DATA_DIR, 'metrics.sqlite')  # timings for /stats, safe to delete
REFS_DB_FILE = os.path.join(DATA_DIR, 'refs.sqlite')  # references of papers (aslite/refs.py)
THUMBS_DIR = os.path.join(DATA_DIR, 'thumbs')  # aslite/thumbs.py: <pid>.figure.jpg, <pid>.page.jpg
PDFS_DIR = os.path.join(DATA_DIR, 'pdfs')  # PDFs users asked to read offline (offline_pdfs), <pid>.pdf

# -----------------------------------------------------------------------------
# sqlite plumbing

_schema_done = set()
_schema_lock = threading.Lock()


def connect(path, schema, page_size=None):
    """
    a connection with the schema in place (created once per process and file). page_size
    only applies to a new file: it has to be set before WAL mode writes the first page
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    con = sqlite3.connect(path, timeout=60, check_same_thread=False)
    con.execute('PRAGMA busy_timeout = 60000')
    con.execute('PRAGMA synchronous = NORMAL')  # safe with WAL, and much faster for bulk writes
    key = os.path.abspath(path)
    if key not in _schema_done:
        with _schema_lock:
            if page_size:
                con.execute(f'PRAGMA page_size = {int(page_size)}')
            con.execute('PRAGMA journal_mode = WAL')  # stored in the file, so only needed once
            con.executescript(schema)
            _schema_done.add(key)
    return con


def snapshot(src, dst):
    """consistent copy of a live database (e.g. to send it to another machine)"""
    s, d = sqlite3.connect(src), sqlite3.connect(dst)
    with d:
        s.backup(d)
    s.close()
    d.close()


def db_mtime(path):
    """
    changes whenever anything is written to the database, WAL included. an empty WAL doesn't
    count: SQLite creates it when the first connection opens and deletes it when the last one
    closes, so on a quiet server every request would look like a change (and reload ~2 s of
    paper times in serve.py)
    """
    out = [os.path.getmtime(path) if os.path.exists(path) else 0]
    try:
        st = os.stat(path + '-wal')
        out.append(st.st_mtime if st.st_size else 0)
    except OSError:
        out.append(0)
    return tuple(out)


# -----------------------------------------------------------------------------
# papers

PAPERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    n INTEGER PRIMARY KEY,      -- stable rowid, which the search index refers to
    id TEXT NOT NULL UNIQUE,    -- 2601.00001
    version INTEGER NOT NULL,
    time REAL NOT NULL,         -- when the latest version came out (unix time)
    time_str TEXT NOT NULL,
    published TEXT NOT NULL,    -- first version, 2026-01-01T00:00:00Z
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    authors TEXT NOT NULL,      -- json list of names
    categories TEXT NOT NULL,   -- json list, primary category first
    comment TEXT NOT NULL DEFAULT '',
    journal_ref TEXT NOT NULL DEFAULT '',  -- where it was published, if the authors said so
    venue TEXT NOT NULL DEFAULT ''         -- aslite.arxiv.venue() of comment and journal_ref
);
CREATE INDEX IF NOT EXISTS papers_time ON papers(time);

-- full-text search over the papers table itself (external content: nothing is stored twice)
CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
    title, authors, summary, content='papers', content_rowid='n',
    tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS papers_ai AFTER INSERT ON papers BEGIN
    INSERT INTO papers_fts(rowid, title, authors, summary) VALUES (new.n, new.title, new.authors, new.summary);
END;
CREATE TRIGGER IF NOT EXISTS papers_ad AFTER DELETE ON papers BEGIN
    INSERT INTO papers_fts(papers_fts, rowid, title, authors, summary)
        VALUES ('delete', old.n, old.title, old.authors, old.summary);
END;
CREATE TRIGGER IF NOT EXISTS papers_au AFTER UPDATE OF title, authors, summary ON papers BEGIN
    INSERT INTO papers_fts(papers_fts, rowid, title, authors, summary)
        VALUES ('delete', old.n, old.title, old.authors, old.summary);
    INSERT INTO papers_fts(rowid, title, authors, summary) VALUES (new.n, new.title, new.authors, new.summary);
END;
"""
_COLS = 'id, version, time, time_str, published, title, summary, authors, categories, comment, journal_ref, venue'
# fewer papers that have every word of a query: also show those with any of them
SEARCH_MIN_ALL = 50
SEARCH_OR_MAX_DOCS = 20000  # words in more papers than this are left out of the any-word fallback

# bm25 weights per column: a word in the title counts for more than one in the abstract
SEARCH_WEIGHTS = (20.0, 10.0, 1.0)

# results of recent searches, per process: ranking is ~1 us per matching paper inside FTS5 (bm25, not the
# prefix match or the sort), so a common word costs 0.1-0.6 s on 650k papers however the query is written,
# and serve.py asks again for the same words whenever its own cache key moves (a vote, another time window,
# another user). keyed by the database files' state, emptied by this process's writes, and short-lived
AUTHOR_MAX = 8000  # papers looked at for an author's name (a common surname alone has more: the latest added)
SEARCH_CACHE_SIZE = 32  # ~200 kB each at the full limit
SEARCH_CACHE_TTL = 600
_search_cache = OrderedDict()
_search_cache_lock = threading.Lock()

# the slowest searches (one common word or the start of one, as typed: 'tra' matches 400k papers) are made
# ahead by compute.py (warm_search) into search_cache.sqlite next to papers.sqlite, shared by every worker.
# papers added since are scored in Python with FTS5's own bm25 and the index's statistics of then
# (_bm25: equal to FTS5's to 1e-15) and merged in: the index can't be asked for new papers only, a prefix's
# rowid > n query still reads every match. only compute.py writes it, from the index's own words, so no
# query anyone typed is stored. safe to delete
SEARCH_SHARED_TTL = 36 * 3600  # older ones aren't used (scores drift as papers come and change)
SEARCH_SHARED_NEW_MAX = 20000  # more new papers than this: searched in the index again
SEARCH_SHARED_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    key TEXT PRIMARY KEY,
    made REAL NOT NULL,
    upto INTEGER NOT NULL,
    nrow INTEGER NOT NULL,
    avgdl REAL NOT NULL,
    nhit INTEGER NOT NULL,
    pids TEXT NOT NULL,
    scores BLOB NOT NULL
) WITHOUT ROWID;
"""
_FTS_TOKEN = re.compile(r'[^\W_]+')  # unicode61: letters and digits, everything else separates


def _varint(b, i):
    """SQLite's varint at b[i]: (value, next i)"""
    v = 0
    for _ in range(8):
        c = b[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i
    return (v << 8) | b[i], i + 1


def _fts_tokens(text):
    """the words FTS5's unicode61 tokenizer (remove_diacritics 2) makes of text"""
    text = unicodedata.normalize('NFKD', (text or '').lower())
    return _FTS_TOKEN.findall(''.join(c for c in text if not unicodedata.combining(c)))


# author:"Song Han", author:han or au:han in a search: papers by that author. a closed quote is the whole
# name; without one the last word may be a beginning (a search goes out while it is typed)
_AUTHOR = re.compile(r'(?<!\w)(?:authors?|au):\s*(?:"([^"]*)("|$)|([^\s"]+))', re.I)


def split_authors(q):
    """([(name's words, whether complete)], the rest of the query) of a search with author:... in it"""
    names = []
    for m in _AUTHOR.finditer(q):
        words = _fts_tokens((m.group(1) if m.group(3) is None else m.group(3)).replace('_', ' '))
        if words:
            names.append((words, bool(m.group(2))))
    return names, ' '.join(_AUTHOR.sub(' ', q).split())


def _is_author(want, whole, name):
    """whether an author's name has these words in this order: 'aidan gomez' is Aidan N. Gomez too, and 'aidan n gomez'
    Aidan Gomez (initials count only beside a single longer word: 'j smith')"""
    if sum(len(w) > 1 for w in want) > 1:
        want = [w for w in want if len(w) > 1]
    have = iter(_fts_tokens(name))
    for i, w in enumerate(want):
        start = len(w) == 1 or (not whole and i == len(want) - 1)
        if not any(h.startswith(w) if start else h == w for h in have):
            return False
    return True


def _bm25(freq, length, nrow, avgdl, nhit):
    """FTS5's bm25 (fts5_aux.c, k1 1.2, b 0.75) of one word in a paper: freq its count weighted by column
    (SEARCH_WEIGHTS), length the paper's words; as search() scores it (higher is better)"""
    idf = math.log((nrow - nhit + 0.5) / (nhit + 0.5))
    idf = idf if idf > 0 else 1e-6
    return idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * length / avgdl))


class _NewPapers:
    """the words of the papers after rowid `after`, per process, for scoring them without the index"""

    _lock = threading.Lock()
    _built = {}  # papers.sqlite path -> _NewPapers

    def __init__(self, con, after):
        self.after, self.newest = after, con.execute('SELECT COALESCE(MAX(n), 0) FROM papers').fetchone()[0]
        self.n, self.pids, self.length, self.words = [], [], [], {}  # words: token -> {paper: weighted count}
        for n, pid, *cols in con.execute('SELECT n, id, title, authors, summary FROM papers WHERE n > ?', (after,)):
            i = len(self.pids)
            self.n.append(n)
            self.pids.append(pid)
            length = 0
            for weight, text in zip(SEARCH_WEIGHTS, cols, strict=True):
                tokens = _fts_tokens(text)
                length += len(tokens)
                for t in tokens:
                    d = self.words.setdefault(t, {})
                    d[i] = d.get(i, 0.0) + weight
            self.length.append(length)

    @classmethod
    def get(cls, con, path, after, newest):
        with cls._lock:
            have = cls._built.get(path)
            if have is None or have.after > after or have.newest != newest:
                have = cls._built[path] = _NewPapers(con, after)
            return have

    def matches(self, word, prefix, after):
        """{paper index: weighted count} of the papers after rowid `after` that have the word"""
        out = {}
        for t, d in self.words.items():
            if t.startswith(word) if prefix else t == word:
                for i, f in d.items():
                    if self.n[i] > after:
                        out[i] = out.get(i, 0.0) + f
        return out


def _files_state(path):
    """(mtime, size) of a database and its WAL: changes with every commit, from any process"""
    out = []
    for f in (path, path + '-wal'):
        try:
            st = os.stat(f)
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def _search_cache_clear():
    with _search_cache_lock:
        _search_cache.clear()


def _row_to_paper(r):
    """a row as the paper dict the rest of the code uses (the shape arxiv_daemon.py always stored)"""
    pid, version, t, time_str, published, title, summary, authors, cats, comment, journal_ref, venue_ = r
    return {
        '_id': pid,
        '_idv': f'{pid}v{version}',
        '_version': version,
        '_time': t,
        '_time_str': time_str,
        'link': abs_url(pid),
        'published': published,
        'title': title,
        'summary': summary,
        'authors': [{'name': a} for a in json.loads(authors)],
        'tags': [{'term': c} for c in json.loads(cats)],
        'arxiv_comment': comment,
        'arxiv_journal_ref': journal_ref,
        'venue': venue_,
    }


def _paper_to_row(p):
    return (
        p['_id'],
        int(p['_version']),
        float(p['_time']),
        p['_time_str'],
        p.get('published', ''),
        p['title'],
        p['summary'],
        json.dumps([a['name'] for a in p['authors']], ensure_ascii=False),
        json.dumps([t['term'] for t in p['tags']]),
        p.get('arxiv_comment') or '',
        p.get('arxiv_journal_ref') or '',
        venue(p.get('arxiv_comment') or '', p.get('arxiv_journal_ref') or ''),
    )


_papers_columns_done = set()


class PapersDB:
    """
    the papers. reads like a dict of pid -> paper dict (`pid in db`, `db[pid]`, `len(db)`,
    `db.keys()`, `db.items()`), writes go through upsert. use as a context manager or close()
    """

    def __init__(self, path=None):
        self.path = path or PAPERS_DB_FILE
        self.con = connect(self.path, PAPERS_SCHEMA)
        key = os.path.abspath(self.path)
        if key not in _papers_columns_done:
            self._add_columns()
            self._add_indexes()
            _papers_columns_done.add(key)

    def _add_columns(self):
        """
        columns added after the table first shipped (CREATE TABLE IF NOT EXISTS won't add them).
        under the write lock, so two processes starting at once don't both add them
        """
        if {'journal_ref', 'venue'} <= {r[1] for r in self.con.execute('PRAGMA table_info(papers)')}:
            return
        self.con.execute('BEGIN IMMEDIATE')
        try:
            cols = {r[1] for r in self.con.execute('PRAGMA table_info(papers)')}
            if 'journal_ref' not in cols:
                self.con.execute("ALTER TABLE papers ADD COLUMN journal_ref TEXT NOT NULL DEFAULT ''")
            if 'venue' not in cols:
                self.con.execute("ALTER TABLE papers ADD COLUMN venue TEXT NOT NULL DEFAULT ''")
                # the search index only needs updating when its own columns change, not for this
                self.con.execute('DROP TRIGGER IF EXISTS papers_au')
                self.con.execute(PAPERS_SCHEMA[PAPERS_SCHEMA.index('CREATE TRIGGER IF NOT EXISTS papers_au') :].strip())
                # one-time backfill, about 20 s for 465k papers
                self.con.create_function('venue', 2, venue, deterministic=True)
                self.con.execute('UPDATE papers SET venue = venue(comment, journal_ref)')
            self.con.execute('COMMIT')
        except BaseException:
            self.con.execute('ROLLBACK')
            raise

    # covering indexes for times() and venues(), which every web worker reads after any change to the
    # papers: without them each read scans the whole table, abstracts and all (0.9 s warm, 4-6 s cold on
    # 657k papers; 0.4 s and 0.13 s with them). here, not in PAPERS_SCHEMA: `venue` may not exist yet there
    INDEXES = {
        'papers_id_time': 'ON papers(id, time)',
        'papers_id_venue': "ON papers(id, venue) WHERE venue != ''",
    }

    def _add_indexes(self):
        """the INDEXES a database from before them lacks (about a second for 657k papers), under the write lock"""
        have = {r[0] for r in self.con.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        if set(self.INDEXES) <= have:
            return
        self.con.execute('BEGIN IMMEDIATE')
        try:
            for name, what in self.INDEXES.items():
                self.con.execute(f'CREATE INDEX IF NOT EXISTS {name} {what}')
            self.con.execute('COMMIT')
        except BaseException:
            self.con.execute('ROLLBACK')
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.con.close()

    def __len__(self):
        return self.con.execute('SELECT count(*) FROM papers').fetchone()[0]

    def __contains__(self, pid):
        return self.con.execute('SELECT 1 FROM papers WHERE id = ?', (pid,)).fetchone() is not None

    def __getitem__(self, pid):
        r = self.con.execute(f'SELECT {_COLS} FROM papers WHERE id = ?', (pid,)).fetchone()
        if r is None:
            raise KeyError(pid)
        return _row_to_paper(r)

    def get_many(self, pids):
        """{pid: paper} for the pids that exist, in one query per 500"""
        pids, out = list(pids), {}
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            q = f"SELECT {_COLS} FROM papers WHERE id IN ({','.join('?' * len(chunk))})"
            for r in self.con.execute(q, chunk):
                out[r[0]] = _row_to_paper(r)
        return out

    def keys(self):
        return [r[0] for r in self.con.execute('SELECT id FROM papers ORDER BY n')]

    def not_arxiv(self):
        """[(pid, title)] of the papers from other sites (aslite/sources.py), the few users added"""
        rows = self.con.execute("SELECT id, title FROM papers WHERE id NOT GLOB '[0-9][0-9][0-9][0-9].[0-9]*'")
        return [(p, t) for p, t in rows if not ARXIV.owns(p)]

    def delete(self, pids):
        try:
            with self.con:
                self.con.executemany('DELETE FROM papers WHERE id = ?', [(p,) for p in pids])
        finally:
            _search_cache_clear()

    def items(self):
        """(pid, paper) for all papers, in insertion order, streamed"""
        for r in self.con.execute(f'SELECT {_COLS} FROM papers ORDER BY n'):
            yield r[0], _row_to_paper(r)

    def times(self):
        """{pid: time of the latest version}"""
        return dict(self.con.execute('SELECT id, time FROM papers'))

    def venues(self):
        """{pid: venue} of the papers that say where they were accepted or published"""
        return dict(self.con.execute("SELECT id, venue FROM papers WHERE venue != ''"))

    def recompute_venues(self):
        """fills the venue column again, after aslite.arxiv.venue() changed (a few seconds per 100k papers)"""
        self.con.create_function('venue', 2, venue, deterministic=True)
        with self.con:
            self.con.execute("UPDATE papers SET venue = venue(comment, journal_ref)")

    def upsert(self, papers):
        """
        stores papers that are new, or newer versions of ones we have, in one transaction.
        returns how many were written. "newer" goes by version number, not time: times
        stored before calendar.timegm was used can be off by the fetching machine's utc offset
        """
        try:
            return self._upsert(papers)
        finally:
            _search_cache_clear()  # the files' state is in the key too, but their mtime may not have moved yet

    def _upsert(self, papers):
        with self.con:
            cur = self.con.executemany(
                f"INSERT INTO papers ({_COLS}) VALUES ({', '.join('?' * len(_COLS.split(', ')))}) "
                "ON CONFLICT(id) DO UPDATE SET "
                + ', '.join(f'{c} = excluded.{c}' for c in _COLS.split(', ')[1:])
                + " WHERE excluded.version > papers.version",
                (_paper_to_row(p) for p in papers),
            )
        return cur.rowcount  # counts papers only, not the search index rows the triggers write

    def search(self, q, limit=2000):
        """
        best matching (pids, scores) for a free-text query: papers with every word first, then,
        if those are few, papers with any of them. words of 3+ letters also match as prefixes,
        so 'diffus' finds diffusion. stopwords are left out (else 'a survey of ...' matches every
        paper); ranking costs time per matching paper, ~0.5 s per 300k
        """
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # only here: a heavy import

        words = re.findall(r'\w+', q.lower())
        words = [w for w in words if w not in ENGLISH_STOP_WORDS] or words
        if not words:
            return [], []
        # everything the answer depends on, the module's settings included (tests change them)
        key = (
            os.path.abspath(self.path),
            _files_state(self.path),
            tuple(words),
            limit,
            SEARCH_MIN_ALL,
            SEARCH_OR_MAX_DOCS,
            SEARCH_WEIGHTS,
        )
        now = time.monotonic()
        with _search_cache_lock:
            hit = _search_cache.get(key)
            if hit is not None and now - hit[0] < SEARCH_CACHE_TTL:
                _search_cache.move_to_end(key)
                return list(hit[1]), list(hit[2])
        hit = self._shared(words, limit)
        pids, scores = hit if hit is not None else self._search(words, limit)
        with _search_cache_lock:
            _search_cache[key] = (now, tuple(pids), tuple(scores))
            _search_cache.move_to_end(key)
            while len(_search_cache) > SEARCH_CACHE_SIZE:
                _search_cache.popitem(last=False)
        return pids, scores

    def search_authors(self, authors, words='', limit=2000):
        """
        (pids, scores) of the papers by all of these authors (split_authors), the newest first, or with words the
        best match for them. the index finds papers with the name's words among their authors, and the names
        themselves decide: 'Han Song' isn't by the authors 'Yifan Han, Song Li'
        """
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        parts = []
        for want, whole in authors:
            long = [w for w in want if len(w) > 1] or want
            open_end = not whole and (len(want) > 1 or len(want[0]) >= 3)
            terms = [f'"{w}"*' if len(w) == 1 or (open_end and w == want[-1]) else f'"{w}"' for w in long]
            # near each other: far fewer papers to check than with the words anywhere among the authors
            parts.append('authors : ' + (f'NEAR({" ".join(terms)}, 4)' if len(terms) > 1 else terms[0]))
        words = [w for w in re.findall(r'\w+', words.lower()) if w not in ENGLISH_STOP_WORDS]
        match = ' AND '.join([f'({p})' for p in parts] + self._terms(words))
        if words:
            rows = self._run(match, AUTHOR_MAX)
            names = {}
            for i in range(0, len(rows), 500):
                chunk = [r[0] for r in rows[i : i + 500]]
                q = 'SELECT id, authors FROM papers WHERE id IN (%s)' % ','.join('?' * len(chunk))
                names.update(self.con.execute(q, chunk))
            rows = [(p, names.get(p, '[]'), sc) for p, sc in rows]
        else:
            rows = self.con.execute(
                'SELECT p.id, p.authors, p.time FROM (SELECT rowid AS r FROM papers_fts WHERE papers_fts MATCH ? '
                'ORDER BY rowid DESC LIMIT ?) JOIN papers p ON p.n = r ORDER BY p.time DESC',
                (match, AUTHOR_MAX),
            )
        out = []
        for pid, names, sc in rows:
            names = json.loads(names)
            if all(any(_is_author(want, whole, n) for n in names) for want, whole in authors):
                out.append((pid, float(sc)))
                if len(out) == limit:
                    break
        return [p for p, _ in out], [sc for _, sc in out]

    @staticmethod
    def _terms(words):
        return [f'"{w}"*' if len(w) >= 3 else f'"{w}"' for w in words]

    def _run(self, match, n, after=0):
        """the best n (pid, score) for an FTS5 query, of the papers with rowid > after"""
        bm25 = 'bm25(papers_fts, %s)' % ', '.join(str(w) for w in SEARCH_WEIGHTS)
        # rank inside the index and join only the best: joining every match costs as much again
        return self.con.execute(
            f"SELECT p.id, s FROM (SELECT rowid AS r, -{bm25} AS s FROM papers_fts "
            f"WHERE papers_fts MATCH ? AND rowid > ? ORDER BY {bm25} LIMIT ?) JOIN papers p ON p.n = r ORDER BY s DESC",
            (match, after, n),
        ).fetchall()

    def _shared_path(self):
        return os.path.join(os.path.dirname(os.path.abspath(self.path)), 'search_cache.sqlite')

    @staticmethod
    def _shared_key(words, limit):
        return json.dumps([list(words), limit, list(SEARCH_WEIGHTS)])

    def _shared(self, words, limit):
        """search() of one word from search_cache.sqlite with the papers added since merged in, or None"""
        path = self._shared_path()
        if len(words) != 1 or not os.path.exists(path):
            return None
        try:
            con = sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=5)
            try:
                row = con.execute(
                    'SELECT made, upto, nrow, avgdl, nhit, pids, scores FROM results WHERE key = ?',
                    (self._shared_key(words, limit),),
                ).fetchone()
            finally:
                con.close()
        except sqlite3.Error:
            return None
        if row is None or time.time() - row[0] > SEARCH_SHARED_TTL:
            return None
        made, upto, nrow, avgdl, nhit, pids, scores = row
        pids = pids.split('\n') if pids else []
        scores = np.frombuffer(scores, dtype=np.float64).tolist()
        newest = self.con.execute('SELECT COALESCE(MAX(n), 0) FROM papers').fetchone()[0]
        if newest - upto > SEARCH_SHARED_NEW_MAX:
            return None
        if newest > upto:
            word = words[0]
            index = _NewPapers.get(self.con, os.path.abspath(self.path), upto, newest)
            hits = index.matches(word, len(word) >= 3, upto)
            new = [(index.pids[i], _bm25(f, index.length[i], nrow, avgdl, nhit)) for i, f in hits.items()]
            if new:
                known = {p for p, _ in new}
                merged = new + [(p, sc) for p, sc in zip(pids, scores, strict=True) if p not in known]
                merged.sort(key=lambda r: -r[1])
                pids, scores = [p for p, _ in merged[:limit]], [sc for _, sc in merged[:limit]]
        return pids, scores

    def warm_new_papers(self):
        """reads the papers newer than the oldest search made ahead (see _shared), so no search waits for it"""
        path = self._shared_path()
        if not os.path.exists(path):
            return
        con = sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=5)
        try:
            upto = con.execute(
                'SELECT MIN(upto) FROM results WHERE made > ?', (time.time() - SEARCH_SHARED_TTL,)
            ).fetchone()[0]
        finally:
            con.close()
        newest = self.con.execute('SELECT COALESCE(MAX(n), 0) FROM papers').fetchone()[0]
        if upto is not None and upto < newest and newest - upto <= SEARCH_SHARED_NEW_MAX:
            _NewPapers.get(self.con, os.path.abspath(self.path), upto, newest)

    def _fts_stats(self):
        """(papers, average words per paper) of the search index, as its bm25 uses them"""
        block = self.con.execute('SELECT block FROM papers_fts_data WHERE id = 1').fetchone()
        vals, i = [], 0
        while block and i < len(block[0]):
            v, i = _varint(block[0], i)
            vals.append(v)
        nrow = vals[0] if vals else 0
        return nrow, (sum(vals[1:]) / nrow if nrow else 1.0)

    def warm_search(self, words, budget, limit=2000, fresh=20 * 3600):
        """
        makes the searches of these single words (or word starts) ahead into search_cache.sqlite, the
        least fresh first, until budget seconds are used; skips those made within fresh seconds. returns
        how many it made
        """
        con = connect(self._shared_path(), SEARCH_SHARED_SCHEMA)
        try:
            made = dict(con.execute('SELECT key, made FROM results'))
            keys = {w: self._shared_key([w], limit) for w in words}
            todo = sorted(
                (w for w in words if time.time() - made.get(keys[w], 0) > fresh), key=lambda w: made.get(keys[w], 0)
            )
            t0, n = time.time(), 0
            for w in todo:
                if time.time() - t0 > budget:
                    break
                term = self._terms([w])[0]
                # upto first: a paper added meanwhile is in both, and _shared keeps it once
                upto = self.con.execute('SELECT COALESCE(MAX(n), 0) FROM papers').fetchone()[0]
                nrow, avgdl = self._fts_stats()
                nhit = self.con.execute('SELECT count(*) FROM papers_fts WHERE papers_fts MATCH ?', (term,)).fetchone()[
                    0
                ]
                rows = self._run(term, limit)
                scores = np.array([r[1] for r in rows], dtype=np.float64).tobytes()
                with con:
                    con.execute(
                        'INSERT OR REPLACE INTO results (key, made, upto, nrow, avgdl, nhit, pids, scores) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                        (keys[w], time.time(), upto, nrow, avgdl, nhit, '\n'.join(r[0] for r in rows), scores),
                    )
                n += 1
            with con:  # words no longer asked for
                con.execute('DELETE FROM results WHERE made < ?', (time.time() - SEARCH_SHARED_TTL,))
            return n
        finally:
            con.close()

    def _search(self, words, limit):
        """search() without its cache, for the query's words (stopwords left out)"""
        terms = self._terms(words)
        run = self._run

        rows = run(' AND '.join(terms), limit)
        # the fallback ORs only the rarer words: bm25 costs time per matching paper, and "learning" alone
        # matches a third of them (0.3-2 s for a typo next to it). papers with a common word but not the
        # rare one weren't what was searched for anyway
        if len(terms) > 1 and len(rows) < SEARCH_MIN_ALL:
            rare = [
                t for t, w in zip(terms, words, strict=True) if self._docs(w, t.endswith('*')) <= SEARCH_OR_MAX_DOCS
            ]
        if len(terms) > 1 and len(rows) < SEARCH_MIN_ALL and rare:
            seen = {r[0] for r in rows}
            low = min((r[1] for r in rows), default=0.0)
            rest = [r for r in run(' OR '.join(rare), limit) if r[0] not in seen]
            # below every paper that has all the words
            rows += [(p, min(sc, low) - 1e-6 * (i + 1)) for i, (p, sc) in enumerate(rest)][: limit - len(rows)]
        return [r[0] for r in rows], [float(r[1]) for r in rows]

    def _vocab(self):
        self.con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.papers_vocab USING fts5vocab(main, papers_fts, row)")

    def terms(self, min_docs):
        """{word: number of papers} of the search index, for the words in at least min_docs (seconds)"""
        self._vocab()
        return dict(self.con.execute('SELECT term, doc FROM temp.papers_vocab WHERE doc >= ?', (min_docs,)))

    def _docs(self, word, prefix):
        """about how many papers have this word (with prefix, words starting with it; capped, it only
        decides whether a word is common)"""
        if not prefix:
            return self.term_docs(word)
        self._vocab()
        row = self.con.execute(
            'SELECT sum(doc) FROM (SELECT doc FROM temp.papers_vocab WHERE term >= ? AND term < ? LIMIT 500)',
            (word, word + '\uffff'),
        ).fetchone()
        return row[0] or 0

    def term_docs(self, word):
        """in how many papers this word is (a few ms)"""
        self._vocab()
        row = self.con.execute('SELECT doc FROM temp.papers_vocab WHERE term = ?', (word,)).fetchone()
        return row[0] if row else 0


def save_terms(terms):
    tmp = SEARCH_TERMS_FILE + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(terms, f, separators=(',', ':'))
    os.replace(tmp, SEARCH_TERMS_FILE)


def load_terms():
    """(the words saved by compute.py, the file's mtime), or (None, None) before its first run"""
    try:
        mtime = os.path.getmtime(SEARCH_TERMS_FILE)
        with open(SEARCH_TERMS_FILE) as f:
            return json.load(f), mtime
    except FileNotFoundError:
        return None, None


def get_papers_db(path=None):
    return PapersDB(path)


# -----------------------------------------------------------------------------
# users: accounts, tags, downvotes

USERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    name TEXT PRIMARY KEY,
    pw_hash TEXT,                  -- NULL for accounts from before passwords existed
    email TEXT NOT NULL DEFAULT '',
    last_active INTEGER NOT NULL DEFAULT 0,
    public INTEGER NOT NULL DEFAULT 0,  -- 1: anyone may view this user's tags read-only, without the password
    pending_email TEXT NOT NULL DEFAULT '',  -- entered, but the confirmation link not clicked yet
    email_confirmed REAL,  -- when the owner of `email` confirmed it (double opt-in): the consent record
    digest_days INTEGER NOT NULL DEFAULT 0,  -- the digest takes papers of the last this many days (0: DIGEST_DAYS)
    card_tab TEXT NOT NULL DEFAULT '',  -- what paper cards open on: '' (the AI summary) or 'abstract'
    digest_sent REAL NOT NULL DEFAULT 0  -- when the last scheduled digest mail went out to this user
) WITHOUT ROWID;
-- one row per (user, tag, paper): liked (neg = 0), downvoted (neg = 1) or seen without an
-- opinion (neg = 2, the digest's neutral button: not shown again, not used for training)
CREATE TABLE IF NOT EXISTS tags (
    user TEXT NOT NULL,
    tag TEXT NOT NULL,
    pid TEXT NOT NULL,
    neg INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user, tag, pid)
) WITHOUT ROWID;
-- papers fetched from arXiv on a user's request, for rate limiting
CREATE TABLE IF NOT EXISTS fetches (
    time REAL NOT NULL,
    user TEXT NOT NULL,
    pid TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS fetches_time ON fetches(time);
-- the latest digest per user (see aslite/digest.py), json sections of [pid, score]
CREATE TABLE IF NOT EXISTS digests (
    user TEXT PRIMARY KEY,
    time REAL NOT NULL,
    days INTEGER NOT NULL,
    sections TEXT NOT NULL
) WITHOUT ROWID;
-- every digest made, so the link in a mail opens the papers that mail had (digests holds the latest)
CREATE TABLE IF NOT EXISTS past_digests (
    user TEXT NOT NULL,
    time REAL NOT NULL,
    days INTEGER NOT NULL,
    sections TEXT NOT NULL,
    PRIMARY KEY (user, time)
) WITHOUT ROWID;
-- papers the user has read (the "read" box on a card), for the "To read" tab
CREATE TABLE IF NOT EXISTS reads (
    user TEXT NOT NULL,
    pid TEXT NOT NULL,
    time REAL NOT NULL,
    PRIMARY KEY (user, pid)
) WITHOUT ROWID;
-- the user's own notes on papers ("why I saved this", a summary), by them or their agents
CREATE TABLE IF NOT EXISTS notes (
    user TEXT NOT NULL,
    pid TEXT NOT NULL,
    text TEXT NOT NULL,
    time REAL NOT NULL,
    PRIMARY KEY (user, pid)
) WITHOUT ROWID;
-- access tokens for agents (/mcp, /api): only the sha256 of the token is stored
CREATE TABLE IF NOT EXISTS tokens (
    hash TEXT PRIMARY KEY,
    user TEXT NOT NULL,
    name TEXT NOT NULL,
    write INTEGER NOT NULL,  -- what it may change, see TOKEN_SCOPES: 0 nothing, 1 everything, 2 only agent: tags
    created REAL NOT NULL,
    last_used REAL NOT NULL DEFAULT 0,
    client TEXT NOT NULL DEFAULT ''  -- the OAuth client it was issued to ('': made by hand on /agents)
) WITHOUT ROWID;
-- apps that registered for OAuth (claude.ai's connectors, RFC 7591): anyone can register one,
-- it only gets to ask a logged-in user for access
CREATE TABLE IF NOT EXISTS oauth_clients (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    redirect_uris TEXT NOT NULL,  -- json list, matched exactly
    created REAL NOT NULL
) WITHOUT ROWID;
-- OAuth authorization codes: single use, minutes long, sha256 only
CREATE TABLE IF NOT EXISTS oauth_codes (
    hash TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    user TEXT NOT NULL,
    redirect_uri TEXT NOT NULL,
    challenge TEXT NOT NULL,  -- PKCE S256
    write INTEGER NOT NULL,  -- the scope granted, as in tokens
    expires REAL NOT NULL
) WITHOUT ROWID;
-- papers a user wants to read offline (the reading pack, static/app/offline.js): enrich_daemon.py
-- downloads their PDFs, /offline/pdf serves them to this user only. a row ends OFFLINE_KEEP_DAYS
-- after it was last asked for, and with it the file
CREATE TABLE IF NOT EXISTS offline_pdfs (
    user TEXT NOT NULL,
    pid TEXT NOT NULL,
    asked REAL NOT NULL,
    PRIMARY KEY (user, pid)
) WITHOUT ROWID;
-- those PDFs: ok (a file in PDFS_DIR) or why not: error (tried again), missing, toobig, blocked
CREATE TABLE IF NOT EXISTS pdfs (
    pid TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    time REAL NOT NULL,
    size INTEGER NOT NULL DEFAULT 0,
    tries INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;
-- papers per tag in the digest, where the user changed it (0 = leave the tag out)
CREATE TABLE IF NOT EXISTS digest_sizes (
    user TEXT NOT NULL,
    tag TEXT NOT NULL,
    n INTEGER NOT NULL,
    PRIMARY KEY (user, tag)
) WITHOUT ROWID;
-- what changed in the user's data, by them or their agents, for the /history page and undo:
-- changes is a json list of [table, key, row before, row after] (see HISTORY_TABLES)
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY,
    user TEXT NOT NULL,
    time REAL NOT NULL,
    actor TEXT NOT NULL,  -- '': the user on the site, else the name of the agent's access token
    kind TEXT NOT NULL,
    tag TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT '',
    changes TEXT NOT NULL,
    undone REAL  -- when it was undone
);
CREATE INDEX IF NOT EXISTS history_user ON history(user, id);
"""


_users_columns_done = set()


def users_db():
    con = connect(USERS_DB_FILE, USERS_SCHEMA)
    key = os.path.abspath(USERS_DB_FILE)
    if key not in _users_columns_done:
        # columns added after the table first shipped; CREATE TABLE IF NOT EXISTS won't add them
        added = {
            'users': {
                'public': 'INTEGER NOT NULL DEFAULT 0',
                'pending_email': "TEXT NOT NULL DEFAULT ''",
                'email_confirmed': 'REAL',
                'digest_days': 'INTEGER NOT NULL DEFAULT 0',
                'card_tab': "TEXT NOT NULL DEFAULT ''",
                'digest_sent': 'REAL NOT NULL DEFAULT 0',
            },
            'tokens': {'client': "TEXT NOT NULL DEFAULT ''"},
        }
        con.execute('BEGIN IMMEDIATE')  # two processes starting at once: one adds, the other sees it
        try:
            for table, new in added.items():
                cols = {r[1] for r in con.execute(f'PRAGMA table_info({table})')}
                for col, decl in new.items():
                    if col not in cols:
                        con.execute(f'ALTER TABLE {table} ADD COLUMN {col} {decl}')
            # digests from before past_digests existed: the latest one of each user is kept there too
            con.execute('INSERT OR IGNORE INTO past_digests SELECT user, time, days, sections FROM digests')
            con.execute('COMMIT')
        except BaseException:
            if con.in_transaction:
                con.execute('ROLLBACK')
            raise
        _users_columns_done.add(key)
    return con


def _run(sql, args=()):
    """one statement in its own transaction; returns the number of changed rows"""
    con = users_db()
    try:
        with con:
            return con.execute(sql, args).rowcount
    finally:
        con.close()


_reader = threading.local()


def _reader_con():
    """
    this thread's read-only connection to users.sqlite. opening one costs ~0.2 ms (the schema is read
    again), a query on an open one ~3 us, and a page made 5-6 of them. reads run in autocommit, so each
    sees the latest commit. opened again in a forked child, for another USERS_DB_FILE, or when the file
    was replaced (inode or ctime moved; a checkpoint moves ctime too, which only costs a reopen)
    """
    path = os.path.abspath(USERS_DB_FILE)

    def ident():
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (os.getpid(), path, st.st_dev, st.st_ino, st.st_ctime_ns)

    now, cached = ident(), getattr(_reader, 'con', None)
    if cached is not None and now is not None and cached[1] == now:
        return cached[2]
    if cached is not None and cached[0] == os.getpid():
        cached[2].close()  # never close one opened before a fork: it belongs to the parent
    _reader.con = None
    con = users_db()  # creates the file and its schema if needed
    con.execute('PRAGMA query_only = 1')
    _reader.con = (os.getpid(), ident(), con)
    return con


def _query(sql, args=()):
    """rows of a read of users.sqlite, on the thread's open connection"""
    return _reader_con().execute(sql, args).fetchall()


USER_KEYS = (
    'name',
    'pw_hash',
    'email',
    'last_active',
    'public',
    'pending_email',
    'email_confirmed',
    'digest_days',
    'card_tab',
)


def get_user(name):
    """{'name', 'pw_hash', 'email', ...} (see USER_KEYS) or None"""
    keys = USER_KEYS
    r = _query(f'SELECT {", ".join(keys)} FROM users WHERE name = ?', (name,))
    return dict(zip(keys, r[0], strict=True)) if r else None


def set_public(name, public):
    """whether others may view this user's tags read-only, without the password"""
    if _run('UPDATE users SET public = ? WHERE name = ? AND public != ?', (int(bool(public)), name, int(bool(public)))):
        log_event(name, 'public profile', 'Made the profile public' if public else 'Made the profile private')


DIGEST_DAYS = 7  # the digest's window where the user picked none; it is sent weekly either way
DIGEST_DAYS_MAX = 90


def get_digest_days(name):
    """how many days back the user's digest looks for papers"""
    r = _query('SELECT digest_days FROM users WHERE name = ?', (name,))
    return r[0][0] if r and r[0][0] else DIGEST_DAYS


def set_digest_days(name, days):
    days = min(DIGEST_DAYS_MAX, max(1, int(days)))
    _run('UPDATE users SET digest_days = ? WHERE name = ?', (0 if days == DIGEST_DAYS else days, name))


def get_digest_sent(name):
    """when the last scheduled digest mail went out to this user (0: never), so a rerun after a crash skips them"""
    r = _query('SELECT digest_sent FROM users WHERE name = ?', (name,))
    return r[0][0] if r else 0


def set_digest_sent(name, t):
    _run('UPDATE users SET digest_sent = ? WHERE name = ?', (t, name))


def set_card_tab(name, tab):
    """what the user's paper cards open on: 'summary' or 'abstract'"""
    _run('UPDATE users SET card_tab = ? WHERE name = ?', ('abstract' if tab == 'abstract' else '', name))


def set_password(name, pw_hash):
    _run(
        'INSERT INTO users (name, pw_hash) VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET pw_hash = excluded.pw_hash',
        (name, pw_hash),
    )


def request_email(name, email):
    """an address the user entered; it receives nothing but the confirmation mail until confirmed"""
    _run(
        'INSERT INTO users (name, pending_email) VALUES (?, ?) '
        'ON CONFLICT(name) DO UPDATE SET pending_email = excluded.pending_email',
        (name, email),
    )


def confirm_email(name, email):
    """the owner clicked the confirmation link: the address gets digests from now on"""
    ok = (
        _run(
            "UPDATE users SET email = ?, email_confirmed = ?, pending_email = '' WHERE name = ? AND pending_email = ?",
            (email, time.time(), name, email),
        )
        > 0
    )
    if ok:
        log_event(name, 'email', 'Confirmed an email address for the digest')
    return ok


def set_email(name, email):
    """only for removing an address ('', e.g. unsubscribe); new ones go through request_email"""
    assert email == '', 'new addresses must be confirmed first, see request_email'
    if _run(
        "UPDATE users SET email = '', email_confirmed = NULL, pending_email = '' WHERE name = ? AND email != ''",
        (name,),
    ):
        log_event(name, 'email', 'Removed the email address (no more digests)')
    _run("UPDATE users SET pending_email = '' WHERE name = ?", (name,))


def get_emails():
    """{user: email} for users with a confirmed address"""
    return dict(_query("SELECT name, email FROM users WHERE email != '' AND email_confirmed IS NOT NULL"))


def delete_user(name):
    """erases everything stored about a user (the GDPR's right to erasure)"""
    con = users_db()
    try:
        with con:
            for table, col in (
                ('tags', 'user'),
                ('digests', 'user'),
                ('past_digests', 'user'),
                ('digest_sizes', 'user'),
                ('fetches', 'user'),
                ('reads', 'user'),
                ('notes', 'user'),
                ('offline_pdfs', 'user'),
                ('tokens', 'user'),
                ('oauth_codes', 'user'),
                ('history', 'user'),
                ('users', 'name'),
            ):
                con.execute(f'DELETE FROM {table} WHERE {col} = ?', (name,))
    finally:
        con.close()
    delete_models(name)
    expire_pdfs()  # the PDFs only they had asked for


def export_user(name):
    """everything stored about a user, as plain data (the GDPR's right to data portability)"""
    u = get_user(name) or {}
    kinds = {LIKED: 'liked', DOWNVOTED: 'not for', SEEN: 'neutral'}
    tags = {}
    for tag, pid, neg in _query('SELECT tag, pid, neg FROM tags WHERE user = ? ORDER BY tag, pid', (name,)):
        tags.setdefault(tag, {}).setdefault(kinds[neg], []).append(pid)
    return {
        'username': name,
        'email': u.get('email', ''),
        'email_confirmed_at': u.get('email_confirmed'),
        'pending_email': u.get('pending_email', ''),
        'last_active': u.get('last_active'),
        'shares_tags_read_only': bool(u.get('public')),
        'digest_days': u.get('digest_days') or DIGEST_DAYS,
        'paper_cards_open_on': u.get('card_tab') or 'summary',
        'tags': tags,
        'notes': [
            {'pid': p, 'text': t, 'time': w}
            for p, t, w in _query('SELECT pid, text, time FROM notes WHERE user = ? ORDER BY time', (name,))
        ],
        'agent_tokens': [
            {'name': n, 'access': TOKEN_SCOPE_NAMES.get(w, 'read'), 'created': c, 'last_used': u or None}
            for n, w, c, u in _query('SELECT name, write, created, last_used FROM tokens WHERE user = ?', (name,))
        ],
        'read': [
            {'pid': p, 'time': t}
            for p, t in _query('SELECT pid, time FROM reads WHERE user = ? ORDER BY time', (name,))
        ],
        'latest_digest': get_digest(name),
        'latest_digest_mailed_at': get_digest_sent(name) or None,
        'papers_to_read_offline': [
            {'pid': p, 'time': t}
            for p, t in _query('SELECT pid, asked FROM offline_pdfs WHERE user = ? ORDER BY asked', (name,))
        ],
        'digest_papers_per_tag': get_digest_sizes(name),
        'history': [
            {'time': e['time'], 'by': e['actor'] or 'you', 'what': describe(e), 'changes': e['changes']}
            for e in get_history(name, limit=100000)
        ],
        'arxiv_fetches_last_two_days': [
            {'time': t, 'pid': p} for t, p in _query('SELECT time, pid FROM fetches WHERE user = ?', (name,))
        ],
        'note': 'the password is stored only as a salted hash, which is not included',
    }


# -----------------------------------------------------------------------------
# reading offline: PDFs users asked for (offline_pdfs), fetched by enrich_daemon.py into PDFS_DIR

OFFLINE_KEEP_DAYS = 7  # a PDF is kept this long after it was last asked for: the device has it by then
PDF_TRIES = 3  # a PDF whose download failed is tried this often...
PDF_RETRY = 3600  # ...this many seconds apart


def _pdf_file(pid):
    return os.path.join(PDFS_DIR, pid.replace('/', '_') + '.pdf')  # old ids: cs/0701001


def _keep_since(now=None):
    return (now or time.time()) - OFFLINE_KEEP_DAYS * 86400


def ask_pdfs(user, pids, now=None):
    """the user wants these papers' PDFs on their device: asked again, a request starts its days anew"""
    now = now or time.time()
    con = users_db()
    try:
        with con:
            con.executemany(
                'INSERT INTO offline_pdfs (user, pid, asked) VALUES (?, ?, ?) ON CONFLICT DO UPDATE SET asked = excluded.asked',
                [(user, p, now) for p in pids],
            )
    finally:
        con.close()


def set_pdfs(user, pids, now=None):
    """the PDFs this user wants on their device now, all of them: requests for other papers (read,
    out of the digest, a section unticked) end here, and their files go with the next expire_pdfs"""
    pids = list(pids)
    con = users_db()
    try:
        with con:
            q = ','.join('?' * len(pids))
            con.execute(f'DELETE FROM offline_pdfs WHERE user = ? AND pid NOT IN ({q})', (user, *pids))
        ask_pdfs(user, pids, now)
    finally:
        con.close()


def offline_pdfs(user, now=None):
    """{pid: when asked} of the PDFs this user asked for that are still kept"""
    return dict(_query('SELECT pid, asked FROM offline_pdfs WHERE user = ? AND asked > ?', (user, _keep_since(now))))


def pdf_states(pids):
    """{pid: (status, size, tries)} of the PDFs that were tried; the others are still waiting"""
    pids = list(pids)
    out = {}
    for i in range(0, len(pids), 500):
        chunk = pids[i : i + 500]
        q = ','.join('?' * len(chunk))
        for pid, st, size, tries in _query(f'SELECT pid, status, size, tries FROM pdfs WHERE pid IN ({q})', chunk):
            out[pid] = (st, size, tries)
    return out


def pdfs_wanted(now=None):
    """the PDFs to download, the longest waiting first: asked, never tried, or failed and due again"""
    now = now or time.time()
    rows = _query(
        """SELECT o.pid FROM offline_pdfs o LEFT JOIN pdfs p ON p.pid = o.pid
           WHERE o.asked > ? AND (p.pid IS NULL OR (p.status = 'error' AND p.tries < ? AND p.time < ?))
           GROUP BY o.pid ORDER BY min(o.asked)""",
        (_keep_since(now), PDF_TRIES, now - PDF_RETRY),
    )
    return [r[0] for r in rows]


def save_pdf(pid, data):
    """a downloaded PDF, written atomically"""
    os.makedirs(PDFS_DIR, exist_ok=True)
    path = _pdf_file(pid)
    with open(path + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(path + '.tmp', path)
    _run(
        "INSERT INTO pdfs (pid, status, time, size, tries) VALUES (?, 'ok', ?, ?, 1) "
        "ON CONFLICT DO UPDATE SET status = 'ok', time = excluded.time, size = excluded.size, tries = tries + 1",
        (pid, time.time(), len(data)),
    )


def pdf_failed(pid, status='error'):
    """why a PDF couldn't be had: error (tried again, PDF_TRIES times), missing, toobig, blocked"""
    _run(
        'INSERT INTO pdfs (pid, status, time, tries) VALUES (?, ?, ?, 1) '
        'ON CONFLICT DO UPDATE SET status = excluded.status, time = excluded.time, tries = tries + 1',
        (pid, status, time.time()),
    )


def offline_pids(now=None):
    """the papers someone wants to read offline (requests still in force)"""
    return {r[0] for r in _query('SELECT DISTINCT pid FROM offline_pdfs WHERE asked > ?', (_keep_since(now),))}


def kept_pdf(pid):
    """the bytes of a PDF downloaded for reading offline, else None: enrich_daemon.py reads it
    instead of downloading it again (never served from here, see pdf_file)"""
    try:
        with open(_pdf_file(pid), 'rb') as f:
            return f.read()
    except OSError:
        return None


def pdf_file(pid, user, now=None):
    """the path of a downloaded PDF this user asked for (and only they), else None"""
    if not _query('SELECT 1 FROM offline_pdfs WHERE user = ? AND pid = ? AND asked > ?', (user, pid, _keep_since(now))):
        return None
    path = _pdf_file(pid)
    return path if os.path.isfile(path) else None


def expire_pdfs(now=None):
    """forgets requests older than OFFLINE_KEEP_DAYS and deletes the PDFs nobody wants any more"""
    _run('DELETE FROM offline_pdfs WHERE asked <= ?', (_keep_since(now),))
    gone = [r[0] for r in _query('SELECT pid FROM pdfs WHERE pid NOT IN (SELECT pid FROM offline_pdfs)')]
    for pid in gone:
        try:
            os.remove(_pdf_file(pid))
        except FileNotFoundError:
            pass
        _run('DELETE FROM pdfs WHERE pid = ?', (pid,))
    return len(gone)


def count_users(active_since):
    """(accounts, of them active since then) for /stats"""
    return tuple(_query('SELECT count(*), count(CASE WHEN last_active >= ? THEN 1 END) FROM users', (active_since,))[0])


def touch_user(name, every=300):
    """records activity; writes at most once per `every` seconds per user"""
    now = int(time.time())
    _run('UPDATE users SET last_active = ? WHERE name = ? AND last_active < ?', (now, name, now - every))


LIKED, DOWNVOTED, SEEN = 0, 1, 2


def get_tags(user, neg=False):
    """{tag: set(pids)} of the user's likes (downvotes with neg=True, neutral ones with neg=SEEN)"""
    out = {}
    for tag, pid in _query('SELECT tag, pid FROM tags WHERE user = ? AND neg = ?', (user, int(neg))):
        out.setdefault(tag, set()).add(pid)
    return out


def get_all_tags(neg=False):
    """{user: {tag: set(pids)}} for everyone"""
    out = {}
    for user, tag, pid in _query('SELECT user, tag, pid FROM tags WHERE neg = ?', (int(neg),)):
        out.setdefault(user, {}).setdefault(tag, set()).add(pid)
    return out


def tag_paper(user, pid, tag, neg=False):
    """likes (downvotes, marks as seen) pid for tag, replacing whichever of those it was"""
    with action(user, 'vote', tag):
        _touch('tags', (user, tag, pid))
        _run(
            'INSERT INTO tags (user, tag, pid, neg) VALUES (?, ?, ?, ?) ON CONFLICT DO UPDATE SET neg = excluded.neg',
            (user, tag, pid, int(neg)),
        )


def move_paper(old, new):
    """
    everything users have on paper old (saves, downvotes, read marks, notes) goes to paper new,
    the same paper on arXiv (aslite/refs.merge_twins); what they already have on new stays
    """
    con = users_db()
    try:
        with con:
            for table, cols in (
                ('tags', 'user, tag, pid, neg'),
                ('reads', 'user, pid, time'),
                ('notes', 'user, pid, text, time'),
            ):
                sel = cols.replace('pid', '?')
                con.execute(
                    f'INSERT OR IGNORE INTO {table} ({cols}) SELECT {sel} FROM {table} WHERE pid = ?', (new, old)
                )
                con.execute(f'DELETE FROM {table} WHERE pid = ?', (old,))
    finally:
        con.close()


def untag_paper(user, pid, tag, neg=False):
    """
    removes a like (or downvote); returns whether there was one. removing a tag's last saved
    paper deletes the tag, with its downvotes and settings (delete_tag): an emptied tag is gone,
    instead of lingering in the tag pickers on downvotes alone
    """
    with action(user, 'vote', tag):
        _touch('tags', (user, tag, pid))
        removed = (
            _run('DELETE FROM tags WHERE user = ? AND tag = ? AND pid = ? AND neg = ?', (user, tag, pid, int(neg))) > 0
        )
        if (
            removed
            and not neg
            and not _query('SELECT 1 FROM tags WHERE user = ? AND tag = ? AND neg = 0 LIMIT 1', (user, tag))
        ):
            delete_tag(user, tag)
    return removed


def delete_tag(user, tag):
    """removes a tag with all its likes and downvotes; returns whether it existed"""
    with action(user, 'delete tag', tag):
        _touch('digest_sizes', (user, tag))
        for pid, neg in _query('SELECT pid, neg FROM tags WHERE user = ? AND tag = ?', (user, tag)):
            _touch('tags', (user, tag, pid), neg)
        _run('DELETE FROM digest_sizes WHERE user = ? AND tag = ?', (user, tag))
        existed = _run('DELETE FROM tags WHERE user = ? AND tag = ?', (user, tag)) > 0
    delete_models(user, tag)
    return existed


def get_reads(user):
    """the papers the user marked as read"""
    return {r[0] for r in _query('SELECT pid FROM reads WHERE user = ?', (user,))}


def set_read(user, pid, read=True):
    with action(user, 'read'):
        _touch('reads', (user, pid))
        if read:
            _run('INSERT OR IGNORE INTO reads (user, pid, time) VALUES (?, ?, ?)', (user, pid, time.time()))
        else:
            _run('DELETE FROM reads WHERE user = ? AND pid = ?', (user, pid))


NOTE_MAX = 5000


def get_notes(user, pids=None):
    """{pid: note} of the user (of these papers)"""
    if pids is None:
        return dict(_query('SELECT pid, text FROM notes WHERE user = ?', (user,)))
    pids, out = list(pids), {}
    for i in range(0, len(pids), 500):
        chunk = pids[i : i + 500]
        q = f"SELECT pid, text FROM notes WHERE user = ? AND pid IN ({','.join('?' * len(chunk))})"
        out.update(_query(q, (user, *chunk)))
    return out


def notes_by_time(user):
    """[(pid, text, time)] of the user's notes, the latest written first"""
    return _query('SELECT pid, text, time FROM notes WHERE user = ? ORDER BY time DESC', (user,))


def set_note(user, pid, text):
    """the user's note on a paper; empty deletes it"""
    text = (text or '').strip()[:NOTE_MAX]
    with action(user, 'note'):
        _touch('notes', (user, pid))
        if text:
            _run(
                'INSERT INTO notes (user, pid, text, time) VALUES (?, ?, ?, ?) '
                'ON CONFLICT DO UPDATE SET text = excluded.text, time = excluded.time',
                (user, pid, text, time.time()),
            )
        else:
            _run('DELETE FROM notes WHERE user = ? AND pid = ?', (user, pid))


# -----------------------------------------------------------------------------
# history: what changed in a user's data, by them on the site or by one of their agents, each
# entry undoable (the /history page). every write to tags, reads, notes and digest_sizes goes
# through _touch, which takes the row as it was; the entry stores each row before and after, so
# undoing puts back the rows before, as long as nothing changed them since

HISTORY_DAYS = 90  # entries older than this are deleted
HISTORY_TABLES = {  # table: (key columns, value columns)
    'tags': (('user', 'tag', 'pid'), ('neg',)),
    'reads': (('user', 'pid'), ('time',)),
    'notes': (('user', 'pid'), ('text', 'time')),
    'digest_sizes': (('user', 'tag'), ('n',)),
}
# who makes the changes of this request: '' the user on the site (or a script), else the name of
# the agent's access token (serve.py sets it per request)
_actor = contextvars.ContextVar('history_actor', default='')
_group = contextvars.ContextVar('history_group', default=None)


def set_actor(name):
    _actor.set(name or '')


def _row(con, table, key):
    """a row's values (one value alone, several as a list), None if there is none"""
    keys, vals = HISTORY_TABLES[table]
    r = con.execute(
        f'SELECT {", ".join(vals)} FROM {table} WHERE {" AND ".join(k + " = ?" for k in keys)}', key
    ).fetchone()
    if r is None:
        return None
    return r[0] if len(vals) == 1 else list(r)


def _put_row(con, table, key, value):
    keys, vals = HISTORY_TABLES[table]
    if value is None:
        con.execute(f'DELETE FROM {table} WHERE {" AND ".join(k + " = ?" for k in keys)}', key)
    else:
        value = value if isinstance(value, list) else [value]
        cols = keys + vals
        con.execute(
            f'INSERT OR REPLACE INTO {table} ({", ".join(cols)}) VALUES ({", ".join("?" * len(cols))})',
            (*key, *value),
        )


def _touch(table, key, before=...):
    """a row about to change: its value now goes into the open action (before, if known already)"""
    grp = _group.get()
    if grp is None or (table, key) in grp['rows']:
        return
    if before is ...:
        con = users_db()
        try:
            before = _row(con, table, key)
        finally:
            con.close()
    grp['rows'][(table, key)] = before


@contextmanager
def action(user, kind, tag='', detail=''):
    """
    the changes made inside become one entry of the user's history, undone together (an import, a
    copied tag). writes outside of one are an entry each; an action inside another joins it
    """
    if _group.get() is not None:
        yield
        return
    grp = {'rows': {}}
    token = _group.set(grp)
    try:
        yield
    finally:
        _group.reset(token)
        _record(user, kind, tag, detail, grp['rows'])


def _record(user, kind, tag, detail, rows):
    con = users_db()
    try:
        changes = []
        for (table, key), before in rows.items():
            after = _row(con, table, key)
            if after != before:
                changes.append([table, list(key), before, after])
        if not changes and not detail:
            return None
        now = time.time()
        with con:
            hid = con.execute(
                'INSERT INTO history (user, time, actor, kind, tag, detail, changes) VALUES (?, ?, ?, ?, ?, ?, ?)',
                (user, now, _actor.get(), kind, tag, detail, json.dumps(changes, ensure_ascii=False)),
            ).lastrowid
            if hid % 100 == 0:  # now and then is enough
                con.execute('DELETE FROM history WHERE time < ?', (now - HISTORY_DAYS * 86400,))
        return hid
    finally:
        con.close()


def log_event(user, kind, detail=''):
    """an account change that isn't undone from the history (public profile, email, access tokens)"""
    _record(user, kind, '', detail or kind, {})


def get_history(user, before=None, limit=50):
    """[{id, time, actor, kind, tag, detail, changes, undone}] of the user, newest first, older than id before"""
    q = 'SELECT id, time, actor, kind, tag, detail, changes, undone FROM history WHERE user = ?'
    args = [user]
    if before:
        q += ' AND id < ?'
        args.append(int(before))
    rows = _query(q + ' ORDER BY id DESC LIMIT ?', (*args, limit))
    keys = ('id', 'time', 'actor', 'kind', 'tag', 'detail', 'changes', 'undone')
    out = [dict(zip(keys, r, strict=True)) for r in rows]
    for e in out:
        e['changes'] = json.loads(e['changes'])
    return out


def undo(user, hid):
    """
    puts back what entry hid of the user changed, as one new entry (which can be undone in turn);
    rows changed again since are left alone. returns {restored, skipped, tags} or None if no such entry
    """
    r = _query('SELECT changes, tag FROM history WHERE id = ? AND user = ?', (int(hid), user))
    if not r:
        return None
    changes, tag = json.loads(r[0][0]), r[0][1]
    restored, skipped, tags = 0, 0, set()
    with action(user, 'undo', tag):
        con = users_db()
        try:
            with con:
                for table, key, before, after in changes:
                    key = tuple(key)
                    now = _row(con, table, key)
                    if now != after:
                        skipped += 1
                        continue
                    _touch(table, key, now)
                    _put_row(con, table, key, before)
                    restored += 1
                    if table in ('tags', 'digest_sizes'):
                        tags.add(key[1])
                con.execute('UPDATE history SET undone = ? WHERE id = ?', (time.time(), int(hid)))
        finally:
            con.close()
    for t in tags:
        delete_models(user, t)  # (models are keyed by their training set anyway; this frees the space)
    return {'restored': restored, 'skipped': skipped, 'tags': sorted(tags)}


def _n(k):
    return f'{k} paper' if k == 1 else f'{k} papers'


# how a change of a tags row reads, by its value after (or before, when the row is gone)
_TAG_SET = {0: 'saved {n} to {tag}', 1: "rated {n} “doesn't fit” for {tag}", 2: 'rated {n} “unsure” for {tag}'}
_TAG_GONE = {
    0: 'removed {n} from {tag}',
    1: "took back “doesn't fit” on {n} for {tag}",
    2: 'took back “unsure” on {n} for {tag}',
}


def describe(e):
    """what a history entry did, in words: 'Saved 2 papers to cv; marked 1 paper read'"""
    if not e['changes']:
        return e['detail'] or e['kind']
    if e['kind'] == 'delete tag':
        gone = [c[2] for c in e['changes'] if c[0] == 'tags' and c[3] is None]
        nots = gone.count(1)
        extra = f", {nots} rated “doesn't fit”" if nots else ''
        return f"Deleted the tag {e['tag']} ({_n(gone.count(0))} saved{extra})"
    groups = {}  # (words, tag): papers, in the order they came

    def add(what, tag=''):
        groups[(what, tag)] = groups.get((what, tag), 0) + 1

    for table, key, before, after in e['changes']:
        if table == 'tags':
            add(_TAG_SET[after] if after is not None else _TAG_GONE[before], key[1])
        elif table == 'reads':
            add('marked {n} read' if after is not None else 'marked {n} unread')
        elif table == 'notes':
            add(
                'wrote a note on {n}'
                if before is None
                else 'deleted the note on {n}'
                if after is None
                else 'edited the note on {n}'
            )
        elif table == 'digest_sizes':
            add(
                f'set the digest size of {{tag}} to {after}' if after is not None else 'reset the digest size of {tag}',
                key[1],
            )
    text = '; '.join(w.format(n=_n(k), tag=t) for (w, t), k in groups.items())
    text = text[:1].upper() + text[1:]
    return 'Undo: ' + text if e['kind'] == 'undo' else text


def history_pids(e, limit=5):
    """the papers an entry changed, the first few"""
    out = []
    for table, key, _, _ in e['changes']:
        if table != 'digest_sizes' and key[-1] not in out:
            out.append(key[-1])
    return out[:limit], max(0, len(out) - limit)


TOKEN_PREFIX = 'asr_'
# what a token may change: read (nothing), agent (only tags named AGENT_TAG_PREFIX..., so the
# user's own tags stay theirs), write (everything an agent tool can change). stored as 0/2/1
TOKEN_SCOPES = {'read': 0, 'write': 1, 'agent': 2}
TOKEN_SCOPE_NAMES = {v: k for k, v in TOKEN_SCOPES.items()}
AGENT_TAG_PREFIX = 'agent:'
TOKENS_MAX = 20  # per user


def _token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def create_token(user, name, scope='read', client=''):
    """
    a new access token for an agent; only its hash is kept, so this is the one time it is seen.
    client: the OAuth client it is for, whose earlier tokens for this user it replaces
    """
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    con = users_db()
    try:
        with con:
            if client:
                con.execute('DELETE FROM tokens WHERE user = ? AND client = ?', (user, client))
            con.execute(
                'INSERT INTO tokens (hash, user, name, write, created, client) VALUES (?, ?, ?, ?, ?, ?)',
                (_token_hash(token), user, name, TOKEN_SCOPES[scope], time.time(), client),
            )
    finally:
        con.close()
    log_event(user, 'token', f'Made the access token "{name}" ({TOKEN_SCOPE_LABELS.get(scope, scope)})')
    return token


TOKEN_SCOPE_LABELS = {'read': 'read only', 'agent': 'its own agent: tags', 'write': 'everything'}


OAUTH_CODE_SECONDS = 600  # time to copy it to another machine, too


def register_client(name, redirect_uris):
    """a new OAuth client (RFC 7591 dynamic registration); returns its id"""
    cid = secrets.token_urlsafe(16)
    now = time.time()
    con = users_db()
    try:
        with con:
            # registrations that never led to a token are forgotten after a month
            con.execute(
                'DELETE FROM oauth_clients WHERE created < ? AND id NOT IN (SELECT client FROM tokens)',
                (now - 30 * 86400,),
            )
            con.execute(
                'INSERT INTO oauth_clients (id, name, redirect_uris, created) VALUES (?, ?, ?, ?)',
                (cid, name, json.dumps(redirect_uris), now),
            )
    finally:
        con.close()
    return cid


def get_client(cid):
    """{'id', 'name', 'redirect_uris'} or None"""
    r = _query('SELECT id, name, redirect_uris FROM oauth_clients WHERE id = ?', (cid,))
    return {'id': r[0][0], 'name': r[0][1], 'redirect_uris': json.loads(r[0][2])} if r else None


def put_code(code, client_id, user, redirect_uri, challenge, scope):
    now = time.time()
    con = users_db()
    try:
        with con:
            con.execute('DELETE FROM oauth_codes WHERE expires < ?', (now,))
            con.execute(
                'INSERT INTO oauth_codes (hash, client_id, user, redirect_uri, challenge, write, expires) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    _token_hash(code),
                    client_id,
                    user,
                    redirect_uri,
                    challenge,
                    TOKEN_SCOPES[scope],
                    now + OAUTH_CODE_SECONDS,
                ),
            )
    finally:
        con.close()


def take_code(code):
    """the code's grant {client_id, user, redirect_uri, challenge, write}, used up: a second try finds nothing"""
    con = users_db()
    try:
        with con:
            r = con.execute(
                'DELETE FROM oauth_codes WHERE hash = ? AND expires >= ? '
                'RETURNING client_id, user, redirect_uri, challenge, write',
                (_token_hash(code), time.time()),
            ).fetchone()
    finally:
        con.close()
    keys = ('client_id', 'user', 'redirect_uri', 'challenge', 'scope')
    if not r:
        return None
    out = dict(zip(keys, r, strict=True))
    out['scope'] = TOKEN_SCOPE_NAMES.get(out['scope'], 'read')
    return out


def list_tokens(user):
    """[{id, name, scope, created, last_used}], newest first; id is the hash (not the token)"""
    rows = _query(
        'SELECT hash, name, write, created, last_used FROM tokens WHERE user = ? ORDER BY created DESC', (user,)
    )
    out = [dict(zip(('id', 'name', 'scope', 'created', 'last_used'), r, strict=True)) for r in rows]
    for t in out:
        t['scope'] = TOKEN_SCOPE_NAMES.get(t['scope'], 'read')
    return out


def revoke_token(user, token_id):
    r = _query('SELECT name FROM tokens WHERE user = ? AND hash = ?', (user, token_id))
    if not r or not _run('DELETE FROM tokens WHERE user = ? AND hash = ?', (user, token_id)):
        return False
    log_event(user, 'token', f'Revoked the access token "{r[0][0]}"')
    return True


def check_token(token, touch_every=300):
    """(user, scope: read | agent | write, its name) of a valid token, else None"""
    if not token.startswith(TOKEN_PREFIX):
        return None
    h = _token_hash(token)
    r = _query('SELECT user, write, last_used, name FROM tokens WHERE hash = ?', (h,))
    if not r:
        return None
    user, write, last, name = r[0]
    now = time.time()
    if now - last > touch_every:
        _run('UPDATE tokens SET last_used = ? WHERE hash = ?', (now, h))
    return user, TOKEN_SCOPE_NAMES.get(write, 'read'), name


def get_digest_sizes(user):
    """{tag: papers in the digest} for the tags where the user changed it from the default"""
    return dict(_query('SELECT tag, n FROM digest_sizes WHERE user = ?', (user,)))


def set_digest_size(user, tag, n):
    """n papers of this tag in the digest, None for the default"""
    with action(user, 'digest size', tag):
        _touch('digest_sizes', (user, tag))
        if n is None:
            _run('DELETE FROM digest_sizes WHERE user = ? AND tag = ?', (user, tag))
        else:
            _run('INSERT OR REPLACE INTO digest_sizes (user, tag, n) VALUES (?, ?, ?)', (user, tag, n))


def save_digest(user, sections, days):
    """stores the user's new digest (the latest, and kept with the earlier ones); returns its time"""
    t = time.time()
    row = (user, t, days, json.dumps(sections))
    con = users_db()
    try:
        with con:
            con.execute('INSERT OR REPLACE INTO digests (user, time, days, sections) VALUES (?, ?, ?, ?)', row)
            con.execute('INSERT OR REPLACE INTO past_digests (user, time, days, sections) VALUES (?, ?, ?, ?)', row)
    finally:
        con.close()
    return t


def get_digest(user, at=None):
    """
    {'time', 'days', 'sections'} of the user's latest digest, or None; at: the one made in that second
    (int(time), what a mail's link names), None if there is none
    """
    if at is None:
        r = _query('SELECT time, days, sections FROM digests WHERE user = ?', (user,))
    else:
        r = _query(
            'SELECT time, days, sections FROM past_digests WHERE user = ? AND time >= ? AND time < ? ORDER BY time',
            (user, at, at + 1),
        )
    return {'time': r[0][0], 'days': r[0][1], 'sections': json.loads(r[0][2])} if r else None


def log_fetch(user, pid):
    _run('INSERT INTO fetches (time, user, pid) VALUES (?, ?, ?)', (time.time(), user, pid))


def backup_users(dest=None):
    """
    one consistent copy of users.sqlite (accounts, tags, votes: the only data that can't
    be rebuilt), replaced atomically each time. also drops fetch log rows older than the
    day the rate limits look at, the one table that would otherwise keep growing
    """
    _run('DELETE FROM fetches WHERE time < ?', (time.time() - 2 * 86400,))
    dest = dest or os.path.join(DATA_DIR, 'backups', 'users.sqlite')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    snapshot(USERS_DB_FILE, dest + '.tmp')
    os.replace(dest + '.tmp', dest)
    return dest


def count_fetches(since, user=None):
    if user is None:
        return _query('SELECT count(*) FROM fetches WHERE time > ?', (since,))[0][0]
    return _query('SELECT count(*) FROM fetches WHERE time > ? AND user = ?', (since, user))[0][0]


ARXIV_LOCK_FILE = os.path.join(DATA_DIR, 'arxiv.lock')
HEAVY_LOCK_FILE = os.path.join(DATA_DIR, 'heavy.lock')  # compute.py vs embed_daemon.py
# set by serve.py when users added papers; the docker updater then recomputes features
COMPUTE_FLAG_FILE = os.path.join(DATA_DIR, 'compute_requested')


@contextmanager
def arxiv_slot(pause=3.5):
    """
    waits for our turn to call the arXiv API: at most one call per `pause` seconds across
    all processes on this machine (web workers, scripts), as arXiv asks
    """
    with host_slot('arxiv', pause):
        yield


@contextmanager
def host_slot(name, pause):
    """
    the same for any site we fetch papers from (aslite/sources.py), each with its own lock:
    at most one request per `pause` seconds to it across all processes
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    path = ARXIV_LOCK_FILE if name == 'arxiv' else os.path.join(DATA_DIR, f'{name}.lock')
    with open(path, 'a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            last = float(f.read() or 0)
            time.sleep(max(0.0, last + pause - time.time()))
            yield
        finally:
            f.seek(0)
            f.truncate()
            f.write(str(time.time()))
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)


# OpenReview: openreview_agent.py (its own container, the only one with the login) fetches into
# data/openreview; the rest of the site only reads there and leaves the ids it wants
OPENREVIEW_ALIVE = 600  # s: the agent touches data/openreview/alive every few seconds while it runs


def openreview_store():
    import openreview_agent  # its schema: the agent itself has nothing but the standard library

    return openreview_agent.connect(_or_dir())


def _or_dir():
    return os.path.join(DATA_DIR, 'openreview')


def openreview_alive():
    try:
        return time.time() - os.path.getmtime(os.path.join(_or_dir(), 'alive')) < OPENREVIEW_ALIVE
    except OSError:
        return False


def _want(con, fid, pdf):
    with con:
        con.execute(
            'INSERT INTO wanted VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET pdf = max(pdf, excluded.pdf)',
            (fid, int(pdf), time.time()),
        )


def openreview_note(fid):
    """the public note of a forum id the agent fetched ({} if there is none, or it isn't public), or None:
    asked for, the agent fetches it within a minute"""
    con = openreview_store()
    try:
        row = con.execute('SELECT json FROM notes WHERE id = ?', (fid,)).fetchone()
        if row is None:
            _want(con, fid, False)
            return None
        return json.loads(row[0]) if row[0] else {}
    finally:
        con.close()


def openreview_marks(marks=None):
    """how far openreview_ingest.py got ({'notes': fetch time, 'papers': paper time}); with marks, sets them"""
    path = os.path.join(DATA_DIR, 'openreview_ingested.json')
    if marks is not None:
        with open(path, 'w') as f:
            json.dump(marks, f)
        return marks
    try:
        with open(path) as f:
            return dict({'notes': 0.0, 'papers': 0.0}, **json.load(f))
    except (OSError, ValueError):
        return {'notes': 0.0, 'papers': 0.0}


def openreview_pdf(fid):
    """the PDF of a forum id if the agent has it, else None (and it is asked for)"""
    path = os.path.join(_or_dir(), 'pdfs', fid + '.pdf')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return f.read()
    con = openreview_store()
    try:
        _want(con, fid, True)
    finally:
        con.close()
    return None


def hold_heavy_lock():
    """
    for compute.py: waits until no embed_daemon.py session runs, and keeps it from starting one
    until this process exits, so the two (~2 GB of RAM each) never run at the same time
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    f = open(HEAVY_LOCK_FILE, 'a')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("waiting for the embedding session to finish (at most a few minutes)...", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
    return f  # the lock lasts as long as the file stays open, so until exit


@contextmanager
def heavy_slot():
    """for embed_daemon.py: yields False (do nothing) while compute.py runs, else True"""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(HEAVY_LOCK_FILE, 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


LAST_DIGEST_FILE = os.path.join(DATA_DIR, 'last_digest')


def get_last_digest():
    """unix time of the last scheduled digest send, or None before the first (send_emails.py)"""
    try:
        with open(LAST_DIGEST_FILE) as f:
            return float(f.read().strip())
    except (FileNotFoundError, ValueError):
        return None


def set_last_digest(t):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = LAST_DIGEST_FILE + '.tmp'
    with open(tmp, 'w') as f:
        f.write(str(t))
    os.replace(tmp, LAST_DIGEST_FILE)  # atomic: a crash can't leave an empty file behind


def request_compute():
    with open(COMPUTE_FLAG_FILE, 'w') as f:
        f.write(str(time.time()))


def get_secret_key():
    """
    the key that signs session cookies: $SECRET_KEY, else secret_key.txt in the repo root
    (the original location), else DATA_DIR/secret_key.txt, generated on first use so
    it survives restarts and container rebuilds along with the rest of the data
    """
    if os.environ.get('SECRET_KEY'):
        return os.environ['SECRET_KEY']
    for path in ('secret_key.txt', os.path.join(DATA_DIR, 'secret_key.txt')):
        if os.path.isfile(path):
            return open(path).read().strip()
    os.makedirs(DATA_DIR, exist_ok=True)
    key = secrets.token_urlsafe(32)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:  # another worker process just created it
        time.sleep(0.5)
        return open(path).read().strip()
    with os.fdopen(fd, 'w') as f:
        f.write(key)
    return key


# -----------------------------------------------------------------------------
# embedding cache

# a rowid table on 8 KB pages: a 768-dim float16 vector is 1.5 KB, which a WITHOUT ROWID table
# (the first version) pushes onto its own overflow page, 4.7 KB per row on disk; this way
# it's 1.7 KB (measured on 50k EmbeddingGemma vectors), and reading them all is faster too
EMBEDDINGS_PAGE_SIZE = 8192
EMBEDDINGS_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL,
    pid TEXT NOT NULL,
    vec BLOB NOT NULL,  -- float16
    PRIMARY KEY (model, pid)
);
"""


def _compact_embeddings(con):
    """one-time rebuild of a cache made with the first, WITHOUT ROWID layout (~2.8x smaller)"""
    sql = con.execute("SELECT sql FROM sqlite_master WHERE name = 'embeddings'").fetchone()
    if not sql or 'WITHOUT ROWID' not in sql[0].upper():
        return
    print("rebuilding the embedding cache in its smaller layout (once, may take a minute)...")
    with con:
        con.execute(
            "CREATE TABLE embeddings_new (model TEXT NOT NULL, pid TEXT NOT NULL, vec BLOB NOT NULL, "
            "PRIMARY KEY (model, pid))"
        )
        con.execute("INSERT INTO embeddings_new SELECT model, pid, vec FROM embeddings")
        con.execute("DROP TABLE embeddings")
        con.execute("ALTER TABLE embeddings_new RENAME TO embeddings")
    # the page size can only change outside WAL mode, through a VACUUM
    con.execute('PRAGMA journal_mode = DELETE')
    con.execute(f'PRAGMA page_size = {EMBEDDINGS_PAGE_SIZE}')
    con.execute('VACUUM')
    con.execute('PRAGMA journal_mode = WAL')


class EmbeddingCache:
    """pid -> float16 vector for one model string"""

    def __init__(self, model, path=None):
        self.model = model
        self.con = connect(path or EMBEDDINGS_DB_FILE, EMBEDDINGS_SCHEMA, page_size=EMBEDDINGS_PAGE_SIZE)
        _compact_embeddings(self.con)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.con.close()

    def pids(self):
        return {r[0] for r in self.con.execute('SELECT pid FROM embeddings WHERE model = ?', (self.model,))}

    def put(self, pids, x):
        with self.con:
            self.con.executemany(
                'INSERT OR REPLACE INTO embeddings (model, pid, vec) VALUES (?, ?, ?)',
                ((self.model, p, np.asarray(v, dtype=np.float16).tobytes()) for p, v in zip(pids, x, strict=True)),
            )

    def vectors(self, pids):
        """float32 rows of pids that are cached, in the order given (missing ones are skipped)"""
        out = []
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            q = f"SELECT pid, vec FROM embeddings WHERE model = ? AND pid IN ({','.join('?' * len(chunk))})"
            got = dict(self.con.execute(q, (self.model, *chunk)))
            out += [np.frombuffer(got[p], dtype=np.float16) for p in chunk if p in got]
        return np.array(out, dtype=np.float32)

    def matrix(self, pids, partial=False, transform=None, chunk=20000):
        """
        float32 matrix with the rows of pids, which must all be cached; with partial, also
        returns which are (the others stay zero), and (None, mask) if none is. transform maps
        a block of rows to their final form (e.g. PCA) while they stream in, so the full-size
        matrix never exists (at 657k papers x 768 dims that alone is 2 GB)
        """
        transform = transform or (lambda v: v)
        ix = {p: i for i, p in enumerate(pids)}
        x, have = None, np.zeros(len(pids), dtype=bool)
        rows, buf = [], []

        def flush():
            nonlocal x
            out = transform(np.array(buf, dtype=np.float32))
            if x is None:
                x = np.zeros((len(pids), out.shape[1]), dtype=np.float32)
            x[rows] = out
            rows.clear()
            buf.clear()

        for pid, vec in self.con.execute('SELECT pid, vec FROM embeddings WHERE model = ?', (self.model,)):
            i = ix.get(pid)
            if i is None:
                continue
            rows.append(i)
            buf.append(np.frombuffer(vec, dtype=np.float16))
            have[i] = True
            if len(buf) >= chunk:
                flush()
        if buf:
            flush()
        if partial:
            return x, have
        if not have.all():
            raise KeyError(f"{int((~have).sum())} papers have no cached {self.model} embedding")
        return x

    def merge(self, path):
        """
        adds the embeddings of another embeddings.sqlite (e.g. computed on a GPU machine) that
        this cache doesn't have yet, for every model; returns how many. existing ones are kept
        """
        self.con.execute('ATTACH DATABASE ? AS other', (path,))
        try:
            with self.con:
                return self.con.execute(
                    'INSERT OR IGNORE INTO embeddings (model, pid, vec) SELECT model, pid, vec FROM other.embeddings'
                ).rowcount
        finally:
            self.con.execute('DETACH DATABASE other')


# -----------------------------------------------------------------------------
# features: what compute.py writes for ranking
#
# every write goes to a new directory features/<version>/; features/current is a symlink
# to the newest one and is swapped atomically, so readers never see half a write. the
# arrays are memory-mapped: all processes share them through the page cache, and a
# process that is still using an old version keeps its mapping after it is deleted.

_ARRAYS = ('x_data', 'x_indices', 'x_indptr', 'x_emb', 'emb_mask', 'x_time', 'x_coarse', 'coarse_proj', 'coarse_scale')


def features_exist(path=None):
    path = path or FEATURES_DIR
    if path.endswith('.p'):
        return os.path.isfile(path)
    return os.path.exists(os.path.join(path, 'current'))


def save_features(features):
    os.makedirs(FEATURES_DIR, exist_ok=True)
    version = str(time.time_ns())
    d = os.path.join(FEATURES_DIR, version)
    os.makedirs(d)
    x = features['x'].tocsr()
    arrays = {'x_data': x.data, 'x_indices': x.indices, 'x_indptr': x.indptr}
    if features.get('x_emb') is not None:
        arrays['x_emb'] = np.ascontiguousarray(features['x_emb'], dtype=np.float32)
    if features.get('emb_mask') is not None:
        arrays['emb_mask'] = np.ascontiguousarray(features['emb_mask'], dtype=bool)
    if features.get('x_time') is not None:  # the time of the paper version each row was made from (compute.py)
        arrays['x_time'] = np.ascontiguousarray(features['x_time'], dtype=np.float64)
    if features.get('x_emb') is not None:
        # the embeddings shrunk to a few dimensions, for the rough first pass of a ranking (rank.coarse_index)
        from aslite.rank import coarse_index

        arrays['coarse_proj'], arrays['x_coarse'], arrays['coarse_scale'] = coarse_index(
            features['x_emb'], features.get('emb_mask')
        )
    for k, v in arrays.items():
        np.save(os.path.join(d, k + '.npy'), v)
    # (keys with _ are what load_features adds)
    meta = {
        k: v
        for k, v in features.items()
        if k not in ('x', 'x_emb', 'emb_mask', 'x_time', 'x_coarse', 'coarse_proj', 'coarse_scale', 'ptoi')
        and not k.startswith('_')
    }
    meta['x_shape'] = x.shape
    with open(os.path.join(d, 'meta.p'), 'wb') as f:
        pickle.dump(meta, f, -1)
    link = os.path.join(FEATURES_DIR, 'current')
    tmp = link + '.tmp'
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(version, tmp)
    os.replace(tmp, link)
    for old in os.listdir(FEATURES_DIR):
        if old not in (version, 'current') and old.isdigit():
            shutil.rmtree(os.path.join(FEATURES_DIR, old), ignore_errors=True)


def _load(d):
    with open(os.path.join(d, 'meta.p'), 'rb') as f:
        features = pickle.load(f)
    a = {}
    for k in _ARRAYS:
        p = os.path.join(d, k + '.npy')
        if os.path.isfile(p):
            a[k] = np.load(p, mmap_mode='r')
    shape = features.pop('x_shape')
    features['x'] = sp.csr_matrix((a['x_data'], a['x_indices'], a['x_indptr']), shape=shape, copy=False)
    features['x_emb'] = a.get('x_emb')
    features['emb_mask'] = a.get('emb_mask')  # None: every paper has an embedding
    features['x_time'] = a.get('x_time')  # None: made before rows were reused (compute.py)
    # None: made before the rough pass (rankings then score every paper); an index from before it was int8 is left out
    coarse = a.get('x_coarse')
    features['x_coarse'] = coarse if coarse is not None and coarse.dtype == np.int8 else None
    features['coarse_proj'] = a.get('coarse_proj')
    features['coarse_scale'] = a.get('coarse_scale')
    return features


_features_cache = {}
_features_lock = threading.Lock()


def features_version():
    """changes whenever load_features() would return a different features dict"""
    entry = _features_cache.get('entry')
    return entry[0] if entry else None


def load_features(path=None):
    """
    the features dict: pids, x (sparse tfidf), vocab, idf, and x_emb / emb_model with
    embeddings, plus ptoi (pid -> row). cached per process until compute.py writes a new
    version. path can also be an old-style features .p pickle (e.g. for eval.py)
    """
    path = path or FEATURES_DIR
    if path.endswith('.p'):
        key = (path, os.path.getmtime(path))
    else:
        key = (path, os.path.realpath(os.path.join(path, 'current')))
    cached = _features_cache.get('entry')
    if cached and cached[0] == key:
        return cached[1]
    # a new version takes seconds to load: while one thread loads it, the others keep
    # answering from the old one instead of queueing behind the lock
    stale = cached[1] if cached and cached[0][0] == path else None
    if not _features_lock.acquire(blocking=stale is None):
        return stale
    try:
        cached = _features_cache.get('entry')
        if not (cached and cached[0] == key):
            if path.endswith('.p'):
                with open(path, 'rb') as f:
                    features = pickle.load(f)
            else:
                features = _load(key[1])
            features['ptoi'] = {p: i for i, p in enumerate(features['pids'])}
            features['_version'] = str(key[1])  # what a model trained on these is valid for
            _features_cache['entry'] = cached = (key, features)  # one swap, never half updated
        return cached[1]
    finally:
        _features_lock.release()


# -----------------------------------------------------------------------------
# trained ranking models (see aslite/rank.py fit), cached across requests and web workers

MODELS_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    user TEXT NOT NULL,
    tags TEXT NOT NULL,       -- what it ranks by: a tag, several (a,b) or 'all'
    variant TEXT NOT NULL,    -- feats|model|C
    fp TEXT NOT NULL,         -- rank.fingerprint() of the exact papers it was trained on
    version TEXT NOT NULL,    -- the features version it was trained on
    used REAL NOT NULL,
    meta TEXT NOT NULL,       -- the model dict without its arrays, as json
    arrays BLOB NOT NULL,     -- its arrays, as an .npz
    PRIMARY KEY (user, tags, variant, fp, version)
);
"""
MODELS_PER_SLOT = 3  # older training sets of the same user, tags and variant get dropped


def _models_db():
    return connect(MODELS_DB_FILE, MODELS_SCHEMA)


def has_model(user, tags, variant, fp, version):
    """whether get_model would find it, without reading it"""
    con = _models_db()
    try:
        q = 'SELECT 1 FROM models WHERE user=? AND tags=? AND variant=? AND fp=? AND version=?'
        return con.execute(q, (user, tags, variant, fp, version)).fetchone() is not None
    finally:
        con.close()


def get_model(user, tags, variant, fp, version):
    """
    the model trained on exactly fp with features version, or None. the key names the
    training set, so a model can never stand in for another state of the user's tags
    """
    con = _models_db()
    try:
        key = (user, tags, variant, fp, version)
        row = con.execute(
            'SELECT meta, arrays, used FROM models WHERE user=? AND tags=? AND variant=? AND fp=? AND version=?', key
        ).fetchone()
        if row is None:
            return None
        now = time.time()
        if now - row[2] > 3600:  # for pruning; at most one write an hour per model
            with con:
                con.execute(
                    'UPDATE models SET used=? WHERE user=? AND tags=? AND variant=? AND fp=? AND version=?',
                    (now, *key),
                )
    finally:
        con.close()
    m = json.loads(row[0])
    with np.load(io.BytesIO(row[1]), allow_pickle=False) as a:
        for i, part in enumerate(m['parts']):
            part['coef'] = a[f'coef{i}']
        for k in ('top', 'quantiles'):
            if k in a:
                m[k] = a[k]
    return m


def put_model(user, tags, variant, fp, version, m):
    """
    stores a model. the same key always holds the same model (training is deterministic),
    so two workers storing it at once is harmless. keeps the newest MODELS_PER_SLOT per
    user, tags and variant, and drops models of other features versions an hour after their use
    """
    arrays = {f'coef{i}': p['coef'] for i, p in enumerate(m['parts'])}
    arrays.update({k: m[k] for k in ('top', 'quantiles') if k in m})
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    meta = {k: v for k, v in m.items() if k not in ('top', 'quantiles')}
    meta['parts'] = [{k: v for k, v in p.items() if k != 'coef'} for p in m['parts']]
    now = time.time()
    con = _models_db()
    try:
        with con:
            con.execute(
                'INSERT OR REPLACE INTO models VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                (user, tags, variant, fp, version, now, json.dumps(meta), buf.getvalue()),
            )
            con.execute(
                'DELETE FROM models WHERE user=? AND tags=? AND variant=? AND rowid NOT IN '
                '(SELECT rowid FROM models WHERE user=? AND tags=? AND variant=? ORDER BY used DESC LIMIT ?)',
                (user, tags, variant, user, tags, variant, MODELS_PER_SLOT),
            )
            con.execute('DELETE FROM models WHERE version != ? AND used < ?', (version, now - 3600))
    finally:
        con.close()


def delete_models(user, tag=None):
    """erases the user's models (derived from their tags), or those that a tag went into"""
    if not os.path.exists(MODELS_DB_FILE):
        return
    con = _models_db()
    try:
        with con:
            if tag is None:
                con.execute('DELETE FROM models WHERE user=?', (user,))
            else:
                for (tags,) in con.execute('SELECT DISTINCT tags FROM models WHERE user=?', (user,)).fetchall():
                    if tags == 'all' or tag in tags.split(','):
                        con.execute('DELETE FROM models WHERE user=? AND tags=?', (user, tags))
    finally:
        con.close()


# -----------------------------------------------------------------------------
# metrics.sqlite: how long pages and background jobs take, for /stats. no user, ip or query,
# only the kind of page; a week is kept. safe to delete

METRICS_SCHEMA = """
CREATE TABLE IF NOT EXISTS timings (
    t REAL NOT NULL,          -- the minute these requests were counted in (one row per worker)
    name TEXT NOT NULL,       -- the kind of page, see aslite/metrics.py
    n INTEGER NOT NULL,
    total REAL NOT NULL,      -- seconds, summed
    hist TEXT NOT NULL        -- json {bucket: count}, see metrics.BUCKET
);
CREATE INDEX IF NOT EXISTS timings_t ON timings(t);
CREATE TABLE IF NOT EXISTS jobs (
    t REAL NOT NULL,          -- when it finished
    name TEXT NOT NULL,       -- compute, embed, arxiv
    seconds REAL NOT NULL,
    info TEXT NOT NULL        -- json: papers, peak memory, ...
);
CREATE INDEX IF NOT EXISTS jobs_t ON jobs(t);
"""
METRICS_KEEP = 7 * 86400


def _metrics_db():
    return connect(METRICS_DB_FILE, METRICS_SCHEMA)


def put_timings(rows):
    """rows: (minute, name, n, total seconds, {bucket: count})"""
    con = _metrics_db()
    try:
        with con:
            con.executemany(
                'INSERT INTO timings (t, name, n, total, hist) VALUES (?, ?, ?, ?, ?)',
                ((t, name, n, total, json.dumps(hist)) for t, name, n, total, hist in rows),
            )
            con.execute('DELETE FROM timings WHERE t < ?', (time.time() - METRICS_KEEP,))
    finally:
        con.close()


def get_timings(since):
    con = _metrics_db()
    try:
        q = 'SELECT t, name, n, total, hist FROM timings WHERE t >= ?'
        return [(t, name, n, total, json.loads(h)) for t, name, n, total, h in con.execute(q, (since,))]
    finally:
        con.close()


def put_job(name, seconds, **info):
    """a background job finished (compute.py, an embedding session, the arXiv fetch). never raises"""
    try:
        con = _metrics_db()
        try:
            with con:
                con.execute(
                    'INSERT INTO jobs (t, name, seconds, info) VALUES (?, ?, ?, ?)',
                    (time.time(), name, seconds, json.dumps(info)),
                )
                con.execute('DELETE FROM jobs WHERE t < ?', (time.time() - METRICS_KEEP,))
        finally:
            con.close()
    except Exception as e:  # only statistics
        print("recording job %s failed: %s" % (name, e))


def get_jobs(since):
    """[(finished, name, seconds, info)], oldest first"""
    con = _metrics_db()
    try:
        q = 'SELECT t, name, seconds, info FROM jobs WHERE t >= ? ORDER BY t'
        return [(t, name, sec, json.loads(i)) for t, name, sec, i in con.execute(q, (since,))]
    finally:
        con.close()


# -----------------------------------------------------------------------------
# refs.sqlite: the references of papers (aslite/refs.py, enrich_daemon.py), and the titles of
# every arXiv paper to match them by (import_snapshot.py --titles). no user data in it

SUMMARY_KEYS = ('problem', 'approach', 'result', 'caveat')
REFS_SCHEMA = """
CREATE TABLE IF NOT EXISTS refs (
    citing TEXT NOT NULL,     -- the paper whose bibliography this is
    pos INTEGER NOT NULL,     -- its place in that bibliography
    cited TEXT,               -- the arXiv id it points to, NULL if none was found
    title TEXT NOT NULL,      -- its title as the bibliography gives it (best guess)
    doi TEXT,
    raw TEXT NOT NULL,        -- the whole reference, to match it again later
    PRIMARY KEY (citing, pos)
);
CREATE INDEX IF NOT EXISTS refs_cited ON refs(cited);
CREATE TABLE IF NOT EXISTS fetched (
    pid TEXT PRIMARY KEY,     -- a paper enrich_daemon.py has processed
    status TEXT NOT NULL,     -- ok (done, whatever it found) | error (tried again later)
    t REAL NOT NULL,          -- when it was last tried
    tries INTEGER NOT NULL,
    n INTEGER NOT NULL,       -- references found
    refs_from TEXT NOT NULL DEFAULT '',  -- html | pdf | '' (none could be read)
    figure INTEGER NOT NULL DEFAULT 0,   -- thumbnails made (only for open licenses)
    page INTEGER NOT NULL DEFAULT 0,
    license TEXT NOT NULL DEFAULT ''     -- thumbs.license_code(): what the thumbnails may be shown under
);
CREATE TABLE IF NOT EXISTS licenses (
    id TEXT PRIMARY KEY,      -- an arXiv paper of our categories (import_snapshot.py --titles)
    license TEXT NOT NULL     -- thumbs.license_code()
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS titles (
    h INTEGER PRIMARY KEY,    -- refs.title_hash() of a normalized title
    id TEXT NOT NULL          -- the arXiv paper with that title (the oldest, if several)
);
CREATE TABLE IF NOT EXISTS requested (
    pid TEXT PRIMARY KEY,     -- a paper someone asked to analyze on the citation graph (not who)
    t REAL NOT NULL           -- when: enrich_daemon.py takes them first, oldest first
);
CREATE TABLE IF NOT EXISTS summaries (
    pid TEXT PRIMARY KEY,     -- a paper enrich_daemon.py summarized (aslite/summary.py)
    status TEXT NOT NULL,     -- ok | pending (being made) | error (tried again later)
    t REAL NOT NULL,          -- when it was last tried
    tries INTEGER NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',  -- what the model read: html | pdf | abstract
    problem TEXT NOT NULL DEFAULT '',
    approach TEXT NOT NULL DEFAULT '',
    result TEXT NOT NULL DEFAULT '',
    caveat TEXT NOT NULL DEFAULT ''
);
-- summaries_since counts the day's summaries on every /summaries request: without it, a scan of every summary
CREATE INDEX IF NOT EXISTS summaries_t ON summaries(t);
CREATE TABLE IF NOT EXISTS reviews (
    pid TEXT PRIMARY KEY,     -- a paper found on OpenReview (openreview_ingest.py)
    t REAL NOT NULL,          -- when
    data TEXT NOT NULL        -- JSON list of its submissions there, newest first (sources.OpenReview.review)
);
-- the title of every OpenReview submission read (openreview_ingest.py), for papers that come here later
CREATE TABLE IF NOT EXISTS review_titles (
    h INTEGER NOT NULL,       -- refs.title_hash of its title
    id TEXT NOT NULL,         -- its forum id
    PRIMARY KEY (h, id)
);
"""


_refs_migrated = set()


class RefsDB:
    def __init__(self, path=None):
        path = path or REFS_DB_FILE
        self.con = connect(path, REFS_SCHEMA)
        key = os.path.abspath(path)
        if key not in _refs_migrated:
            self._migrate()
            _refs_migrated.add(key)

    def _migrate(self):
        """
        refs.sqlite from before the thumbnails (refs_daemon.py, statuses ok/missing, no
        refs_from/figure/page/license): its fetched table is replaced, so those papers are
        processed again and get thumbnails and the PDF fallback. their references and the
        titles table stay. under the write lock, so the updater and web workers can't both do it
        """
        if 'license' in {r[1] for r in self.con.execute('PRAGMA table_info(fetched)')}:
            return
        self.con.execute('BEGIN IMMEDIATE')
        try:
            if 'license' not in {r[1] for r in self.con.execute('PRAGMA table_info(fetched)')}:
                self.con.execute('DROP TABLE fetched')
                for stmt in REFS_SCHEMA.split(';'):  # creates it anew (the others exist)
                    if stmt.strip():
                        self.con.execute(stmt)
            self.con.execute('COMMIT')
        except BaseException:
            if self.con.in_transaction:
                self.con.execute('ROLLBACK')
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.con.close()

    def lookup_title(self, h):
        row = self.con.execute('SELECT id FROM titles WHERE h = ?', (h,)).fetchone()
        return row[0] if row else None

    def put_titles(self, pairs):
        """(title hash, arXiv id) pairs; the first id stored for a title stays"""
        with self.con:
            self.con.executemany('INSERT OR IGNORE INTO titles (h, id) VALUES (?, ?)', pairs)

    def n_titles(self):
        return self.con.execute('SELECT count(*) FROM titles').fetchone()[0]

    def put_licenses(self, pairs):
        """(arXiv id, license code) pairs"""
        with self.con:
            self.con.executemany('INSERT OR REPLACE INTO licenses (id, license) VALUES (?, ?)', pairs)

    def license_of(self, pid):
        """the license code of a paper, or None if it isn't known (not in the snapshot)"""
        row = self.con.execute('SELECT license FROM licenses WHERE id = ?', (pid,)).fetchone()
        return row[0] if row else None

    def thumb_license(self, pid):
        """the license code the paper's thumbnails were made under, '' if none"""
        row = self.con.execute('SELECT license FROM fetched WHERE pid = ?', (pid,)).fetchone()
        return row[0] if row else ''

    def put_refs(self, citing, status, rows=(), refs_from='', figure=False, page=False, license=''):
        """
        what processing citing found: rows are its references (pos, cited, title, doi, raw);
        status 'error' keeps whatever an earlier run stored and counts a try
        """
        with self.con:
            if status == 'ok':
                self.con.execute('DELETE FROM refs WHERE citing = ?', (citing,))
                self.con.executemany(
                    'INSERT INTO refs (citing, pos, cited, title, doi, raw) VALUES (?, ?, ?, ?, ?, ?)',
                    ((citing, *r) for r in rows),
                )
            self.con.execute(
                'INSERT INTO fetched (pid, status, t, tries, n, refs_from, figure, page, license) '
                'VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?) ON CONFLICT(pid) DO UPDATE SET status = excluded.status, '
                't = excluded.t, tries = fetched.tries + 1, n = excluded.n, refs_from = excluded.refs_from, '
                'figure = excluded.figure, page = excluded.page, license = excluded.license',
                (citing, status, time.time(), len(rows), refs_from, int(figure), int(page), license),
            )

    def put_summary(self, pid, status, model='', source='', fields=None):
        """a paper's summary (fields: problem, approach, result, caveat); 'error' keeps an earlier one and counts a try"""
        f = fields or {}
        with self.con:
            if status == 'ok':
                self.con.execute(
                    'INSERT OR REPLACE INTO summaries (pid, status, t, tries, model, source, problem, approach, result,'
                    " caveat) VALUES (?, 'ok', ?, 1, ?, ?, ?, ?, ?, ?)",
                    (pid, time.time(), model, source, *(f.get(k, '') for k in SUMMARY_KEYS)),
                )
            else:
                self.con.execute(
                    "INSERT INTO summaries (pid, status, t, tries) VALUES (?, 'error', ?, 1) ON CONFLICT(pid) DO UPDATE"
                    " SET t = excluded.t, tries = tries + 1, status = CASE status WHEN 'ok' THEN 'ok' ELSE 'error' END",
                    (pid, time.time()),
                )

    def claim_summaries(self, pids, stale=600, retry=86400, max_tries=3):
        """
        the papers of pids this process should summarize now, marked 'pending' so other workers
        leave them: those without a summary, a pending one older than stale seconds (its worker
        died), or a failed one older than retry, at most max_tries times
        """
        now, out = time.time(), []
        with self.con:
            self.con.execute('BEGIN IMMEDIATE')
            for pid in dict.fromkeys(pids):
                row = self.con.execute('SELECT status, t, tries FROM summaries WHERE pid = ?', (pid,)).fetchone()
                if row is None:
                    self.con.execute(
                        "INSERT INTO summaries (pid, status, t, tries) VALUES (?, 'pending', ?, 0)", (pid, now)
                    )
                elif (row[0] == 'pending' and now - row[1] > stale) or (
                    row[0] == 'error' and row[2] < max_tries and now - row[1] > retry
                ):
                    self.con.execute("UPDATE summaries SET status = 'pending', t = ? WHERE pid = ?", (now, pid))
                else:
                    continue
                out.append(pid)
        return out

    def summaries_of(self, pids):
        """{pid: {problem, approach, result, caveat, model, source, status, tries}} of the known ones"""
        out = {}
        pids = list(dict.fromkeys(pids))
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            q = (
                'SELECT pid, problem, approach, result, caveat, model, source, status, tries FROM summaries'
                f' WHERE pid IN ({",".join("?" * len(chunk))})'
            )
            for row in self.con.execute(q, chunk):
                out[row[0]] = dict(zip((*SUMMARY_KEYS, 'model', 'source', 'status', 'tries'), row[1:], strict=True))
        return out

    def put_reviews(self, found):
        """{pid: [submissions]} found on OpenReview: each replaces the one with its id, the others stay
        (a paper's other venues), newest first; a paper with nothing found is marked checked"""
        now = time.time()
        with self.con:
            have = self.reviews_of(found)
            for pid, subs in found.items():
                ids = {s['id'] for s in subs}
                keep = [s for s in (have.get(pid) or {}).get('matches', []) if s['id'] not in ids]
                merged = sorted(keep + list(subs), key=lambda s: -s.get('t', 0))
                self.con.execute(
                    'INSERT OR REPLACE INTO reviews (pid, t, data) VALUES (?, ?, ?)', (pid, now, json.dumps(merged))
                )

    def put_review_titles(self, pairs):
        """(title hash, forum id) of OpenReview submissions"""
        with self.con:
            self.con.executemany('INSERT OR IGNORE INTO review_titles (h, id) VALUES (?, ?)', pairs)

    def review_ids(self, h):
        """the forum ids of the OpenReview submissions with this title hash"""
        return [r[0] for r in self.con.execute('SELECT id FROM review_titles WHERE h = ?', (h,))]

    def reviews_of(self, pids):
        """{pid: {'t': when checked, 'matches': [...]}} of the papers that were checked on OpenReview"""
        out = {}
        pids = list(pids)
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            q = 'SELECT pid, t, data FROM reviews WHERE pid IN (%s)' % ','.join('?' * len(chunk))
            for pid, t, data in self.con.execute(q, chunk):
                out[pid] = {'t': t, 'matches': json.loads(data)}
        return out

    def summary_of(self, pid):
        """{problem, approach, result, caveat, model, source} of a paper, or None"""
        s = self.summaries_of([pid]).get(pid)
        return {k: s[k] for k in (*SUMMARY_KEYS, 'model', 'source')} if s and s['status'] == 'ok' else None

    def summarized(self):
        """{pid: (status, last try, tries, source)} of the summaries"""
        return {
            p: (s, t, n, src)
            for p, s, t, n, src in self.con.execute('SELECT pid, status, t, tries, source FROM summaries')
        }

    def summaries_since(self, t):
        """how many summaries were asked for since t (made, failed or being made), for the daily cap"""
        return self.con.execute('SELECT count(*) FROM summaries WHERE t > ?', (t,)).fetchone()[0]

    def fetched(self):
        """{pid: (status, last try, tries)}"""
        return {p: (s, t, n) for p, s, t, n in self.con.execute('SELECT pid, status, t, tries FROM fetched')}

    def without_big_thumbs(self):
        """the papers with thumbnails from before there were big ones (for the enlarged view)"""
        rows = self.con.execute("SELECT pid, figure, page FROM fetched WHERE status = 'ok' AND (figure OR page)")
        return {
            p
            for p, figure, page in rows
            if any(
                made and not os.path.isfile(_thumb_file(p, k, True)) for k, made in (('figure', figure), ('page', page))
            )
        }

    def unmatched(self):
        """[(citing, pos, title, raw)] of the references no paper was found for"""
        return self.con.execute('SELECT citing, pos, title, raw FROM refs WHERE cited IS NULL').fetchall()

    def move_paper(self, old, new):
        """references to paper old now point to new (its twin on arXiv); old's own entries go"""
        with self.con:
            self.con.execute('UPDATE refs SET cited = ? WHERE cited = ?', (new, old))
            for table, col in (('refs', 'citing'), ('fetched', 'pid'), ('requested', 'pid'), ('summaries', 'pid')):
                self.con.execute(f'DELETE FROM {table} WHERE {col} = ?', (old,))
        old_reviews = self.reviews_of([old]).get(old)
        if old_reviews:  # where it stands on OpenReview: the twin's now
            self.put_reviews({new: old_reviews['matches']})
            with self.con:
                self.con.execute('DELETE FROM reviews WHERE pid = ?', (old,))

    def set_cited(self, rows):
        """(cited, citing, pos) for references matched later"""
        with self.con:
            self.con.executemany('UPDATE refs SET cited = ? WHERE citing = ? AND pos = ?', rows)

    def cited_by(self, pids):
        """{cited arXiv id: set of the pids citing it}, and the papers among pids whose references are known"""
        pids = list(pids)
        cited, known = {}, set()
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            marks = ','.join('?' * len(chunk))
            q = f"SELECT pid FROM fetched WHERE status = 'ok' AND refs_from != '' AND pid IN ({marks})"
            known |= {r[0] for r in self.con.execute(q, chunk)}
            q = f'SELECT cited, citing FROM refs WHERE cited IS NOT NULL AND citing IN ({marks})'
            for c, p in self.con.execute(q, chunk):
                cited.setdefault(c, set()).add(p)
        return cited, known

    def cited_counts(self, pids):
        """
        {pid: how many papers whose references we read cite it}: every bibliography the site has
        (digests of all users, saved papers, the graph page's), so a paper's own isn't counted
        """
        pids = list(dict.fromkeys(pids))
        out = dict.fromkeys(pids, 0)
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            q = (
                'SELECT cited, count(DISTINCT citing) FROM refs WHERE cited IN '
                f"({','.join('?' * len(chunk))}) AND citing != cited GROUP BY cited"
            )
            out.update(self.con.execute(q, chunk))
        return out

    def references_of(self, pid):
        """(status, where from, [(pos, cited arXiv id or None, title, doi, raw)]) of one paper's
        bibliography; status None if enrich_daemon.py hasn't processed it"""
        r = self.con.execute('SELECT status, refs_from FROM fetched WHERE pid = ?', (pid,)).fetchone()
        rows = self.con.execute('SELECT pos, cited, title, doi, raw FROM refs WHERE citing = ? ORDER BY pos', (pid,))
        return (r[0] if r else None), (r[1] if r else ''), rows.fetchall()

    def citing(self, pid):
        """the processed papers whose references include this arXiv id"""
        return [r[0] for r in self.con.execute('SELECT DISTINCT citing FROM refs WHERE cited = ?', (pid,))]

    def links_of(self, pids):
        """[(citing, cited)] of every known citation from or to one of pids (a tag's graph)"""
        pids, out = list(dict.fromkeys(pids)), set()
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            marks = ','.join('?' * len(chunk))
            for col in ('citing', 'cited'):
                q = f'SELECT DISTINCT citing, cited FROM refs WHERE {col} IN ({marks}) AND cited IS NOT NULL AND citing != cited'
                out.update(self.con.execute(q, chunk))
        return sorted(out)

    def edges_among(self, pids):
        """[(citing, cited)] between papers of pids, from the references known so far"""
        pids = list(dict.fromkeys(pids))[:2000]
        if not pids:
            return []
        marks = ','.join('?' * len(pids))
        q = f'SELECT DISTINCT citing, cited FROM refs WHERE citing IN ({marks}) AND cited IN ({marks}) AND citing != cited'
        return self.con.execute(q, pids + pids).fetchall()

    def status_of(self, pids):
        """{pid: (status, refs_from, tries, t)} of the papers enrich_daemon.py has tried"""
        out, pids = {}, list(dict.fromkeys(pids))
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            q = f'SELECT pid, status, refs_from, tries, t FROM fetched WHERE pid IN ({",".join("?" * len(chunk))})'
            out.update({r[0]: r[1:] for r in self.con.execute(q, chunk)})
        return out

    def request(self, pid):
        """asks enrich_daemon.py to analyze this paper next (the graph page's "analyze")"""
        with self.con:
            self.con.execute('INSERT OR IGNORE INTO requested (pid, t) VALUES (?, ?)', (pid, time.time()))

    def requested(self):
        """the papers asked for, oldest first"""
        return [r[0] for r in self.con.execute('SELECT pid FROM requested ORDER BY t')]

    def unrequest(self, pid):
        with self.con:
            self.con.execute('DELETE FROM requested WHERE pid = ?', (pid,))

    def n_processed(self):
        return self.con.execute("SELECT count(*) FROM fetched WHERE status = 'ok'").fetchone()[0]

    def titles_of_cited(self, cited):
        """{arXiv id: a title some bibliography gives it}, for cited papers that aren't in papers.sqlite"""
        cited = list(cited)
        out = {}
        for i in range(0, len(cited), 500):
            chunk = cited[i : i + 500]
            q = f"SELECT cited, title FROM refs WHERE title != '' AND cited IN ({','.join('?' * len(chunk))})"
            for c, t in self.con.execute(q, chunk):
                out.setdefault(c, t)
        return out

    def counts(self):
        """for /stats: papers done and failed, where their references came from, thumbnails made,
        and references stored and matched"""
        row = self.con.execute(
            "SELECT count(*) FILTER (WHERE status = 'ok'), count(*) FILTER (WHERE status = 'error'), "
            "count(*) FILTER (WHERE refs_from = 'html'), count(*) FILTER (WHERE refs_from = 'pdf'), "
            'coalesce(sum(figure), 0), coalesce(sum(page), 0) FROM fetched'
        ).fetchone()
        c = dict(zip(('done', 'error', 'html', 'pdf', 'figure', 'page'), row, strict=True))
        c['refs'], c['matched'] = self.con.execute('SELECT count(*), count(cited) FROM refs').fetchone()
        return c


def get_refs_db(path=None):
    return RefsDB(path)


def _thumb_file(pid, kind, big=False):
    big = '.big' if big else ''
    return os.path.join(THUMBS_DIR, f"{pid.replace('/', '_')}.{kind}{big}.jpg")  # old ids: cs/0701001


def save_thumb(pid, kind, data, big=False):
    """a thumbnail (JPEG bytes) of kind 'figure' or 'page', written atomically; big: the enlarged view's"""
    os.makedirs(THUMBS_DIR, exist_ok=True)
    path = _thumb_file(pid, kind, big)
    with open(path + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(path + '.tmp', path)


def thumb_file(pid, kinds, big=False):
    """
    (path, kind) of the first of these kinds this paper has a thumbnail of, else (None, None).
    big: the enlarged one, falling back to the card's (thumbnails made before there were big ones)
    """
    for kind in kinds:
        path = _thumb_file(pid, kind, True) if big else None
        if path is None or not os.path.isfile(path):
            path = _thumb_file(pid, kind)
        if os.path.isfile(path):
            return path, kind
    return None, None


def pending_digest_pids():
    """the papers in digests made since the last scheduled send, of users who get it by email: summarized first"""
    last, emails = get_last_digest() or 0, get_emails()
    out = set()
    for user, sections in _query('SELECT user, sections FROM digests WHERE time > ?', (last,)):
        if user in emails:
            for s in json.loads(sections):
                out.update(p[0] if isinstance(p, list) else p for p in s['papers'])
    return out


def all_digest_pids():
    """the papers in everyone's latest digest"""
    out = set()
    for (sections,) in _query('SELECT sections FROM digests'):
        for s in json.loads(sections):
            out.update(p[0] if isinstance(p, list) else p for p in s['papers'])
    return out
