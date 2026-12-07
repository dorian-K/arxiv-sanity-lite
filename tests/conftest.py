"""
Shared fixtures. Every script in this repo reads and writes data/ relative to the
current directory, so tests build a small synthetic corpus in a temp dir and chdir
into it instead of touching the real data/.
"""

import contextlib
import importlib
import io
import os
import random
import runpy
import shutil
import sys
import time

import pytest

# no background model training: tests call serve.prefit() when they want it
os.environ.setdefault('PREFIT', '0')

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# two clearly separable "fields" so ranking results are easy to check
TOPICS = {
    'vision': 'image pixel convolution segmentation detection camera depth optical'.split(),
    'language': 'token sentence grammar translation parsing lexicon dialogue syntax'.split(),
}


# one clock for the whole run, so every test's corpus is the same and compute.py runs once (_computed)
NOW = time.time()


def make_paper(i, topic, rng):
    words = rng.choices(TOPICS[topic], k=40)
    t = NOW - i * 3600
    return {
        '_id': f'2601.{i:05d}',
        '_idv': f'2601.{i:05d}v1',
        '_version': 1,
        '_time': t,
        '_time_str': time.strftime('%b %d %Y', time.localtime(t)),
        'title': f'{topic} paper {i} ' + ' '.join(words[:3]),
        'summary': ' '.join(words),
        'authors': [{'name': f'Author {i % 7}'}],
        'tags': [{'term': 'cs.CV' if topic == 'vision' else 'cs.CL'}],
    }


@pytest.fixture(autouse=True)
def no_arxiv_title_search(monkeypatch):
    """papers from other sites are looked up on arXiv by title (serve.fetch_missing): never over the network here"""
    from aslite import sources

    monkeypatch.setattr(sources.ARXIV, 'by_title', lambda title, same=None: None)


def write_corpus():
    """data/papers.sqlite in the current dir: 120 papers, every 6th about vision, the rest about language"""
    os.makedirs('data', exist_ok=True)
    from aslite.db import get_papers_db

    rng = random.Random(0)
    papers = {}
    with get_papers_db() as pdb:
        for i in range(120):
            p = make_paper(i, 'vision' if i % 6 == 0 else 'language', rng)
            papers[p['_id']] = p
        pdb.upsert(papers.values())
    return papers


@pytest.fixture(autouse=True, scope='session')
def no_network():
    """
    nothing here may reach a real site (one test read aclanthology.org's robots.txt for real). for the
    whole run, not per test: a background thread a test started (summaries) can outlive the test's
    monkeypatches and once reached OpenRouter with the real summary.ask, after the session had ended
    """
    import socket

    real = socket.create_connection

    def create_connection(address, *a, **k):
        if address[0] not in ('localhost', '127.0.0.1', '::1'):
            raise AssertionError(f'a test tried to connect to {address}')
        return real(address, *a, **k)

    socket.create_connection = create_connection
    yield
    # not put back: such a thread may still be running when the session ends (that is when it reached OpenRouter)


@pytest.fixture(autouse=True)
def no_pause_between_requests(monkeypatch):
    """the request slots (db.host_slot, arXiv's 3.5 s and up) still lock, but never wait: nothing here reaches a real site"""
    from aslite import db

    real = db.host_slot
    monkeypatch.setattr(db, 'host_slot', lambda name, pause: real(name, 0))


@pytest.fixture(autouse=True, scope='session')
def reused_url_builders():
    """
    the client fixture reloads serve.py for every test, and werkzeug compiles two url builders per
    route through ast and compile() each time (~40 ms of each reload). A builder depends only on the
    rule's parsed parts, its defaults and append_unknown (it gets the rule itself as its first
    argument), so the same rule takes the one compiled before
    """
    from werkzeug.routing.rules import Rule

    real = Rule._compile_builder
    made = {}

    def compile_builder(self, append_unknown=True):
        key = (self.rule, tuple(self._trace), repr(sorted((self.defaults or {}).items())), append_unknown)
        if key not in made:
            made[key] = real(self, append_unknown)
        return made[key]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Rule, '_compile_builder', compile_builder)
        yield


@pytest.fixture(autouse=True)
def cheap_password_hashes(monkeypatch):
    """scrypt (werkzeug's default) takes ~0.1 s per hash and login: one pbkdf2 round here, still a real salted hash"""
    from werkzeug import security

    real = security.generate_password_hash
    monkeypatch.setattr(
        security,
        'generate_password_hash',
        lambda password, method='pbkdf2:sha256:1', salt_length=16: real(password, method, salt_length),
    )
    serve = sys.modules.get('serve')
    if serve is not None:  # imported before (its own copy of the name); a reload takes the one above
        monkeypatch.setattr(serve, 'generate_password_hash', security.generate_password_hash)


def run_script(name, *args, env=None):
    """
    run a script of the repo as `python <name> <args>` would, but in this process (the imports of
    numpy/sklearn/... cost ~1 s per subprocess). Returns (exit code, stdout).
    """
    from aslite import db

    out = io.StringIO()
    code = 0
    locks = []  # compute.py's heavy lock lasts until its process exits: here, until the script ends

    def hold_heavy_lock():
        locks.append(real_lock())
        return locks[-1]

    real_lock = db.hold_heavy_lock
    with pytest.MonkeyPatch.context() as mp:
        for k, v in (env or {}).items():
            mp.setenv(k, v)
        mp.setattr(sys, 'argv', [name, *args])
        mp.setattr(db, 'hold_heavy_lock', hold_heavy_lock)
        try:
            with contextlib.redirect_stdout(out):
                runpy.run_path(os.path.join(REPO, name), run_name='__main__')
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        finally:
            for f in locks:
                f.close()
    return code, out.getvalue()


@pytest.fixture(scope='session')
def _corpus(tmp_path_factory):
    """the corpus written once (data/ and its papers); each test gets a copy of both"""
    d = tmp_path_factory.mktemp('corpus')
    old = os.getcwd()
    os.chdir(d)
    try:
        papers = write_corpus()
    finally:
        os.chdir(old)
    return d / 'data', papers


@pytest.fixture(scope='session')
def _computed(tmp_path_factory, _corpus):
    """the corpus plus one compute.py run over it, made once; each test that wants features gets a copy"""
    d = tmp_path_factory.mktemp('computed')
    shutil.copytree(_corpus[0], d / 'data')
    old = os.getcwd()
    os.chdir(d)
    try:
        code, out = run_script('compute.py', '--min_df', '1', '--max_df', '1.0')
        assert code == 0, out
    finally:
        os.chdir(old)
    return d / 'data'


@pytest.fixture
def corpus(tmp_path, monkeypatch, _corpus):
    """
    temp working dir with data/papers.sqlite holding 120 papers: every 6th is about vision, the
    rest about language. a minority topic, like a real tag, because every unlabeled paper is a
    training negative and with half the corpus on-topic a weakly regularized model just
    learns to push the unlabeled on-topic papers down. A copy of the one written per run
    (write_corpus: the same each time)
    """
    monkeypatch.chdir(tmp_path)
    shutil.copytree(_corpus[0], tmp_path / 'data')
    copy = lambda p: {**p, 'authors': [dict(a) for a in p['authors']], 'tags': [dict(t) for t in p['tags']]}  # noqa: E731
    return {pid: copy(p) for pid, p in _corpus[1].items()}  # deepcopy took ~7 ms per test


@pytest.fixture
def features(corpus, tmp_path, _computed):
    """what compute.py makes of the corpus, as the cron job would: a copy of the one run (the corpus is the same each time)"""
    shutil.rmtree(tmp_path / 'data')
    shutil.copytree(_computed, tmp_path / 'data', symlinks=True)
    from aslite.db import load_features

    return load_features()


@pytest.fixture
def client(features):
    import serve

    importlib.reload(serve)  # module-level state must not leak between temp dirs
    serve.app.config['TESTING'] = True
    with serve.app.test_client() as c:
        yield c


def login(client, user='alice', password='correct horse'):
    return client.post('/login', data={'username': user, 'password': password})
