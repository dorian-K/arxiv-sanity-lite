"""the solvers behind rank.py: the native one must train the same model as sklearn's, and its absence must not matter"""

import os
import shutil

import numpy as np
import pytest

from aslite import native, rank, solvers
from aslite.native import build
from test_rank import vision_pids, with_fake_embeddings


@pytest.fixture(scope='session')
def built():
    """the native library, built once per run (skipped without a C compiler)"""
    if shutil.which(os.environ.get('CC', 'cc')) is None:
        pytest.skip('no C compiler')
    if not os.path.isfile(build.lib_path('fastlr')):
        build.build()
    native._libs.clear()
    assert native.load('fastlr') is not None
    return True


def training_set(f):
    pos = np.array(sorted(f['ptoi'][p] for p in vision_pids(f)[:4]))
    rand = np.setdiff1d(np.arange(len(f['pids'])), pos)[::2]
    rows = np.concatenate([pos, rand])
    y = np.r_[np.ones(len(pos)), np.zeros(len(rand))]
    w = np.r_[np.full(len(pos), 1 / len(pos)), np.full(len(rand), 5 / len(rand))]
    return rows, y, w


@pytest.mark.parametrize('feats', ['tfidf', 'emb', 'concat'])
def test_native_trains_the_same_model_as_sklearn(features, built, monkeypatch, feats):
    f = with_fake_embeddings(features)
    rows, y, w = training_set(f)
    monkeypatch.setattr(solvers, 'TOL', 1e-8)  # both all the way to the optimum, which is unique
    monkeypatch.setattr(solvers, 'SOLVER', 'sklearn')
    w0, b0 = solvers.logreg(f, feats, 0.7, rows, y, w, 1.0)  # separable data: a big C converges slowly
    monkeypatch.setattr(solvers, 'SOLVER', 'native')
    w1, b1 = solvers.logreg(f, feats, 0.7, rows, y, w, 1.0, seed=5)
    assert w1.dtype == np.float32 and w1.shape == w0.shape
    np.testing.assert_allclose(w1, w0, atol=2e-3 * np.abs(w0).max())
    assert abs(b1 - b0) < 2e-3 * max(1.0, abs(b0))
    s0 = rank._decision(f, feats, 0.7, w0, b0)
    s1 = rank._decision(f, feats, 0.7, w1, b1)
    assert list(np.argsort(-s0)[:20]) == list(np.argsort(-s1)[:20])


def test_the_same_training_set_gives_the_same_model(features, built, monkeypatch):
    f = with_fake_embeddings(features)
    monkeypatch.setattr(solvers, 'SOLVER', 'native')
    a, _ = rank.fit(f, vision_pids(f)[:3], sketch=False)
    b, _ = rank.fit(f, vision_pids(f)[:3], sketch=False)
    assert np.array_equal(a['parts'][0]['coef'], b['parts'][0]['coef'])


def test_without_the_library_rankings_use_sklearn(features, monkeypatch):
    monkeypatch.setattr(native, 'load', lambda name: None)
    monkeypatch.setattr(solvers, 'SOLVER', 'auto')
    assert solvers.backend() == 'sklearn'
    m, s = rank.fit(with_fake_embeddings(features), vision_pids(features)[:3])
    assert m is not None and len(s) == len(features['pids'])
    monkeypatch.setattr(solvers, 'SOLVER', 'native')
    with pytest.raises(RuntimeError):
        solvers.backend()


def test_a_library_from_another_version_is_not_used(tmp_path, monkeypatch, built):
    monkeypatch.setitem(native.API_VERSIONS, 'fastlr', 999)
    native._libs.clear()
    assert native.load('fastlr') is None
    native._libs.clear()


@pytest.fixture
def with_index(features):
    f = with_fake_embeddings(features)
    f['coarse_proj'], f['x_coarse'], f['coarse_scale'] = rank.coarse_index(f['x_emb'])
    return f


@pytest.mark.parametrize('feats', ['tfidf', 'emb', 'concat'])
def test_native_exact_scores_are_rank_apply(with_index, built, monkeypatch, feats):
    from aslite import scoring

    f = with_index
    m, s = rank.fit(f, vision_pids(f)[:3], feats=feats, sketch=False)
    rows = np.array([5, 0, 77, 119, 3])  # any order
    monkeypatch.setattr(scoring, 'SCORER', 'native')
    np.testing.assert_allclose(scoring.exact(f, m, rows), s[rows], rtol=1e-5, atol=1e-5)
    monkeypatch.setattr(scoring, 'SCORER', 'numpy')
    np.testing.assert_allclose(scoring.exact(f, m, rows), s[rows], rtol=1e-6)


def test_native_rough_pass_picks_what_numpy_picks(with_index, built, monkeypatch):
    from aslite import scoring

    f = with_index
    m, _ = rank.fit(f, vision_pids(f)[:3], sketch=False)
    q = rank.coarse_query(f, m)
    ok = np.ones(len(f['pids']), dtype=bool)
    ok[::7] = False  # left out: never picked
    got = {}
    for be in ('native', 'numpy'):
        monkeypatch.setattr(scoring, 'SCORER', be)
        got[be] = scoring.rough_top(f, q, None, ok, 30)
        assert len(got[be]) >= 30 and ok[got[be]].all() and np.all(np.diff(got[be]) > 0)
        part = scoring.rough_top(f, q, slice(40, 120), ok[40:], 10)  # a range: positions within it
        assert len(part) >= 10 and part.max() < 80 and ok[40:][part].all()
    # the native pass takes everything down to the cut's histogram bin: a few more, never other ones
    rough = f['x_coarse'].astype(np.float32) @ (q * f['coarse_scale'])
    rough[~ok] = -np.inf
    assert set(np.argsort(-rough)[:25]) <= set(got['native']) and set(np.argsort(-rough)[:25]) <= set(got['numpy'])


def rough_top_reference(x8, scale, q, lo, hi, ok, k):
    """fastscore_rough_top's rule in numpy: int8 query, exact int32 scores, everything from the k-th best's bin"""
    qs = np.asarray(q, dtype=np.float32) * scale
    q8 = np.round(qs / (np.abs(qs).max() or 1.0) * 127).astype(np.int8)
    s = x8[lo:hi].astype(np.int64) @ q8.astype(np.int64)
    dims = x8.shape[1]
    off, shift = 127 * 127 * dims, 0
    while ((2 * off + 1) >> shift) >= 1 << 16:
        shift += 1
    b = (s[ok] + off) >> shift
    kth = np.sort(b)[::-1][min(k, len(b)) - 1]
    return np.flatnonzero(ok & ((s + off) >> shift >= kth))


@pytest.mark.parametrize('dims', [None, 24])  # all (the AVX2 loop where the CPU has it), and the plain one
def test_native_rough_pass_is_exact(with_index, built, monkeypatch, dims):
    """the native pass's picks are exactly its rule's, masked rows (never read) left out"""
    from aslite import scoring

    f = dict(with_index)
    m, _ = rank.fit(f, vision_pids(f)[:3], sketch=False)
    q = rank.coarse_query(f, m)
    if dims:
        f['x_coarse'] = np.ascontiguousarray(f['x_coarse'][:, :dims])
        f['coarse_scale'], q = f['coarse_scale'][:dims], q[:dims]
    monkeypatch.setattr(scoring, 'SCORER', 'native')
    rng = np.random.default_rng(0)
    n = len(f['pids'])
    for density in (1.0, 0.5, 0.1):
        ok = rng.random(n) < density
        for k in (1, 10, 40):
            want = rough_top_reference(f['x_coarse'], f['coarse_scale'], q, 0, n, ok, k)
            np.testing.assert_array_equal(scoring.rough_top(f, q, None, ok, k), want)
            want = rough_top_reference(f['x_coarse'], f['coarse_scale'], q, 30, 100, ok[30:100], k)
            np.testing.assert_array_equal(scoring.rough_top(f, q, slice(30, 100), ok[30:100].copy(), k), want)


def test_a_prepared_background_trains_the_same_model(features, built, monkeypatch):
    """the fixed random papers laid out once (native) give the model sklearn trains on the same rows"""
    f = with_fake_embeddings(features)
    rows, y, w = training_set(f)
    pos = rows[y > 0]
    bg = np.setdiff1d(np.arange(len(f['pids'])), pos[:2])[::3]  # two positives are in it: skipped there
    skip = np.isin(bg, pos)
    monkeypatch.setattr(solvers, 'TOL', 1e-8)
    for feats in ('tfidf', 'concat'):
        args = (f, feats, 0.7, pos, np.ones(len(pos)), np.full(len(pos), 1 / len(pos)), 1.0)
        monkeypatch.setattr(solvers, 'SOLVER', 'sklearn')
        w0, b0 = solvers.logreg(*args, background=(bg, skip, 0.05))
        monkeypatch.setattr(solvers, 'SOLVER', 'native')
        w1, b1 = solvers.logreg(*args, background=(bg, skip, 0.05))
        w2, _ = solvers.logreg(*args, background=(bg, skip, 0.05))  # the prepared set reused
        np.testing.assert_allclose(w1, w0, atol=2e-3 * np.abs(w0).max())
        assert abs(b1 - b0) < 2e-3 * max(1.0, abs(b0)) and np.array_equal(w1, w2)
    assert len(f['_lr_sets']) == 2  # one per feature set, made once


def test_the_background_is_fixed_per_corpus(features):
    f = with_fake_embeddings(features)
    a = rank.background(f, None, 50)
    assert np.array_equal(a, rank.background(f, None, 50)) and len(a) == 50 and np.all(np.diff(a) > 0)
    again = dict(f, pids=list(f['pids']))  # the same corpus loaded again (another process): the same draw
    assert np.array_equal(a, rank.background(again, None, 50))
    grown = dict(f, pids=f['pids'] + ['2601.99999'])  # tomorrow's index: drawn again
    assert not np.array_equal(a, rank.background(grown, None, 50))
    ok = np.zeros(len(f['pids']), dtype=bool)
    ok[::2] = True
    assert ok[rank.background(f, ok, 30)].all()  # only papers that can be scored
