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
