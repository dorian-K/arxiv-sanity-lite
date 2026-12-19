"""papers without an embedding yet (embed_daemon.py fills them in slowly): masked, never ranked"""

import numpy as np
import pytest

from aslite import db, rank
from conftest import run_script
from test_rank import vision_pids, with_fake_embeddings


def with_backlog(features, every=3):
    """fake embeddings, but every `every`th paper has none yet (a zero row, masked out)"""
    f = with_fake_embeddings(features)
    mask = np.arange(len(f['pids'])) % every != 0
    f['x_emb'] = f['x_emb'] * mask[:, None]
    f['emb_mask'] = mask
    f['ptoi'] = features['ptoi']
    return f


@pytest.mark.parametrize('model', ['svm', 'logreg', 'lda'])
def test_papers_without_embeddings_are_not_negatives_or_ranked(features, model, monkeypatch):
    f = with_backlog(features)
    used = []
    real = rank._rows

    def rows(features, feats, alpha, r):
        used.append(r)
        return real(features, feats, alpha, r)

    monkeypatch.setattr(rank, '_rows', rows)
    m, s = rank.fit(f, vision_pids(f)[:6], feats='concat', model=model)
    for r in used:  # what the model trained on: no paper without an embedding
        assert r is not None and f['emb_mask'][r].all()
    assert m['n'] == int(f['emb_mask'].sum())  # "top x%" among the papers that get ranked
    assert rank.usable(f, 'tfidf') is None  # tfidf alone can rank every paper


def test_cache_partial_matrix_and_merge(corpus, tmp_path):
    with db.EmbeddingCache('m') as c:
        c.put(['a', 'b'], np.eye(2, dtype=np.float32))
        x, have = c.matrix(['a', 'x', 'b'], partial=True)
        assert have.tolist() == [True, False, True] and not x[1].any()
        with pytest.raises(KeyError):
            c.matrix(['a', 'x'])
    other = str(tmp_path / 'gpu.sqlite')
    with db.EmbeddingCache('m', path=other) as c:
        c.put(['a', 'x'], np.full((2, 2), 7, dtype=np.float32))
    with db.EmbeddingCache('m') as c:
        assert c.merge(other) == 1  # only x: a was computed here meanwhile and is kept
        x, have = c.matrix(['a', 'x'], partial=True)
        assert have.all() and x[0].tolist() == [1, 0] and x[1].tolist() == [7, 7]


def test_compute_uses_only_cached_embeddings_with_budget_0(corpus):
    pids = sorted(corpus)
    rng = np.random.default_rng(0)
    with db.EmbeddingCache('api:fake') as c:  # a backend that can't run here: budget 0 never loads it
        c.put(pids[:40], rng.normal(size=(40, 8)).astype(np.float32))
    code, out = run_script(
        'compute.py',
        *('--min_df', '1', '--max_df', '1.0', '--embed_model', 'api:fake', '--embed_budget', '0', '--emb_dims', '4'),
    )
    assert code == 0, out
    f = db.load_features()
    mask = np.asarray(f['emb_mask'])
    assert mask.sum() == 40 and {f['pids'][i] for i in np.flatnonzero(mask)} == set(pids[:40])
    assert not np.asarray(f['x_emb'])[~mask].any()


def test_pca_is_applied_while_streaming(corpus, monkeypatch):
    """the full-size matrix is never built: chunks are reduced as they come, same result"""
    from sklearn.decomposition import PCA

    from aslite import embed

    pids = sorted(corpus)
    x = np.random.default_rng(1).normal(size=(50, 12)).astype(np.float32)
    with db.EmbeddingCache('api:fake') as c:
        c.put(pids[:50], x)
        x = c.vectors(pids[:50])  # as stored (float16)
        assert len(c.vectors(['nope', pids[3]])) == 1
    real = db.EmbeddingCache.matrix
    monkeypatch.setattr(db.EmbeddingCache, 'matrix', lambda self, *a, **k: real(self, *a, **k, chunk=7))
    got, have, _ = embed.embed_papers(pids, None, 'api:fake', budget=0, dims=4)
    assert got.shape == (len(pids), 4) and have.sum() == 50 and not got[~have].any()
    pca = PCA(n_components=4, random_state=0).fit(embed.unit(x))  # the sample is all 50 here
    expect = embed.unit(pca.transform(embed.unit(x)))
    rows = [pids.index(p) for p in pids[:50]]
    assert np.allclose(np.abs(got[rows]), np.abs(expect), atol=1e-4)


def test_compute_keeps_the_embedding_rows_and_pca_between_refits(corpus):
    """a second run keeps the PCA and the rows of papers that had an embedding, adds the ones embedded
    since (new or backlog papers), and they are what a full run with that PCA would make"""
    import random
    import time

    from aslite import embed
    from conftest import make_paper

    pids = sorted(corpus)
    rng = np.random.default_rng(0)
    vec = {p: v for p, v in zip(pids, rng.normal(size=(len(pids), 8)).astype(np.float32), strict=True)}
    with db.EmbeddingCache('api:fake') as c:
        c.put(pids[:60], [vec[p] for p in pids[:60]])
    args = ('--min_df', '1', '--max_df', '1.0', '--embed_model', 'api:fake', '--embed_budget', '0', '--emb_dims', '4')

    def run(*a):
        code, out = run_script('compute.py', *args, *a)
        assert code == 0, out
        db._features_cache.clear()
        return out, db.load_features()

    out, first = run()
    pca = first['emb_pca']
    assert pca['components'].shape == (4, 8) and pca['fit_n'] == 60
    with db.EmbeddingCache('api:fake') as c:  # the daemon embedded a few more meanwhile, and a new paper
        c.put(pids[60:63], [vec[p] for p in pids[60:63]])
    with db.get_papers_db() as pdb:
        new = make_paper(500, 'vision', random.Random(1))
        new['_time'] = time.time() + 60
        pdb.upsert([new])
    with db.EmbeddingCache('api:fake') as c:
        c.put([new['_id']], [vec[pids[0]] * 2])
    out, f = run()
    assert 'embedding rows: 60 kept, 4 new' in out and 'PCA' not in out
    assert np.array_equal(f['emb_pca']['components'], pca['components'])
    mask = np.asarray(f['emb_mask'])
    assert mask.sum() == 64 and f['pids'][-1] == new['_id']
    with db.EmbeddingCache('api:fake') as c:
        done = [f['pids'][i] for i in np.flatnonzero(mask)]
        expect = embed._project(pca)(c.vectors(done))
    np.testing.assert_allclose(np.asarray(f['x_emb'])[mask], expect, atol=1e-6)
    assert not np.asarray(f['x_emb'])[~mask].any()
    old = [first['ptoi'][p] for p in done if p in first['ptoi'] and first['emb_mask'][first['ptoi'][p]]]
    kept = [f['ptoi'][first['pids'][i]] for i in old]
    assert np.array_equal(np.asarray(f['x_emb'])[kept], np.asarray(first['x_emb'])[old])
    # the coarse index is made from these very rows
    assert np.all(
        np.abs(np.asarray(f['x_coarse'])[mask] * f['coarse_scale'] - expect @ f['coarse_proj'])
        <= f['coarse_scale'] * 0.5 + 1e-5
    )
    # many more embedded papers (REFIT_GROWTH), or --refit: fitted again
    with db.EmbeddingCache('api:fake') as c:
        c.put(pids[63:], [vec[p] for p in pids[63:]])
    out, f = run()
    assert 'fitting the embedding PCA again: many more papers' in out and f['emb_pca']['fit_n'] == len(pids) + 1
    out, f = run('--refit')
    assert 'PCA to 4 dims' in out and 'kept,' not in out


def test_backlog_order_tagged_then_new_then_old(corpus):
    import embed_daemon

    pids = sorted(corpus, key=lambda p: corpus[p]['_time'])  # oldest first
    db.tag_paper('alice', pids[0], 't')  # the oldest, but tagged
    now = corpus[pids[-1]]['_time'] + 60
    with db.EmbeddingCache('m') as c:
        c.put([pids[-1]], np.ones((1, 2), dtype=np.float32))  # the newest is done
        missing, urgent = embed_daemon.queue(c, new_days=1, now=now)
    assert missing[0] == pids[0] and pids[-1] not in missing
    assert missing[1] == pids[-2]  # then newest first
    new = [p for p in pids[1:-1] if corpus[p]['_time'] > now - 86400]
    assert urgent == 1 + len(new) and missing[1 : 1 + len(new)] == new[::-1]


def test_no_embedding_session_while_compute_runs(corpus):
    with db.heavy_slot() as free:
        assert free
    held = db.hold_heavy_lock()  # what compute.py does first
    with db.heavy_slot() as free:
        assert not free
    held.close()  # compute.py exits
    with db.heavy_slot() as free:
        assert free


def test_liked_papers_without_embeddings_dont_train_or_look_like_misfits(features):
    from test_rank import with_fake_embeddings

    f = with_fake_embeddings(features)
    v = vision_pids(f)
    masked, embedded = v[::4], [p for p in v if p not in v[::4]]
    mask = np.ones(len(f['pids']), dtype=bool)
    mask[[f['ptoi'][p] for p in masked]] = False
    f['x_emb'] = f['x_emb'] * mask[:, None]
    f['emb_mask'] = mask
    # "similar to" a paper still waiting for its embedding: by its words, not at random
    m, s = rank.fit(f, masked[:1], feats='emb', model='logreg')
    assert m['feats'] == 'tfidf'
    own = s[f['ptoi'][masked[0]]]
    assert (s > own).sum() < 5
    # the tag check only judges (and compares with) papers the model can score
    ranks = rank.holdout_ranks(f, embedded[:8] + masked[:3], feats='concat', model='logreg')
    assert set(ranks) == set(embedded[:8])
