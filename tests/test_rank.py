import os
import numpy as np
import pytest

from aslite.rank import rank, resolve_feats, resolve_model, FEATS, MODELS


def with_fake_embeddings(features):
    """adds an x_emb block that separates the two topics, as a real embedding would"""
    f = dict(features)
    rng = np.random.default_rng(0)
    is_vision = np.array([int(p.split('.')[1]) % 6 == 0 for p in f['pids']])
    emb = rng.normal(size=(len(f['pids']), 16)).astype(np.float32)
    emb[:, 0] += np.where(is_vision, 3.0, -3.0)
    f['x_emb'] = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return f


def vision_pids(features):
    return [p for p in features['pids'] if int(p.split('.')[1]) % 6 == 0]


def test_auto_is_the_original_without_embeddings(features):
    # without embeddings, auto must stay plain tfidf + svm, as in the original arxiv-sanity-lite
    assert resolve_feats(features, 'auto') == 'tfidf'
    assert resolve_model(features, 'auto') == 'svm'
    with pytest.raises(ValueError):
        resolve_feats(features, 'emb')


def test_auto_with_embeddings(features):
    f = with_fake_embeddings(features)
    assert resolve_feats(f, 'auto') == 'concat'
    assert resolve_model(f, 'auto') == 'logreg'


@pytest.mark.parametrize('model', [m for m in MODELS if m != 'auto'])
@pytest.mark.parametrize('feats', [f for f in FEATS if f != 'auto'])
def test_liked_topic_ranks_first(features, feats, model):
    f = with_fake_embeddings(features)
    vision = vision_pids(f)
    pids, scores, words = rank(f, pos_pids=vision[:5], feats=feats, model=model)

    assert len(pids) == len(f['pids'])
    assert scores == sorted(scores, reverse=True)
    # unlabeled vision papers should rank above the language papers
    pos = set(vision[:5])
    rank_of = {p: i for i, p in enumerate(pids)}
    v = [rank_of[p] for p in vision if p not in pos]
    l = [rank_of[p] for p in pids if p not in vision]
    auc = np.mean([[a < b for b in l] for a in v])
    assert auc >= 0.9, auc
    if feats == 'emb':
        assert words == []
    else:
        assert words


def test_downvotes_push_papers_down(features):
    vision = vision_pids(features)
    pos, neg = vision[:5], vision[5:8]
    base, _, _ = rank(features, pos)
    down, _, _ = rank(features, pos, neg_pids=neg)
    for p in neg:
        assert down.index(p) > base.index(p)


def test_no_positives_returns_empty(features):
    assert rank(features, pos_pids=[]) == ([], [], [])


def test_svm_with_sampled_negatives(features):
    # a cap below the corpus size makes the svm train on a sample of the untagged papers;
    # the ranking still has to work, and be the same on every reload
    vision = vision_pids(features)
    pos = vision[:5]
    pids, scores, _ = rank(features, pos, model='svm', svm_max_neg=30)
    again, _, _ = rank(features, pos, model='svm', svm_max_neg=30)
    assert pids == again
    rank_of = {p: i for i, p in enumerate(pids)}
    v = [rank_of[p] for p in vision if p not in pos]
    l = [rank_of[p] for p in pids if p not in vision]
    assert np.mean([[a < b for b in l] for a in v]) >= 0.9


def test_compute_reuses_the_rows_of_unchanged_papers(corpus, features):
    """a second run learns no new vocabulary and makes rows only for new or updated papers, the same ones a full run would"""
    import random
    import time

    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    from aslite.db import get_papers_db, load_features
    from conftest import make_paper, run_script

    with get_papers_db() as pdb:
        new = make_paper(500, 'vision', random.Random(1))
        new['_time'] = time.time() + 60  # the newest
        changed = dict(corpus[sorted(corpus)[3]], _version=9, summary='a new version about quantum chromodynamics')
        changed['_time'], changed['_idv'] = time.time() - 10, changed['_id'] + 'v9'
        pdb.upsert([new, changed])

    def run(*a):
        code, out = run_script('compute.py', '--min_df', '1', '--max_df', '1.0', *a)
        assert code == 0, out
        return out

    out = run()
    assert 'tfidf rows of 2 papers' in out and 'learning' not in out
    f = load_features()
    assert f['tfidf_fit_time'] == features['tfidf_fit_time'] and f['pids'][-1] == new['_id']
    params = {k: v for k, v in f['tfidf_params'].items() if k != 'max_docs'} | {'dtype': np.float32}
    v = TfidfVectorizer(**params, vocabulary=f['vocab'])
    v.idf_ = f['idf']
    with get_papers_db() as pdb:
        got = pdb.get_many(f['pids'])
    texts = [
        ' '.join([got[p]['title'], got[p]['summary'], ' '.join(a['name'] for a in got[p]['authors'])])
        for p in f['pids']
    ]
    assert abs(v.transform(texts) - f['x']).max() == 0
    assert 'learning the tfidf vocabulary' in run('--refit')


def test_compute_reads_the_typo_words_once_a_day(corpus, features):
    """scanning the search index for the speller's words is left to the first run of a day (and refits)"""
    import random
    import time

    from aslite import db
    from conftest import make_paper, run_script

    with db.get_papers_db() as pdb:
        new = [make_paper(600 + i, 'vision', random.Random(i)) for i in range(6)]
        for p in new:
            p['summary'] += ' zyxwordium'
        pdb.upsert(new)

    def run(*a):
        code, out = run_script('compute.py', '--min_df', '1', '--max_df', '1.0', *a)
        assert code == 0, out
        return out, db.load_terms()[0]

    out, terms = run()
    assert 'typo words kept' in out and 'zyxwordium' not in terms
    old = time.time() - 21 * 3600
    os.utime(db.SEARCH_TERMS_FILE, (old, old))
    out, terms = run()
    assert 'words for search typo correction' in out and terms['zyxwordium'] == 6
    assert 'words for search typo correction' in run('--refit')[0]


def test_two_stage_ranking_finds_the_same_top_papers(features, monkeypatch):
    """the rough pass (embeddings shrunk by PCA) picks a shortlist; scored exactly, its top is the full ranking's top"""
    from aslite import rank as R

    f = with_fake_embeddings(features)
    f['coarse_proj'], f['x_coarse'], f['coarse_scale'] = R.coarse_index(f['x_emb'])
    monkeypatch.setattr(R, 'COARSE_MIN', 10)  # the test corpus is tiny: shortlist 60 of 120
    monkeypatch.setattr(R, 'COARSE_K', 60)
    monkeypatch.setattr(R, 'SKETCH_SAMPLE', 1)
    pos = vision_pids(f)[:3]
    full, s = R.fit(f, pos)
    m, none = R.fit(f, pos, scores=False)
    assert none is None
    cand, exact = m.pop('_shortlist')
    assert len(cand) == 60
    np.testing.assert_allclose(exact, s[cand], rtol=1e-6)
    top = cand[np.argsort(-exact)[:10]]
    assert list(top) == list(np.argsort(-s)[:10])  # the same ten, in the same order
    assert m['n'] == full['n'] and abs(R.pct(m, [s[top[0]]])[0] - R.pct(full, [s[top[0]]])[0]) < 1e-9
    # without the index (features from before it), or tfidf only: no rough pass, every paper scored
    assert R.fit(dict(f, x_coarse=None), pos, scores=False)[1] is not None
    assert R.fit(f, pos, feats='tfidf', scores=False)[1] is not None


def test_saved_features_carry_the_rough_index_and_old_ones_load_without(features, tmp_path):
    from aslite import db
    from aslite import rank as R

    f = with_fake_embeddings(features)
    db.save_features({k: v for k, v in f.items() if k != 'ptoi'})
    again = db.load_features()
    assert again['x_coarse'].shape == (len(f['pids']), min(R.COARSE_DIMS, 16))
    assert again['x_coarse'].dtype == np.int8
    exact = np.asarray(f['x_emb']) @ again['coarse_proj']
    assert np.all(np.abs(again['x_coarse'] * again['coarse_scale'] - exact) <= again['coarse_scale'] * 0.5 + 1e-6)
    cur = os.path.realpath(os.path.join('data', 'features', 'current'))
    os.remove(os.path.join(cur, 'x_coarse.npy'))  # a features dir from before the index
    os.remove(os.path.join(cur, 'coarse_proj.npy'))
    db._features_cache.clear()
    old = db.load_features()
    assert old['x_coarse'] is None and old['x_emb'] is not None


def test_a_window_of_rows_is_a_view(features):
    """_sel of a range shares the corpus' arrays (scipy's own slice and csr_matrix's format check copy them)"""
    from aslite import rank as R

    x = features['x']
    n = x.shape[0]
    part = R._sel(x, slice(n - 30, n))
    assert np.shares_memory(part.data, x.data) and np.shares_memory(part.indices, x.indices)
    assert (part != x[n - 30 :]).nnz == 0
    coef = np.random.default_rng(0).normal(size=x.shape[1]).astype(np.float32)
    np.testing.assert_array_equal(part @ coef, x[n - 30 :] @ coef)


def test_warm_and_concurrent_first_fits(features):
    """rank.warm builds the lazy per-features parts; threads fitting at once share one native set"""
    import threading

    from aslite import rank as R, solvers

    f = with_fake_embeddings(features)
    f['ptoi'] = {p: i for i, p in enumerate(f['pids'])}
    R.warm(f)
    assert f.get('_background') and f.get('_scorable')
    if solvers.backend() == 'native':
        assert len(f['_lr_sets']) == 1
    out = []
    threads = [threading.Thread(target=lambda: out.append(R.fit(f, vision_pids(f)[:3])[1])) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 4 and all(np.array_equal(out[0], s) for s in out)
    assert len(f['_background']) == 1 and len(f.get('_lr_sets', {})) <= 1


def test_search_warm_words_are_the_slow_searches():
    import compute

    terms = {'model': 50000, 'models': 20000, 'modular': 9000, 'the': 90000, 'xy': 40000, 'rare': 10}
    words = compute.search_warm_words(terms, min_docs=30000)
    assert words[:2] == ['mod', 'mode']  # word starts as typed, most papers first
    assert 'model' in words and 'xy' in words and 'the' not in words and 'rare' not in words
