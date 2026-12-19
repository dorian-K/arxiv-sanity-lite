"""
Ranks all papers for a set of positive (tagged) and optional negative
(downvoted) papers by training a small linear model on the spot.

Used by both serve.py and send_emails.py, and by eval.py to compare variants.

Feature sets ("feats"):
    tfidf   the original sparse tfidf vectors
    emb     dense embeddings from compute.py --embed_model
    concat  tfidf and embeddings side by side in one model; alpha scales the embedding block
    fusion  one model per feature set, scores z-normalized and mixed: w*emb + (1-w)*tfidf
    auto    concat if embeddings were computed, else tfidf (best in eval.py, see README)

Models ("model"):
    svm     the original arxiv-sanity-lite LinearSVC: every untagged paper is a negative,
            classes balanced. Downvoted papers count as negatives with extra weight.
            On corpora bigger than svm_max_neg untagged papers, a random sample of them
            stands in for the rest, so training time stops growing with the corpus.
    logreg  the Scholar Inbox recipe (Flicke et al. 2025, arXiv:2504.08385): logistic
            regression on positives, downvotes and a random sample of other papers,
            with class weights set by S (total negative weight) and V (share of the
            negative weight that goes to downvotes rather than random papers).
            Its training set doesn't grow with the corpus, so it stays fast on 100k+ papers.
    lda     linear discriminant analysis in closed form: the mean of the liked papers minus a
            reference (all papers, moved a little towards the downvotes), scaled by how much
            all papers vary. no iterations, so it trains in ~5 ms instead of ~0.3 s on 465k
            papers, but ranks a little worse than logreg (README), most of all for small tags
    auto    logreg if embeddings were computed, else svm (so without embeddings nothing
            changes from the original arxiv-sanity-lite)
"""

import zlib
import random
import hashlib

import numpy as np
import scipy.sparse as sp

from aslite import scoring, solvers
from sklearn import svm

FEATS = ('auto', 'tfidf', 'emb', 'concat', 'fusion')
MODELS = ('auto', 'svm', 'logreg', 'lda')

# default regularization per (model, feature set); C is "inverse regularization"
# so lower = smoother. the tfidf svm value is the original arxiv-sanity-lite one; the
# others were swept with eval.py on 60 Scholar Inbox users (--pool rated, bge-small),
# also checked with only 5 training likes (--train_pos 5). logreg's weights normalize
# the loss mass, which is why its best C is so much larger than svm's.
DEFAULT_C = {
    ('svm', 'tfidf'): 0.01,
    ('svm', 'emb'): 0.03,
    ('svm', 'concat'): 0.01,
    ('logreg', 'tfidf'): 100.0,
    ('logreg', 'emb'): 100.0,
    ('logreg', 'concat'): 100.0,
    ('lda', 'tfidf'): 0.1,
    ('lda', 'emb'): 0.3,
    ('lda', 'concat'): 0.3,
}

DEFAULTS = dict(
    alpha=1.0,  # concat: scale of the embedding block relative to tfidf
    fusion_w=0.5,  # fusion: weight of the embedding model's score
    svm_neg_weight=5.0,  # svm: sample weight of downvoted papers (other negatives have 1)
    svm_max_neg=20000,  # svm: train on at most this many untagged papers (0 = all of them)
    # logreg: number of random negatives. eval.py rated 2500 as good (si profiles), but it is a different
    # model: against the original (a fresh draw of 5000 per training set) tags kept ~91 of their top 100,
    # below the ~93 that the original kept against itself with another draw; 5000 sits exactly there
    n_random=5000,
    S=5.0,  # logreg: total weight of negatives relative to positives
    V=0.8,  # logreg: share of negative weight on downvotes vs random papers
    lda_neg=0.25,  # lda: weight of the downvotes' mean in the reference point (the rest: all papers)
    lda_w=0.7,  # lda with concat: weight of the embedding block (each block's score normalized first)
    lda_sample=20000,  # lda: papers the background statistics are estimated from
)


def has_embeddings(features):
    return features.get('x_emb') is not None


def usable(features, feats):
    """
    which papers a model on these feats can score: those with an embedding, while
    embed_daemon.py is still filling them in (compute.py's emb_mask); None means all. the
    others have zero rows, so they must neither be ranked nor stand in as random negatives
    """
    mask = features.get('emb_mask')
    return None if mask is None or feats == 'tfidf' else np.asarray(mask, dtype=bool)


def resolve_feats(features, feats):
    if feats in (None, '', 'auto'):
        return 'concat' if has_embeddings(features) else 'tfidf'
    if feats not in FEATS:
        raise ValueError(f"unknown feats {feats!r}, options: {FEATS}")
    if feats != 'tfidf' and not has_embeddings(features):
        raise ValueError(f"feats={feats!r} needs embeddings: run compute.py with --embed_model")
    return feats


def resolve_model(features, model):
    if model in (None, '', 'auto'):
        return 'logreg' if has_embeddings(features) else 'svm'
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}, options: {MODELS}")
    return model


def _rows(features, feats, alpha, rows):
    """the training matrix: rows of the chosen feature set (rows=None: all papers)"""
    take = (lambda m: m) if rows is None else (lambda m: m[rows])
    if feats == 'tfidf':
        return take(features['x'])
    if feats == 'emb':
        return np.asarray(take(features['x_emb']))
    if feats == 'concat':
        # the dense block as csr directly: csr_matrix(dense) goes through coo and a scan for
        # zeros, a quarter of a fit's time (explicit zeros don't change the model)
        e = np.ascontiguousarray(np.asarray(take(features['x_emb']), dtype=np.float32) * np.float32(alpha))
        k, d = e.shape
        cols = np.tile(np.arange(d, dtype=np.int32), k)
        emb = sp.csr_matrix((e.ravel(), cols, np.arange(0, k * d + 1, d, dtype=np.int64)), shape=(k, d))
        return sp.hstack([take(features['x']), emb], format='csr')
    raise ValueError(feats)


def _sel(m, rows):
    """rows of a feature matrix: all (None), a slice (a view, no copy) or an index array"""
    if isinstance(rows, slice) and sp.issparse(m):
        # scipy copies a sliced csr matrix (0.17 s for a year of papers); this one shares the
        # memory-mapped arrays and only shifts the row pointers
        a, b = rows.start, rows.stop
        lo, hi = int(m.indptr[a]), int(m.indptr[b])
        # not csr_matrix((data, indices, indptr)): its format check "prunes" arrays that are views of less
        # than half their base, i.e. copies them (~10 ms of a 25 ms ranking of a month); these are already in
        # the corpus' valid csr format, so the arrays are set as they are
        out = sp.csr_matrix((b - a, m.shape[1]), dtype=m.dtype)
        out.data, out.indices, out.indptr = m.data[lo:hi], m.indices[lo:hi], m.indptr[a : b + 1] - lo
        return out
    return m if rows is None else m[rows]


def _decision(features, feats, alpha, coef, intercept, rows=None):
    """scores of the papers in rows, without materializing the concat matrix (it would be a full copy)"""
    # in the features' own float32: a float64 coef makes numpy upcast the whole matrix first,
    # which took 10x longer than the product itself (0.4 s on 465k papers)
    coef = coef.astype(np.float32)
    if feats == 'tfidf':
        return _sel(features['x'], rows) @ coef + intercept
    if feats == 'emb':
        return _sel(features['x_emb'], rows) @ coef + intercept
    n_vocab = features['x'].shape[1]
    x, emb = _sel(features['x'], rows), _sel(features['x_emb'], rows)
    return x @ coef[:n_vocab] + alpha * (emb @ coef[n_vocab:]) + intercept


def _bg_stats(features, n_sample):
    """
    lda: mean and spread of all papers, per block, from a fixed random sample. computed once
    per features (and process), so each fit only needs the means of its own papers
    """
    cache = features.setdefault('_bg', {})
    key = (id(features['x']), n_sample)  # restrict_to (eval.py) copies the dict, not this cache
    if key in cache:
        return cache[key]
    ok = usable(features, 'emb')
    pool = np.arange(len(features['pids'])) if ok is None else np.flatnonzero(ok)
    rows = np.sort(np.random.default_rng(0).choice(pool, size=min(len(pool), n_sample), replace=False))
    xs = features['x'][rows]
    mu = np.asarray(xs.mean(axis=0)).ravel()
    var = np.asarray(xs.multiply(xs).mean(axis=0)).ravel() - mu**2
    out = {'xs': xs, 't': (mu, var)}
    if has_embeddings(features):
        e = np.asarray(features['x_emb'][rows], dtype=np.float64)
        out['es'] = e.astype(np.float32)
        out['e'] = (e.mean(axis=0), np.cov(e, rowvar=False))
    cache[key] = out
    return out


def _fit_lda(features, feats, alpha, pos, neg, C, opts):
    """
    linear discriminant analysis, closed form: w = S^-1 (mean of the liked papers - reference),
    where the reference is the mean of all papers, moved towards the downvotes' mean, and S the
    spread of all papers (full covariance for the embeddings, per-word variance for tfidf), plus
    1/C times its average on the diagonal. no iterations, so a fit takes milliseconds
    """
    st = _bg_stats(features, opts['lda_sample'])
    lneg = opts['lda_neg'] if len(neg) else 0.0

    def block(m, mu, mean_of):
        ref = (1 - lneg) * mu + (lneg * mean_of(neg) if lneg else 0)
        return mean_of(pos) - ref, ref

    def mean_rows(m):
        return lambda r: np.asarray(m[r].mean(axis=0), dtype=np.float64).ravel()

    ws = {}
    if feats in ('tfidf', 'concat'):
        mu, var = st['t']
        d, ref = block(features['x'], mu, mean_rows(features['x']))
        ws['t'] = d / (var + var.mean() / C)
    if feats in ('emb', 'concat'):
        mu, cov = st['e']
        d, ref = block(features['x_emb'], mu, mean_rows(features['x_emb']))
        ws['e'] = np.linalg.solve(cov + np.trace(cov) / len(cov) / C * np.eye(len(cov)), d)
    if feats == 'tfidf':
        return ws['t'].astype(np.float32), 0.0
    if feats == 'emb':
        return ws['e'].astype(np.float32), 0.0
    # concat: each block's score scaled to unit spread over the sample, then mixed by lda_w
    w = opts['lda_w']
    sd_t = float(np.std(st['xs'] @ ws['t'].astype(np.float32))) + 1e-12
    sd_e = float(np.std(st['es'] @ ws['e'].astype(np.float32))) + 1e-12
    coef = np.concatenate([(1 - w) * ws['t'] / sd_t, w * ws['e'] / sd_e / alpha])  # _decision multiplies by alpha
    return coef.astype(np.float32), 0.0


def background(features, ok, size):
    """
    the random papers every logreg fit on these features compares against (n_random of them), drawn
    once per features, i.e. per compute.py run, from the papers that can be scored (ok), sorted. it was
    a fresh draw per training set: a fixed one lets the native solver lay its rows out once per process,
    and changes the rankings no more than one draw differs from another (top 100: 97-99 the same on
    657k papers). a new index version draws again, so new papers are in it the next day
    """
    cache = features.setdefault('_background', {})
    key = (id(features['pids']), size, None if ok is None else int(ok.sum()))
    if key not in cache:
        pids = features['pids']
        pool = np.arange(len(pids)) if ok is None else np.flatnonzero(ok)
        seed = zlib.crc32(f"{len(pids)}|{pids[0]}|{pids[-1]}|{size}".encode())  # the same in every process
        rows = np.random.default_rng(seed).choice(pool, size=min(size, len(pool)), replace=False)
        # setdefault: of two threads drawing it at once, both use the first one's array (the native
        # solver lays out one set per array, see solvers._prepared)
        return cache.setdefault(key, np.sort(rows))
    return cache[key]


def _fit(features, feats, alpha, pos, neg, model, C, opts, seed):
    """fits one linear model, returns (coef vector as float32, intercept)"""
    n = len(features['pids'])
    if model == 'lda':
        return _fit_lda(features, feats, alpha, pos, neg, C, opts)
    ok = usable(features, feats)

    if model == 'svm':
        y = np.zeros(n, dtype=np.float32)
        y[pos] = 1.0
        w = np.ones(n, dtype=np.float32)
        if len(neg):
            w[neg] = opts['svm_neg_weight']
        rows = None
        cap = opts['svm_max_neg']
        labeled = np.zeros(n, dtype=bool)
        labeled[pos] = True
        labeled[neg] = True
        pool = ~labeled if ok is None else ~labeled & ok  # the untagged papers that can stand in
        if cap and pool.sum() > cap:
            # big corpus: train on a random sample of the untagged papers instead of all of
            # them. scaling the weights by (papers) / sample size keeps the loss an unbiased
            # estimate of the full one, so the same C works at any corpus size
            rng = np.random.default_rng(seed)
            rand = rng.choice(np.flatnonzero(pool), size=cap, replace=False)
            rows = np.sort(np.concatenate([np.flatnonzero(labeled), rand]))
            w = w[rows] * ((labeled.sum() + pool.sum()) / len(rows))
            y = y[rows]
        elif ok is not None:
            rows = np.flatnonzero(labeled | pool)
            w, y = w[rows], y[rows]
        clf = svm.LinearSVC(class_weight='balanced', max_iter=10000, tol=1e-6, C=C, dual=True)
        clf.fit(_rows(features, feats, alpha, rows), y, sample_weight=w)

    elif model == 'logreg':
        taken = np.zeros(n, dtype=bool)
        taken[pos] = True
        taken[neg] = True
        bg = background(features, ok, opts['n_random'])
        skip = taken[bg]  # a rated paper in the fixed sample counts as rated, not as a random one
        nP, nN, nR = len(pos), len(neg), int((~skip).sum())
        S, V = opts['S'], opts['V']
        if nN == 0:
            V = 0.0  # nothing to put the downvote share on
        denom = V * nN + (1 - V) * nR
        wP, wN, wR = 1.0 / nP, S * V / denom, S * (1 - V) / denom

        rows = np.concatenate([pos, neg])
        y = np.concatenate([np.ones(nP), np.zeros(nN)])
        w = np.concatenate([np.full(nP, wP), np.full(nN, wN)])
        # the loss sums the weighted rows, so with these weights the total loss mass is
        # S+1 regardless of how many papers someone rated, which keeps C comparable
        # across users (the same point the paper makes about its nT correction)
        return solvers.logreg(features, feats, alpha, rows, y, w, C, seed, background=(bg, skip, wR))

    else:
        raise ValueError(f"unknown model {model!r}, options: {MODELS}")

    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def _top_words(features, coef_tfidf):
    ivocab = features.get('_ivocab')
    if ivocab is None:
        ivocab = features['_ivocab'] = {v: k for k, v in features['vocab'].items()}
    c = np.asarray(coef_tfidf)
    if len(c) > 120:  # only the ends are needed: no sort of the whole vocabulary
        top = np.argpartition(-c, 39)[:40]
        bottom = np.argpartition(c, 19)[:20]
        sortix = np.concatenate(
            [top[np.argsort(-c[top], kind='stable')], bottom[np.argsort(-c[bottom], kind='stable')]]
        )
    else:
        full = np.argsort(-c)
        sortix = np.concatenate([full[:40], full[-20:]])
    return [{'word': ivocab[ix], 'weight': float(c[ix])} for ix in sortix]


SKETCH_TOP = 5000  # the scores of this many best papers are kept exactly, for "top 0.01%"
SKETCH_QUANTILES = 1001  # and this many quantiles of all scores for the rest
SKETCH_STRIDE = 4  # estimated from every 4th paper's score


# two-stage ranking: a model's score is mostly decided by its embedding part, so a rough pass over the
# embeddings as int8 finds the COARSE_K papers worth scoring exactly; the rest of the corpus is never read
# (168 MB instead of 1.1 GB on 657k papers). The index keeps every dimension (a PCA rotation, so each
# int8 scale fits its spread), nothing is cut: with 64 or 96 principal directions, papers on topics with
# little variance in the corpus lost their neighbours (an astronomy paper kept 45 of its top 100; on the
# 100 papers lying least inside the first 96 directions, 96 dims kept as few as 85). With all 256 on 657k
# papers (eval.py shortlist: 200 random papers, 136 of rare categories, 34 small tags on rare topics, the
# 100 least-captured papers, 60 real profiles) the exact top 25 was always kept and the top 100 99-100,
# already at 8k; an index fitted on the oldest 80% of papers only did the same (new topics need no refit)
COARSE_DIMS = 256
COARSE_K = 12000
COARSE_MIN = 100000  # fewer papers than this (a short time window) are scored exactly, all of them
# the quantiles of the sketch come from every 128th paper, scored exactly (~0.7 points off at the median)
SKETCH_SAMPLE = 128


def coarse_index(x_emb, mask=None, n_sample=50000):
    """
    (projection, index, scale): the top COARSE_DIMS principal directions of the embeddings, every
    paper's coordinates on them as int8, and the scale of each dimension (coordinate = int8 * scale)
    """
    e = np.asarray(x_emb)
    pool = np.arange(len(e)) if mask is None else np.flatnonzero(np.asarray(mask, dtype=bool))
    rows = np.sort(np.random.default_rng(0).choice(pool, size=min(len(pool), n_sample), replace=False))
    sample = np.asarray(e[rows], dtype=np.float64)
    vt = np.linalg.svd(sample - sample.mean(axis=0), full_matrices=False)[2]
    proj = np.ascontiguousarray(vt[: min(COARSE_DIMS, len(vt))].T, dtype=np.float32)
    # the scale per dimension from the sample (rarer values beyond it are clipped: only the rough pass sees them)
    scale = (np.abs(sample.astype(np.float32) @ proj).max(axis=0) / 127).astype(np.float32)
    scale[scale == 0] = 1.0
    out = np.empty((len(e), proj.shape[1]), dtype=np.int8)
    for i in range(0, len(e), 65536):  # in chunks: no float copy of all embeddings
        f = np.asarray(e[i : i + 65536], dtype=np.float32) @ proj / scale
        out[i : i + 65536] = np.clip(np.round(f), -127, 127)
    return proj, out, scale


def coarse_query(features, m):
    """the rough pass's weights for model m (scores = x_coarse @ them), None when it can't take one"""
    if features.get('x_coarse') is None or features.get('coarse_scale') is None or len(m['parts']) != 1:
        return None
    p = m['parts'][0]
    if p['feats'] == 'emb':
        we = p['coef']
    elif p['feats'] == 'concat':
        we = p['coef'][features['x'].shape[1] :] * np.float32(m['alpha'])
    else:
        return None
    return features['coarse_proj'].T @ np.asarray(we, dtype=np.float32)


def shortlist(features, m, rows, ok, k=None, n_ok=None):
    """
    positions (into rows: None/slice for all/a range, else an index array) of the papers worth scoring
    exactly: the k best of the rough pass among those where ok. None if there is no rough pass for m
    or too few papers for it to pay
    """
    k = k or COARSE_K
    q = coarse_query(features, m)
    if q is None or (n_ok if n_ok is not None else int(np.count_nonzero(ok))) < max(COARSE_MIN, 2 * k):
        return None
    return scoring.rough_top(features, q, rows, ok, k)


def _scorable(features, feats):
    """
    (mask, count, sample) of the papers a model on feats ranks, per features (computed once): the mask
    as bool, and every SKETCH_SAMPLE-th of them copied into a small features dict of their own, so
    scoring the sample for the sketch reads contiguous rows instead of 10k scattered ones
    """
    cache = features.setdefault('_scorable', {})
    key = ('tfidf' if feats == 'tfidf' else 'emb', id(features['pids']), SKETCH_SAMPLE)
    if key not in cache:
        ok = usable(features, feats)
        okm = np.ones(len(features['pids']), dtype=bool) if ok is None else np.ascontiguousarray(ok, dtype=bool)
        rows = np.flatnonzero(okm)[::SKETCH_SAMPLE]
        sample = {'x': features['x'][rows], 'pids': [features['pids'][r] for r in rows]}
        if features.get('x_emb') is not None:
            sample['x_emb'] = np.ascontiguousarray(features['x_emb'][rows], dtype=np.float32)
        return cache.setdefault(key, (okm, int(okm.sum()), sample))
    return cache[key]


def _quantiles(x):
    """np.quantile(x, linspace(0, 1, SKETCH_QUANTILES)) (its linear method), from one sort: numpy's
    partition with 1001 split points took 9 ms on 5k numbers"""
    xs = np.sort(np.asarray(x, dtype=np.float64))
    return np.interp(np.linspace(0, len(xs) - 1, SKETCH_QUANTILES), np.arange(len(xs)), xs)


def _sketch(m, ranked, n):
    """what pct() needs: the exact top scores, quantiles of all, and how many papers they are among"""
    k = min(SKETCH_TOP, len(ranked))
    top = ranked[np.argpartition(-ranked, k - 1)[:k]]
    m['top'] = np.sort(top)[::-1].copy()  # best first
    m['n'] = n


def fingerprint(pos_pids, neg_pids=()):
    """names a training set, the same in every process (unlike hash()): the key of a cached model"""
    pos = sorted(set(pos_pids))
    neg = sorted(set(neg_pids) - set(pos))
    return hashlib.sha1(('\n'.join(pos) + '\n--\n' + '\n'.join(neg)).encode()).hexdigest()


def fit(features, pos_pids, neg_pids=(), feats='auto', model='auto', C=None, sketch=True, scores=True, **kwargs):
    """
    Trains the model for these positives (and downvotes) and returns (m, scores): m is a
    plain dict that apply() scores any papers with, so it can be cached and stored, and
    scores are those of all papers in the order of features['pids']. (None, None) without
    positives. m holds the tfidf words with the most positive / negative weight ('words',
    empty if no tfidf model was trained) and, with sketch, what pct() needs for "top x%"
    """
    opts = dict(DEFAULTS)
    opts.update({k: v for k, v in kwargs.items() if v is not None})
    feats = resolve_feats(features, feats)
    model = resolve_model(features, model)

    ptoi = features.get('ptoi') or {p: i for i, p in enumerate(features['pids'])}
    pos = np.array(sorted({ptoi[p] for p in pos_pids if p in ptoi}), dtype=np.int64)
    neg = np.array(sorted({ptoi[p] for p in neg_pids if p in ptoi} - set(pos.tolist())), dtype=np.int64)
    if len(pos) == 0:
        return None, None
    # papers still waiting for an embedding have zero rows there: as training examples they would teach
    # the model that a zero embedding is what the tag likes (a "similar to" a brand-new paper came out
    # random). they are left out; if no liked paper has one yet, the model goes by the words alone
    ok = usable(features, feats)
    if ok is not None:
        if not ok[pos].any():
            feats = 'tfidf'
        else:
            pos, neg = pos[ok[pos]], neg[ok[neg]]

    # deterministic random negatives for a given set of positives, so reloading
    # the page does not reshuffle the ranking
    seed = zlib.crc32(pos.tobytes())

    def C_for(f):
        return C if C is not None else DEFAULT_C[(model, f)]

    # the score is sum(w * (raw - mu) / sd) over the parts: one part scaled by w, or for
    # fusion each model's score z-normalized over all papers and mixed
    if feats == 'fusion':
        w = opts['fusion_w']
        parts = []
        for f, wf in (('emb', w), ('tfidf', 1 - w)):
            coef, b = _fit(features, f, 1.0, pos, neg, model, C_for(f), opts, seed)
            raw = _decision(features, f, 1.0, coef, np.float64(b))
            if usable(features, 'emb') is not None:
                raw = raw[usable(features, 'emb')]  # z-scores over the papers that get ranked
            parts.append(
                {'feats': f, 'coef': coef, 'b': b, 'w': wf, 'mu': float(raw.mean()), 'sd': float(raw.std() + 1e-12)}
            )
        words = _top_words(features, parts[1]['coef'])
    else:
        coef, b = _fit(features, feats, opts['alpha'], pos, neg, model, C_for(feats), opts, seed)
        # svm: keep the original score scale
        parts = [{'feats': feats, 'coef': coef, 'b': b, 'w': 100.0 if model == 'svm' else 1.0, 'mu': 0.0, 'sd': 1.0}]
        n_vocab = features['x'].shape[1]
        words = _top_words(features, coef[:n_vocab]) if feats in ('tfidf', 'concat') else []
    m = {'feats': feats, 'model': model, 'alpha': opts['alpha'], 'parts': parts, 'words': words}
    if sketch and not scores:
        # scores=False: the caller only wants the model, so the sketch comes from the rough pass (the
        # exact top among its shortlist) and a fixed sample of papers, instead of scoring every paper
        okm, n_ok, sample = _scorable(features, feats)
        cand = shortlist(features, m, None, okm, n_ok=n_ok)
        if cand is not None:
            exact = scoring.exact(features, m, cand)
            _sketch(m, exact, n_ok)
            m['quantiles'] = _quantiles(scoring.exact(sample, m, None))
            # the shortlist's exact scores, for the ranking right after (serve.get_model takes it out of m)
            m['_shortlist'] = (cand, exact)
            return m, None
    s = apply(features, m)
    if sketch:
        ok = usable(features, feats)
        ranked = s if ok is None else s[ok]  # "top x%" among the papers that get ranked
        k = min(SKETCH_TOP, len(ranked))
        top = ranked[np.argpartition(-ranked, k - 1)[:k]]
        m['top'] = np.sort(top)[::-1].copy()  # best first
        # ascending; from every SKETCH_STRIDE-th paper: the "top x%" beyond the exact top moves by
        # ~0.1 points, and the full partition took a sixth of a fit
        m['quantiles'] = _quantiles(ranked[::SKETCH_STRIDE])
        m['n'] = len(ranked)
    return m, s


def apply(features, m, rows=None):
    """the scores of model m (see fit) for the papers in rows: all (None), a slice or an index array"""
    s = None
    for p in m['parts']:
        # the intercept as a float64 scalar, which makes the scores float64 as they always were
        raw = _decision(features, p['feats'], m['alpha'], p['coef'], np.float64(p['b']), rows)
        v = p['w'] * ((raw - p['mu']) / p['sd'])
        s = v if s is None else s + v
    return s


def pct(m, scores):
    """
    where each of these scores lands among all papers, as a fraction (0.003 = top 0.3%), from
    m's sketch: exact among the best SKETCH_TOP papers, interpolated from quantiles below them
    """
    scores = np.asarray(scores, dtype=np.float64)
    top, n = m['top'], m['n']
    higher = np.searchsorted(-top, -scores, side='left').astype(np.float64)  # best papers above each
    below = scores < top[-1]
    if below.any():
        frac = np.interp(scores[below], m['quantiles'], np.linspace(0, 1, len(m['quantiles'])))
        higher[below] = np.maximum(len(top), np.round((1 - frac) * n))
    return ((higher + 1) / n).tolist()


def score(features, pos_pids, neg_pids=(), feats='auto', model='auto', C=None, **kwargs):
    """
    Returns (scores, words): the score of every paper, as an array in the order of
    features['pids'] (None without positives), and the tfidf words with the most
    positive / negative weight (empty if no tfidf model was trained). Cheaper than rank()
    when only some papers are wanted: sorting 465k pids into a list takes longer than the fit
    """
    m, s = fit(features, pos_pids, neg_pids, feats, model, C, sketch=False, **kwargs)
    return (None, []) if m is None else (s, m['words'])


def rank(features, pos_pids, neg_pids=(), feats='auto', model='auto', C=None, **kwargs):
    """
    Returns (pids, scores, words): all papers sorted by score, and the tfidf words
    with the most positive / negative weight (empty if no tfidf model was trained).
    """
    s, words = score(features, pos_pids, neg_pids, feats, model, C, **kwargs)
    if s is None:
        return [], [], []
    pids = features['pids']
    sortix = np.argsort(-s)
    return [pids[ix] for ix in sortix], s[sortix].tolist(), words


def holdout_ranks(features, pos_pids, neg_pids=(), folds=5, **kwargs):
    """
    how well each liked paper fits its tag: {pid: rank fraction}, where 0.004 means the
    paper lands in the top 0.4% of all papers when ranked by a model trained on the
    tag's *other* papers (k-fold, so `folds` fits instead of one per paper). papers the
    rest of the tag doesn't predict are mis-tagged or a side topic that a tag of its own
    would serve better. needs at least `folds` papers
    """
    ptoi = features['ptoi']
    # only papers the model can score, compared with those: one still waiting for its embedding would
    # look like a misfit (its score lacks the embedding part)
    ok = usable(features, resolve_feats(features, kwargs.get('feats')))
    pos = sorted({p for p in pos_pids if p in ptoi and (ok is None or ok[ptoi[p]])})
    if len(pos) < max(folds, 2):
        return {}
    order = random.Random(zlib.crc32(','.join(pos).encode())).sample(pos, len(pos))
    out = {}
    for k in range(folds):
        test = set(order[k::folds])
        s, _ = score(features, [p for p in pos if p not in test], neg_pids, **kwargs)
        ranked = s if ok is None else s[ok]
        for p in test:
            out[p] = (int((ranked > s[ptoi[p]]).sum()) + 1) / len(ranked)  # its place, without sorting
    return out


def warm(features):
    """
    makes what the first default fit on these features builds lazily (the fixed random papers, the native
    solver's layout of them, the sketch's sample, the word list), and reads the rough pass's index into
    the page cache, by fitting one throwaway model: serve.py's warm-up thread calls it once per features
    version, so no request after compute.py's swap pays for it
    """
    ok = usable(features, resolve_feats(features, 'auto'))
    rows = np.flatnonzero(ok) if ok is not None else np.arange(len(features['pids']))
    if len(rows):
        fit(features, [features['pids'][int(rows[-1])]], scores=False)
