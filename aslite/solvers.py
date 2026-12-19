"""
The solvers rank.py trains its models with, each behind one function, so a faster implementation can
replace one without touching the ranking code. logreg() has two backends with the same result (L2
logistic regression has a single optimum; both stop at the same tolerance):

- native: aslite/native/fastlr.c, liblinear's dual coordinate descent in C, reading the training rows
  straight from the corpus arrays. ~2x faster than sklearn per fit (single-threaded, 657k papers).
- sklearn: LogisticRegression(solver='liblinear', dual=True), the reference and the fallback.

RANK_SOLVER picks one: auto (native when it is built, else sklearn), native (fail without it), sklearn.
"""

import os
import threading

import numpy as np

from aslite import native

SOLVER = os.environ.get('RANK_SOLVER', 'auto')
# stop tolerance (sklearn's tol; its default is 1e-4). on 10 training sets of the 657k-paper corpus,
# 2e-2 kept the top 25 identical and in order and 99-100 of the top 100 against 3e-3, with ~25% fewer
# passes; 5e-2 began to reorder the top 25
TOL = 2e-2
MAX_ITER = 1000
_prepared_lock = threading.Lock()


def backend():
    """the backend logreg() uses now: 'native' or 'sklearn'"""
    if SOLVER == 'sklearn':
        return 'sklearn'
    if native.load('fastlr') is not None:
        return 'native'
    if SOLVER == 'native':
        raise RuntimeError("RANK_SOLVER=native but aslite/native isn't built: python aslite/native/build.py")
    return 'sklearn'


def logreg(features, feats, alpha, rows, y, weight, C, seed=0, background=None):
    """
    trains L2-regularized logistic regression on the corpus rows `rows` of the feature set `feats`
    (tfidf, emb, concat; the embedding block scaled by alpha), labels y (1 / 0), sample weights `weight`
    (the loss of row i counts C * weight[i]); returns (coef as float32 over the feats' columns, intercept).
    background: (rows, skip, weight) more training rows, all labeled 0 with this one weight, except those
    flagged in skip; a fixed array per features (rank.background), which the native backend lays out once
    """
    if backend() == 'native':
        return _native(features, feats, alpha, rows, y, weight, C, seed, background)
    if background is not None:
        bg, skip, bw = background
        bg = bg[~skip]
        rows, y = np.concatenate([rows, bg]), np.concatenate([y, np.zeros(len(bg))])
        weight = np.concatenate([weight, np.full(len(bg), bw)])
    return _sklearn(features, feats, alpha, rows, y, weight, C)


def _sklearn(features, feats, alpha, rows, y, weight, C):
    from sklearn.linear_model import LogisticRegression

    from aslite.rank import _rows

    # the dual visits rows in random order: seeded, so a training set always gives the very same model
    clf = LogisticRegression(C=C, solver='liblinear', max_iter=MAX_ITER, tol=TOL, dual=True, random_state=0)
    clf.fit(_rows(features, feats, alpha, rows), y, sample_weight=weight)
    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def _arr(a, dtype):
    """a C-contiguous array of dtype: the corpus' own memory-mapped array when it already is one"""
    return np.ascontiguousarray(a, dtype=dtype)


def _lib():
    import ctypes as c

    lib = native.load('fastlr')
    if not getattr(lib, '_typed', False):
        P = c.c_void_p
        lib.fastlr_train.argtypes = [P, P, P, c.c_int, c.c_int, P, c.c_int, c.c_float,
                                     P, P, P, c.c_int, P, P, c.c_double, c.c_double,
                                     c.c_double, c.c_int, c.c_uint32, P, P]  # fmt: skip
        lib.fastlr_train.restype = c.c_int
        lib.fastlr_set_new.argtypes = [P, P, P, c.c_int, c.c_int, P, c.c_int, c.c_float, P, c.c_int]
        lib.fastlr_set_new.restype = P
        lib.fastlr_set_free.argtypes = [P]
        lib._typed = True
    return lib


def _blocks(features, feats):
    """(arrays to hand over, nt, d, ptr64) of the feature set: the corpus' own arrays where they fit"""
    nt = d = ptr64 = 0
    data = indices = indptr = emb = None
    if feats in ('tfidf', 'concat'):
        x = features['x']
        nt = x.shape[1]
        data, indices = _arr(x.data, np.float32), _arr(x.indices, np.int32)
        indptr = x.indptr if x.indptr.dtype in (np.int32, np.int64) else x.indptr.astype(np.int64)
        indptr = np.ascontiguousarray(indptr)
        ptr64 = int(indptr.dtype == np.int64)
    if feats in ('emb', 'concat'):
        emb = _arr(features['x_emb'], np.float32)
        d = emb.shape[1]
    if feats not in ('tfidf', 'emb', 'concat'):
        raise ValueError(feats)
    return (data, indices, indptr, emb), nt, d, ptr64


class _Set:
    """a prepared background set in native memory, freed with this object (when its features go)"""

    def __init__(self, lib, handle):
        self.lib, self.handle = lib, handle

    def __del__(self):
        if self.handle:
            self.lib.fastlr_set_free(self.handle)
            self.handle = None


def _prepared(features, feats, alpha, bg):
    """the native set of background rows bg for these features and feats: made once, kept in the features dict"""
    sets = features.setdefault('_lr_sets', {})
    key = (feats, float(alpha), id(bg), len(bg))
    if key in sets:
        return sets[key][0].handle
    with _prepared_lock:  # two threads making it at once: the second one's set replaced the first one's,
        # whose __del__ freed its native memory while the first thread's fastlr_train still read it
        if key not in sets:
            lib = _lib()
            (data, indices, indptr, emb), nt, d, ptr64 = _blocks(features, feats)
            bg64 = _arr(bg, np.int64)
            p = lambda a: None if a is None else a.ctypes.data  # noqa: E731
            handle = lib.fastlr_set_new(
                p(data), p(indices), p(indptr), ptr64, nt, p(emb), d, float(alpha), bg64.ctypes.data, len(bg64)
            )
            if not handle:
                raise MemoryError('fastlr_set_new')
            sets[key] = (_Set(lib, handle), bg)  # bg too: its id stays unique while the set lives
    return sets[key][0].handle


def _native(features, feats, alpha, rows, y, weight, C, seed, background):
    lib = _lib()
    keep = []  # every array handed over stays referenced until the call returns
    ptr = lambda a: keep.append(a) or a.ctypes.data  # noqa: E731
    alpha = float(alpha if feats == 'concat' else 1.0)  # alpha scales concat's block only
    (data, indices, indptr, emb), nt, d, ptr64 = _blocks(features, feats)
    rows = _arr(rows, np.int64)
    yy = _arr(np.where(np.asarray(y) > 0, 1.0, -1.0), np.float64)
    cw = _arr(C * np.asarray(weight, dtype=np.float64), np.float64)
    handle, skip, cw_bg = None, None, 0.0
    if background is not None:
        bg, skip_mask, bw = background
        handle = _prepared(features, feats, alpha, bg)
        skip = _arr(skip_mask, np.uint8)
        cw_bg = C * float(bw)
    w = np.zeros(nt + d, dtype=np.float32)
    b = np.zeros(1, dtype=np.float64)
    passes = lib.fastlr_train(
        ptr(data) if nt else None, ptr(indices) if nt else None, ptr(indptr) if nt else None, ptr64, nt,
        ptr(emb) if d else None, d, alpha,
        ptr(rows), ptr(yy), ptr(cw), len(rows),
        handle, ptr(skip) if skip is not None else None, -1.0, cw_bg,
        TOL, MAX_ITER, int(seed) & 0xFFFFFFFF or 1, ptr(w), ptr(b),
    )  # fmt: skip
    if passes < 0:
        raise MemoryError('fastlr_train')
    return w, float(b[0])
