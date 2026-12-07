"""
The two steps of a two-stage ranking (rank.shortlist), each behind one function so a faster
implementation can replace one without touching rank.py, like aslite/solvers.py for training:

- rough_top: the rough pass over the int8 index (x_coarse, the embeddings shrunk by PCA, see
  rank.coarse_index), picking the shortlist.
- exact: the exact scores of given rows (what rank.apply gives for them).

Backends: native (aslite/native/fastscore.c: one pass without sorting, AVX2 where the CPU has it; reads
ahead in the scattered rows) or numpy. RANK_SCORER picks one: auto (native when built), native, numpy.
"""

import ctypes as c
import os

import numpy as np

from aslite import native

SCORER = os.environ.get('RANK_SCORER', 'auto')


def backend():
    if SCORER == 'numpy':
        return 'numpy'
    if native.load('fastscore') is not None:
        if not getattr(native.load('fastscore'), '_typed', False):
            _type(native.load('fastscore'))
        return 'native'
    if SCORER == 'native':
        raise RuntimeError("RANK_SCORER=native but aslite/native isn't built: python aslite/native/build.py")
    return 'numpy'


def _type(lib):
    P = c.c_void_p
    lib.fastscore_rough_top.argtypes = [P, c.c_int, c.c_int64, c.c_int64, P, P, c.c_int64, P, c.c_int64]
    lib.fastscore_rough_top.restype = c.c_int64
    lib.fastscore_rows.argtypes = [P, P, P, c.c_int, c.c_int, P, c.c_int, c.c_float, P, P, c.c_double,
                                   P, c.c_int64, P]  # fmt: skip
    lib._typed = True


def rough_top(features, q, rows, ok, k):
    """
    positions (sorted) of about the k best papers of the rough pass with weights q (one per index
    dimension) among those where ok, a bool per row of rows (None: all papers, a slice: a range, else
    an index array). at least k when ok has that many
    """
    x8, scale = features['x_coarse'], features['coarse_scale']
    qs = np.asarray(q, dtype=np.float32) * scale  # the index's per-dimension scale folded into the query
    n_all = x8.shape[0]
    contiguous = rows is None or (isinstance(rows, slice) and rows.step in (None, 1))
    if backend() == 'native' and contiguous and x8.flags['C_CONTIGUOUS']:
        lo, hi = (0, n_all) if rows is None else (rows.start or 0, n_all if rows.stop is None else rows.stop)
        q8 = np.round(qs / (np.abs(qs).max() or 1.0) * 127).astype(np.int8)
        okb = ok.view(np.uint8) if ok.dtype == bool and ok.flags['C_CONTIGUOUS'] else np.ascontiguousarray(ok, np.uint8)
        cap = min(hi - lo, 2 * k + 65536)
        out = np.empty(max(cap, 1), dtype=np.int64)
        m = native.load('fastscore').fastscore_rough_top(
            x8.ctypes.data, x8.shape[1], lo, hi, okb.ctypes.data, q8.ctypes.data, k, out.ctypes.data, cap
        )
        if m < 0:
            raise MemoryError('fastscore_rough_top')
        return out[:m].copy()
    # numpy: the index in chunks as float32 (no full-size float copy)
    sel = np.arange(n_all)[rows] if rows is not None else None
    rough = np.empty(n_all if sel is None else len(sel), dtype=np.float32)
    for i in range(0, len(rough), 65536):
        part = x8[i : i + 65536] if sel is None else x8[sel[i : i + 65536]]
        rough[i : i + 65536] = part.astype(np.float32) @ qs
    cand = np.flatnonzero(ok)
    if len(cand) > k:
        cand = cand[np.argpartition(-rough[cand], k - 1)[:k]]
        cand.sort()
    return cand


def exact(features, m, rows):
    """model m's scores of the papers in rows (an index array; None: all of them), as rank.apply gives them"""
    from aslite.rank import apply

    rows = np.arange(features['x'].shape[0]) if rows is None else rows
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    p = m['parts'][0] if len(m['parts']) == 1 else None
    if p is None or p['feats'] not in ('tfidf', 'emb', 'concat') or backend() != 'native':
        return apply(features, m, rows)
    lib = native.load('fastscore')
    feats, coef = p['feats'], np.asarray(p['coef'], dtype=np.float32)
    nt = d = 0
    data = indices = indptr = emb = None
    wt = we = coef
    if feats in ('tfidf', 'concat'):
        x = features['x']
        nt = x.shape[1]
        data, indices = np.ascontiguousarray(x.data, np.float32), np.ascontiguousarray(x.indices, np.int32)
        indptr = np.ascontiguousarray(x.indptr if x.indptr.dtype in (np.int32, np.int64) else x.indptr.astype(np.int64))
        wt = np.ascontiguousarray(coef[:nt])
    if feats in ('emb', 'concat'):
        emb = np.ascontiguousarray(features['x_emb'], np.float32)
        d = emb.shape[1]
        we = np.ascontiguousarray(coef[nt:])
    alpha = float(m['alpha']) if feats == 'concat' else 1.0
    out = np.empty(len(rows), dtype=np.float64)
    lib.fastscore_rows(
        data.ctypes.data if nt else None, indices.ctypes.data if nt else None, indptr.ctypes.data if nt else None,
        int(nt and indptr.dtype == np.int64), nt, emb.ctypes.data if d else None, d, alpha,
        wt.ctypes.data if nt else None, we.ctypes.data if d else None, float(p['b']),
        rows.ctypes.data, len(rows), out.ctypes.data,
    )  # fmt: skip
    return p['w'] * ((out - p['mu']) / p['sd'])
