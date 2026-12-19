"""
Dense embeddings of paper titles + abstracts.

Two backends, picked by the model string:

- "st:<huggingface model>"  runs locally with sentence-transformers, e.g.
      st:BAAI/bge-small-en-v1.5      (33M params, fast on CPU)
      st:google/embeddinggemma-300m
      st:google/embeddinggemma-2     (270M text-only, Oct 2026; ~1 paper/s on 6 CPU cores)
      st:Qwen/Qwen3-Embedding-0.6B   (better, but slow on a small CPU box)
- "api:<model name>"        calls any OpenAI-compatible /v1/embeddings endpoint,
      configured with the env vars EMBED_API_BASE and EMBED_API_KEY. This also
      covers a local Ollama server (EMBED_API_BASE=http://localhost:11434/v1),
      which keeps torch off a small server entirely.

Embeddings are cached per paper in data/embeddings.sqlite, keyed by model name, so
the periodic compute.py run only embeds papers that are new since last time.
"""

import os
import json
import time
import urllib.request

import numpy as np

from aslite.db import EmbeddingCache


# per-model settings for sentence-transformers models that need more than the defaults:
#   text_format     how title + abstract are put together (some models are trained with prefixes)
#   config_kwargs   passed to the HF config, e.g. to skip loading unused encoders
#   max_seq_length  cap on input tokens; abstracts fit in 512 and long contexts cost CPU time
ST_MODEL_CONFIGS = {
    # multimodal, but text-only loading drops the vision/audio encoders (740M -> 270M params).
    # documents with a title are trained with this prefix, see the model card
    'google/embeddinggemma-2': dict(
        text_format='title: {title} | text: {summary}',
        config_kwargs={'vision_config': None, 'audio_config': None},
        max_seq_length=512,
    ),
}


def paper_text(p, text_format='{title}\n\n{summary}'):
    """the text we embed for a paper: title and abstract, whitespace-normalized"""
    title = ' '.join(p['title'].split())
    summary = ' '.join(p['summary'].split())
    return text_format.format(title=title, summary=summary)


class SentenceTransformerBackend:
    def __init__(self, name):
        import torch  # lazy: torch is heavy
        from sentence_transformers import SentenceTransformer

        cfg = ST_MODEL_CONFIGS.get(name, {})
        self.text_format = cfg.get('text_format', '{title}\n\n{summary}')
        # some models default to bfloat16, which is many times slower on most CPUs
        dtype = torch.float32 if not torch.cuda.is_available() else 'auto'
        self.model = SentenceTransformer(
            name, trust_remote_code=False, model_kwargs={'dtype': dtype}, config_kwargs=cfg.get('config_kwargs')
        )
        if 'max_seq_length' in cfg:
            self.model.max_seq_length = cfg['max_seq_length']

    def encode(self, texts):
        import torch

        try:
            x = self.model.encode(
                texts, batch_size=len(texts), normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
            )
        except torch.OutOfMemoryError:
            # batches are sorted by length, so the last ones are the biggest: rather than
            # crash near the end of a long run, split the batch and try the halves
            if len(texts) == 1:
                raise
            torch.cuda.empty_cache()
            mid = len(texts) // 2
            print(f"  out of GPU memory on a batch of {len(texts)}, splitting it")
            return np.concatenate([self.encode(texts[:mid]), self.encode(texts[mid:])])
        return x.astype(np.float32)


class APIBackend:
    def __init__(self, name):
        self.name = name
        self.base = os.environ.get('EMBED_API_BASE', 'https://api.openai.com/v1').rstrip('/')
        self.key = os.environ.get('EMBED_API_KEY', '')
        self.text_format = '{title}\n\n{summary}'

    def encode(self, texts):
        body = json.dumps({'model': self.name, 'input': texts}).encode('utf-8')
        headers = {'Content-Type': 'application/json'}
        if self.key:
            headers['Authorization'] = 'Bearer ' + self.key
        req = urllib.request.Request(self.base + '/embeddings', data=body, headers=headers)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read())
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"embedding API error ({e}), retrying...")
                time.sleep(2**attempt)
        rows = sorted(data['data'], key=lambda d: d['index'])
        x = np.array([r['embedding'] for r in rows], dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        return x


def get_backend(model):
    kind, _, name = model.partition(':')
    if kind == 'st':
        return SentenceTransformerBackend(name)
    if kind == 'api':
        return APIBackend(name)
    raise ValueError(f"model must look like 'st:<hf model>' or 'api:<model>', got {model!r}")


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)  # zero rows stay zero


def _project(pca):
    """the rows' final form: unit length, then (with a PCA) its directions, unit length again"""
    if pca is None or pca.get('components') is None:
        return unit
    mean, comp = pca['mean'], pca['components']

    def transform(v):  # what sklearn's PCA.transform does (no whitening), on its saved arrays
        return unit(((unit(v) - mean) @ comp.T).astype(np.float32))

    return transform


def _reusable(prev, model, dims, n_have, refit_days, refit_growth):
    """why the PCA of the last features can't be kept ('' if it can)"""
    pca = (prev or {}).get('emb_pca')
    if prev is None or prev.get('x_emb') is None or not pca:
        return 'there are no earlier embedding rows to build on'
    if pca.get('model') != model or pca.get('dims') != dims:
        return 'the model or the dimensions changed'
    if dims and pca.get('components') is None:
        return 'there were too few papers for it last time'
    if refit_days is not None and time.time() - pca.get('fit_time', 0) > refit_days * 86400:
        return f'it is over {refit_days} days old'
    if refit_growth is not None and n_have > pca.get('fit_n', 0) * (1 + refit_growth):
        return 'many more papers have embeddings now'
    return ''


def embed_papers(
    pids,
    pdb,
    model,
    batch_size=64,
    log_every=1000,
    budget=None,
    dims=0,
    pca_sample=50000,
    prev=None,
    refit_days=None,
    refit_growth=None,
):
    """
    Returns (x, have, pca): an (len(pids), d) float32 matrix of unit-norm embeddings aligned with
    pids, which rows have one, and the PCA they were made with (to save with the features, see prev).
    With dims, they are reduced to that many dimensions with a PCA fitted on a random sample of
    pca_sample papers, chunk by chunk as they are read. Only papers missing from the cache for this
    model are embedded, for at most `budget` seconds (None: all of them, 0: none, use the cache as
    it is; embed_daemon.py fills it slowly). Rows without an embedding are zero; x is None if no
    paper has one yet.

    prev: the last features. Their PCA is kept (until it is refit_days old, or refit_growth more
    papers have an embedding than it was fitted on), and then a paper's row depends on its cached
    vector alone: rows of papers that had one are taken over, and only papers that got one since
    are read from the cache (reading all of it and fitting the PCA again took ~10-40 s a run).
    A cached vector never changes (put only adds missing papers, merge keeps existing ones)
    """
    with EmbeddingCache(model) as cache:
        cached = cache.pids()
        missing = [pid for pid in pids if pid not in cached]
        print(f"embeddings for {model}: {len(pids) - len(missing)} cached, {len(missing)} missing")
        if missing and budget != 0:
            backend = get_backend(model)
            texts = {pid: paper_text(p, backend.text_format) for pid, p in pdb.get_many(missing).items()}
            # batches get padded to their longest text, so group similar lengths together;
            # on CPU this saves about a third of the compute
            missing.sort(key=lambda pid: len(texts[pid]))
            t0 = time.time()
            for i in range(0, len(missing), batch_size):
                if budget is not None and time.time() - t0 > budget:
                    print(f"  embedding budget of {budget}s used up, {len(missing) - i} left for later")
                    break
                batch = missing[i : i + batch_size]
                # put() zips strictly: a backend returning the wrong count must not misalign the cache
                cache.put(batch, backend.encode([texts[pid] for pid in batch]))
                cached.update(batch)
                done = i + len(batch)
                if done % log_every < batch_size or done == len(missing):
                    rate = done / max(time.time() - t0, 1e-6)
                    print(f"  embedded {done}/{len(missing)} ({rate:.1f} papers/s)")
        cached = [p for p in pids if p in cached]  # in pids' order
        why = _reusable(prev, model, dims, len(cached), refit_days, refit_growth)
        if not why:
            return (*_update(prev, pids, cached, cache), prev['emb_pca'])
        if prev is not None:
            print(f"fitting the embedding PCA again: {why}")
        pca = {'model': model, 'dims': dims, 'mean': None, 'components': None, 'fit_n': len(cached)}
        pca['fit_time'] = time.time()
        if dims:
            # Scholar Inbox found 256 PCA dims lose ~nothing for recommendation, while making
            # the per-request classifier faster and the file smaller
            rng = np.random.default_rng(0)
            ordered = sorted(cached)
            sample = [ordered[i] for i in rng.permutation(len(ordered))[:pca_sample]]
            xs = unit(cache.vectors(sample)) if sample else None
            if xs is not None and len(xs) > dims and dims < xs.shape[1]:
                from sklearn.decomposition import PCA

                fit = PCA(n_components=dims, random_state=0).fit(xs)
                print(f"PCA to {dims} dims keeps {fit.explained_variance_ratio_.sum():.1%} of variance")
                pca['mean'] = np.asarray(fit.mean_, dtype=np.float32)
                pca['components'] = np.asarray(fit.components_, dtype=np.float32)
        x, have = cache.matrix(pids, partial=True, transform=_project(pca))
    return x, have, pca


def _update(prev, pids, cached, cache, chunk=20000):
    """(x, have) with the last features' PCA: their rows where they had one, the rest from the cache"""
    transform = _project(prev['emb_pca'])
    old_x, ptoi = prev['x_emb'], prev['ptoi']
    old_have = prev.get('emb_mask')
    old_have = np.ones(len(prev['pids']), dtype=bool) if old_have is None else np.asarray(old_have, dtype=bool)
    ix = {p: i for i, p in enumerate(pids)}
    have = np.zeros(len(pids), dtype=bool)
    have[[ix[p] for p in cached]] = True
    src = np.array([ptoi.get(p, -1) for p in pids], dtype=np.int64)
    src[src >= 0] = np.where(old_have[src[src >= 0]], src[src >= 0], -1)
    src[~have] = -1  # (a vector gone from the cache is gone here too)
    x = np.zeros((len(pids), old_x.shape[1]), dtype=np.float32)
    keep = np.flatnonzero(src >= 0)
    for i in range(0, len(keep), 65536):  # in chunks: no second copy of the old matrix
        rows = keep[i : i + 65536]
        x[rows] = old_x[src[rows]]
    new = [pids[i] for i in np.flatnonzero(have & (src < 0))]
    print(f"embedding rows: {len(keep)} kept, {len(new)} new")
    for i in range(0, len(new), chunk):
        part = new[i : i + chunk]
        x[[ix[p] for p in part]] = transform(cache.vectors(part))  # every one is cached: same order
    return (x if have.any() else None), have
