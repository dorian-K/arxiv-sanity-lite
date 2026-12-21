# Arxiv Resanity

**Try it: [sanity.dorianko.ch](https://sanity.dorianko.ch)**

A fork of Andrej Karpathy's [arxiv-sanity-lite](https://github.com/karpathy/arxiv-sanity-lite). Save papers you like into tags, one per topic, and it ranks new arXiv papers against each tag.

![Recommendations with AI summaries](docs/home.jpg)

What it adds:
- better recommendations from embeddings, tested on real user ratings ([below](#does-it-rank-better));
- 👎 "not for this tag", to teach a tag what it isn't about;
- short AI summaries of each paper (problem, approach, result, caveat);
- a weekly email digest with one-click ratings;
- a citation graph per paper or tag;
- offline reading: your reading list and its PDFs on your phone;
- papers from ACL, PMLR, NeurIPS, CVF, Interspeech and OpenReview, added by link;
- whether a paper is under review or accepted on OpenReview (ICLR, TMLR, ...), with its reviewers' ratings;
- an MCP server, so Claude and other agents can search and manage your tags;
- no trackers or third-party requests.

![Citation graph of a paper: what it builds on (blue) and what came after it (orange)](docs/graph.jpg)

<p align="center"><img src="docs/phone.jpg" width="300" alt="On a phone, in dark mode"></p>

## Run it locally

```bash
uv sync                                    # pass every --extra you need: embed, enrich, bulk
uv run python arxiv_daemon.py --num 2000   # fetch new papers from the arXiv API
uv run python compute.py                   # features (add --embed_model st:google/embeddinggemma-2)
uv run flask --app serve run
uv run pytest                              # tests on a synthetic corpus, no network
```

Everything lives in `data/`. For years of papers without asking arXiv, use `import_snapshot.py --years 5` (extra `bulk`, from the [Hugging Face snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot)).

## Deploy it

```bash
cp .env.example .env                       # every setting is explained there
docker network create --ipv6=false arxiv-resanity
docker compose up -d --build
```

The stack runs up to four containers:
- **web:** gunicorn on `127.0.0.1:8000`, behind your https proxy.
- **updater:** fetches papers and recomputes features daily, embeds in the background, and backs up `users.sqlite`.
- **mail:** optional outgoing Postfix with DKIM (`COMPOSE_PROFILES=mail`), or any SMTP server.
- **openreview:** optional (`COMPOSE_PROFILES=openreview`), the only container with your OpenReview login (`openreview.env`); plain Python, one file, and only `data/openreview` mounted.

Five years of papers (~460k) need 2–3 GB of RAM.

Everything that reaches outside is off until you turn it on:
- the digest (`DIGEST_ENABLED`);
- references, thumbnails and PDFs (`ENRICH_ENABLED`; arxiv.org at most one request per 15 s, as its robots.txt asks);
- AI summaries (`SUMMARIES_ENABLED` with an `OPENROUTER_API_KEY`);
- OpenReview statuses and ratings (`OPENREVIEW_SYNC`, in the openreview container).

EU law (GDPR, ePrivacy, German imprint duty) is handled in code: double opt-in, data export and deletion, no IPs in logs, a CSP that blocks third parties, and `/privacy` and `/imprint` filled in from `OPERATOR_*`.

## How it works

- **Ranking:** each tag trains a logistic regression on its saved papers, its downvotes and 5000 random papers ([Scholar Inbox](https://arxiv.org/abs/2504.08385) recipe), over tfidf plus EmbeddingGemma embeddings. Models are trained per request, cached, and refit in the background after a vote. The solver is in C, and scoring first does a rough int8 pass over all papers, then exact scores for the best 12k.
- **AI summaries:** MiMo V2.6 Flash through OpenRouter, about $0.001 a paper, picked from 16 models on 11 papers checked by hand. The answer is structured output with a strict JSON schema, and gets checked and asked for again if a field is empty or too long ([aslite/summary.py](aslite/summary.py)).
- **Agents:** an MCP server at `/mcp` with 16 tools, the same as JSON at `/api` (see `/llms.txt`). `rank_like` ranks every paper against a few examples. claude.ai connects with OAuth; other agents use a token from `/agents`.
- **Citation graph:** references come from arXiv's HTML version or the PDF, matched by id and title. Force layout on a canvas, citations painted in a web worker.
- **OpenReview:** a daily job reads every venue with public submissions through OpenReview's API, in pages with their reviews, and matches them to papers by title. The login lives only in a container that has nothing but Python's standard library and one file ([openreview_agent.py](openreview_agent.py)); it talks to the rest through a SQLite file.
- **Offline:** a service worker and Cache Storage. Read papers' PDFs are shrunk to ~200 kB in the browser.
- **Stack:** Flask and SQLite; the frontend is Preact and htm as plain ES modules, no build step.

More details on every part are in [docs/architecture.md](docs/architecture.md).

## Does it rank better?

`eval.py` holds out liked papers and checks where they land. The papers are from 120 [Scholar Inbox](https://github.com/avg-dev/scholar_inbox_datasets) users the defaults were never tuned on, ranked within the 465k-paper corpus:
- **auc_rand:** how often a held-out like beats a random rated paper;
- **auc_hard:** how often it beats a downvoted one;
- **top1pct:** the share of held-out likes in the top 1%.

| feats:model | auc_rand | auc_hard | top1pct | 5 likes only: auc_hard |
|---|---|---|---|---|
| tfidf:svm (original) | .954 | .769 | .388 | .698 |
| concat:svm | .957 | **.808** | .414 | .728 |
| **concat:logreg (default)** | .956 | .803 | **.417** | .735 |
| emb:logreg | .951 | .797 | .402 | **.737** |
| concat:lda | .952 | .799 | .412 | .733 |

Embeddings help most with telling likes from near misses (+.035 auc_hard) and with new tags that have few papers. To reproduce: `uv run python eval.py --help`, with `--pool rated`.

## License

MIT
