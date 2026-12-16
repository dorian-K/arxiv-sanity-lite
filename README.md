# Arxiv Resanity

**Try it: [sanity.dorianko.ch](https://sanity.dorianko.ch)**

Hundreds of new papers hit arXiv every day. Arxiv Resanity finds the few that matter to you. Save papers you like into tags, one per topic you follow, and it ranks every new paper against each of them, with a short AI summary on every card.

It started as a fork of Andrej Karpathy's [arxiv-sanity-lite](https://github.com/karpathy/arxiv-sanity-lite), and has grown well beyond it.

![Recommendations with AI summaries](docs/home.jpg)

- **Recommendations per topic.** A small model per tag, retrained whenever you save a paper or mark one 👎 "not for this tag".
- **AI summaries.** Problem, approach, result and the main caveat, read from the paper's full text.
- **Weekly digest.** The best new papers for each tag by email, rated with one click.
- **Citation graph.** What a paper builds on, what came after it, and its siblings, laid out by year and topic.
- **Offline reading.** Your reading list and its PDFs kept on your phone, for a plane, in a built-in PDF reader.
- **Not only arXiv.** Papers from ACL, ICML/PMLR, NeurIPS, CVPR, Interspeech and OpenReview, added by link.
- **For AI agents.** Claude and other agents can search, rank and manage your reading list through an MCP connector.
- **Private.** No trackers and no third-party requests, built to EU privacy law.

![Citation graph of a paper: what it builds on (blue) and what came after it (orange)](docs/graph.jpg)

<p align="center"><img src="docs/phone.jpg" width="300" alt="On a phone, in dark mode"></p>

## Under the hood

- **Ranking:** for each tag, a logistic regression over tfidf and EmbeddingGemma embeddings is trained on the fly, when the page is asked for, against 5000 random papers ([Scholar Inbox](https://arxiv.org/abs/2504.08385)'s recipe). The solver is native C. Scoring runs in two stages: a rough int8 pass over all 460k papers, then exact scores for the best 12k. It is evaluated on 120 real users' ratings ([below](#does-it-rank-better)).
- **LLM summaries with structured output:** every summary is a call with a strict JSON schema (`response_format: json_schema`, routed only to providers that enforce it). Answers are then validated and asked for again if a field is empty or too long, since a valid schema doesn't guarantee sensible content. The model, MiMo V2.6 Flash through OpenRouter (~$0.001 a paper), was picked by comparing 16 models on 11 papers checked by hand for factual errors and specific caveats. A daily cap bounds the cost ([aslite/summary.py](aslite/summary.py)).
- **Tool calling for agents:** an MCP server (`/mcp`) with 16 tools, the same tools as a JSON API (`/api`) and described in `/llms.txt`. `rank_like` ranks every paper against a few examples. Access uses OAuth with PKCE for claude.ai connectors, or tokens limited to reading or to agent-owned tags ([agents.py](agents.py)).
- **Citation graph:** references come from arXiv's HTML (LaTeXML) or the PDF, matched to papers by id and title. The graph is a force layout on a canvas, with the citations painted in a web worker so panning and zooming stay smooth.
- **Offline:** a service worker plus Cache Storage. PDFs are shrunk in the browser (pdf-lib, LZMA) to ~200 kB light copies without dropping any content.
- **Frontend:** Preact and htm as plain ES modules: no build step and no node. **Backend:** Flask and SQLite, with every library vendored.

## Run it locally

```bash
uv sync                                    # pass every --extra you need: embed, enrich, bulk
uv run python arxiv_daemon.py --num 2000   # fetch new papers from the arXiv API
uv run python compute.py                   # features (add --embed_model st:google/embeddinggemma-2)
uv run flask --app serve run
uv run pytest                              # ~180 tests on a synthetic corpus, no network
```

Everything lives in `data/`. For years of papers without asking arXiv, use `import_snapshot.py --years 5` (extra `bulk`, from the [Hugging Face snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot)).

## Deploy it

```bash
cp .env.example .env                       # every setting is explained there
docker network create --ipv6=false arxiv-resanity
docker compose up -d --build
```

The stack runs three containers:
- **web:** gunicorn on `127.0.0.1:8000`, behind your https proxy.
- **updater:** fetches papers and recomputes features daily, embeds in the background, and backs up `users.sqlite`.
- **mail:** optional outgoing Postfix with DKIM (`COMPOSE_PROFILES=mail`), or any SMTP server.

Five years of papers (~460k) need 2–3 GB of RAM.

Everything that reaches outside is off until you turn it on:
- the digest (`DIGEST_ENABLED`);
- references, thumbnails and PDFs (`ENRICH_ENABLED`; arxiv.org at most one request per 15 s, as its robots.txt asks);
- AI summaries (`SUMMARIES_ENABLED` with an `OPENROUTER_API_KEY`).

EU law (GDPR, ePrivacy, German imprint duty) is handled in code: double opt-in, data export and deletion, no IPs in logs, a CSP that blocks third parties, and `/privacy` and `/imprint` filled in from `OPERATOR_*`.

## How it works

1. **Papers** come from the arXiv API or the bulk snapshot into `papers.sqlite`. Other sites are fetched one paper at a time, only when someone asks, and a paper that is on arXiv too is stored once ([aslite/sources.py](aslite/sources.py)).
2. **`compute.py`** builds tfidf features and PCA'd embeddings as memory-mapped arrays, and only transforms new papers between refits.
3. **`serve.py`** trains each model when it is asked for. Models are cached and refit in the background after a vote, so pages load at once.
4. **`enrich_daemon.py`** reads references, makes thumbnails (Creative Commons papers only), fetches PDFs for offline reading and writes summaries.

The architecture and every design decision are written down in [CLAUDE.md](CLAUDE.md).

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

Embeddings help most where it matters: telling likes from near misses (+.035 auc_hard), and new tags with few papers. To reproduce: `uv run python eval.py --help`, with `--pool rated`.

## License

MIT
