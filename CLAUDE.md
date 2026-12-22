# CLAUDE.md

The project is **Arxiv Resanity**, a fork of karpathy's arxiv-sanity-lite; say "the original arxiv-sanity-lite" only when you mean his version. This file holds what the code can't tell you: the user's rules and decisions, with their reasons. How each part works, and the measurements behind it, are in [docs/architecture.md](docs/architecture.md): read the section of the part you change, and keep it true.

## How to work

- Commit on master after every substantial change, without being asked: a short title, the reasons in the body. Don't push or branch; the user reviews and pushes. Git author is `Dorian Koch <do.ko1605.dk@gmail.com>` (repo config).
- When the user gives guidance or corrects a mistake, add it here as one or two sentences with the reason, and the mechanics to docs/architecture.md. This file once grew to 60 kB of code description and the user asked to cut it back.
- Before every commit run `uv run ruff check . && uv run ruff format .` and `uv run pytest -q`. Gate the commit with `&&` on pytest itself, not on a pipe into `tail` (its exit code wins and a failing run commits).
- Flag evaluation caveats as soon as you see them and fix them before concluding (e.g. arxiv_daemon's papers are newer than every Scholar Inbox rating: use `eval.py run --pool rated`).
- Any table that may already exist gets a migration (`ALTER TABLE` under `BEGIN IMMEDIATE`, see `PapersDB._add_columns`, `RefsDB._migrate`) and a test that opens an old database, because the user may have pulled any commit (the server once broke on a missing column). Lookups that only decorate a page catch their errors.
- Keep the test suite under 10 s (it is ~8 s): no fixed sleeps, and reuse the session-wide corpus and compute.py run in conftest.py. Tests tag papers first, so check fresh-install crashes against a live `flask run` on an empty data dir.
- README.md stays short and plain, like the user's other repos ("this is a fun side project", no pitch lines): what the site is with screenshots from the live site, then "Under the hood", which must claim only what the code does, then setup. Update it when a feature changes.

## Outside services

- Be gentle with arXiv, so the server doesn't get banned: every call goes through `db.arxiv_slot()` with a timeout and bounded backoff, ≥3 s apart, honoring 503 Retry-After, and nothing already in papers.sqlite is fetched again. arxiv.org pages (`/html`, `/pdf`, `/abs`) use `arxiv_slot(pause=15)` per its robots.txt, whose disallowed paths stay untouched. Bulk data comes from the Hugging Face snapshot (import_snapshot.py).
- arXiv calls a user can trigger (`/import`) count against `FETCH_LIMIT_USER`/`FETCH_LIMIT_TOTAL`, and GET handlers fetch nothing.
- Papers from other sites (ACL Anthology, PMLR, JMLR, CVF, NeurIPS, ISCA, OpenReview) come in one at a time when someone asks (an import, a click on the graph), since those sites didn't agree to be crawled. Everything that depends on where a paper lives, including texts listing the sites (`sites_text()`), goes through `aslite/sources.py`.
- No paper is stored twice (user request): one on arXiv too is kept as the arXiv paper, and copies from two other sites merge into the one first in `SOURCES`.
- OpenReview: the bulk read of public submissions and reviews (`OPENREVIEW_SYNC=1`, off by default) is the one deliberate exception to "no crawling"; it reads statuses and ratings, never papers. The login is the admin's own account (OpenReview's terms allow one per person, so a "separate server account" breaks them) and lives only in `openreview_agent.py`: one stdlib-only file in its own container, with no network to the others, no dependencies and no parsing (user: keep the password out of every other container, keep that code minimal). It keeps only notes readable by everyone. Reviews are CC BY 4.0, so cards credit OpenReview and link the forum. Its bot check is never worked around. Its notes' shapes vary by venue: parsing never assumes one, and a fix to matching raises `MATCH_VERSION` so a pull is all the user does (two days of failed runs went unseen once).
- Anything outward-facing (mail, pushes to other services) is off by default and doesn't fire on first start or right after being enabled. The digest once defaulted to on and would have mailed everyone before DNS was set up.
- AI summaries cost money: only logged-in users' pages start them, every paper in a digest mail has one, pages never wait for them, a card asks only once it has stayed on screen (typed searches once used up the daily cap), a card left out by the cap says so, and calls go out in batches so the provider's prompt cache is reused.

## Privacy and law (EU)

- Pages load nothing from third-party servers (vendor into static/vendor with update_vendor.py; the CSP enforces it). New email addresses go through the double opt-in. Keep templates/privacy.html true whenever what is stored, logged or sent changes.
- Thumbnails only for openly licensed papers: German copyright has no fair use.
- metrics.sqlite holds no user, ip or query, only whether a request was logged in.
- Public profiles: a dialog right after signup asks, with the box ticked. The user chose this after being told it likely conflicts with Art. 25(2) GDPR and Planet49; keep it, but don't extend the pattern to other data.
- Offline PDFs aren't secret (the papers are public; user decision), so a read-only session reaching them is fine.

## Product decisions

- The point is the most relevant recent papers: users with tags land on home ("For you", 30 days).
- Visitors get the same product as users, never a cheaper model or worse algorithm (user: "how will visitors turn into users if our product is shit"). Crawler load is handled by keeping crawlers off costly paths (`costly()` links, the cheap `/p/<id>` page) and by limits: logged-in users go first, visitors share slots and one bucket, AI agents keep a pool of their own and stay free to use the site.
- Speed never at the cost of soundness ("also in niche topics"): an approximation in ranking must keep the exact top for niche topics too. Check with `eval.py shortlist` on many random papers and against the original's own draw-to-draw noise; spend up to ~50 ms per fit rather than cut corners. Single-threaded speed is what counts (measure with OPENBLAS_NUM_THREADS=1, no threads in native code).
- No page blocks for seconds, and no request waits server-side for a model or slow job (it would hold one of the few gunicorn threads): slow work runs in the background and the page polls.
- Agents' write tokens may change any tag, deleting included, because every change lands in the undoable history; account settings (`ACCOUNT_ENDPOINTS`) stay out of their reach. New writes to user data go through the db writers that record them.
- Offline reading is a convenience and changes nothing while there is a network: pages and data are never cache-first, and a kept copy shown on a slow connection always says so. Light copies of PDFs may lose quality but never content (no dropped pages, a bad JPEG over a gray box, no font swap that changes a symbol); going over the 200 kB target is the lesser evil. For the pack, smaller beats faster (brotli 9).
- Under review on OpenReview is always shown on cards, to everyone, from the bulk read (status, venue, link, ratings); there is no per-paper button.

## UI

- The site is a client-side app (Preact + htm ES modules, no build step) over JSON, served like a static frontend: new pages are `/ui/<page>` plus a module in static/app, actions are POST endpoints answering JSON, and only pages opened from outside stay server-rendered. Libraries are vendored ES modules in the import map.
- Placeholders are skeletons of the coming content, not spinners, and say what they wait for.
- Every option or filter has a tooltip and a visible hint for touch screens; no badges on things that are plainly clickable; every tag has a visible list of its saved papers.
- Rating is one "Rate…" button with a row per tag, and the same three verdicts everywhere, digest included: 👍 Fits (+1), 😐 Unsure (0), 👎 Doesn't fit (−1). Use only these names (user: separate save / not for / neutral buttons were confusing).
- A button that opens something stays where it is and keeps its label, looks like it opens something, and the panel unfolds below in about 0.1 s (`Reveal`), never slower: the site must feel snappy (user).
- Say a thing once: an acceptance OpenReview confirms is shown from there only, not again from the authors' arXiv comment (user).
- Cards stay compact: one best tag rather than a list, the "+ note" control in the links row; a note, once there, is always shown (cut with "show more").
- No line of its own for buttons above a list (user: unnecessary space): the one Compact switch (drawn as a switch) sits at the right end of a line that is there anyway. Share is only on the digest, not on lists or search results (user); a public profile's addresses carry `?u=` and can be copied as they are. Preferences go in the profile and are offered on the card when behavior suggests them.
- The header is folder tabs with drawn line icons (`ICONS`), order home, to read, digest, newest, add, offline, agents; on phones a tab bar under the name. Details and the visitor and small-phone variants are in docs/architecture.md; new pages get a `Tab` with an icon.
- Light and dark: the ☾/☀ toggle, colors defined once in style.css with `light-dark()` (no `prefers-color-scheme` blocks).
- Search should feel instant (user): the box is focused on load and when coming back to the tab, Ctrl+K / ⌘K or / jump to it (shown in the box), and results come as you type, while Enter always sends a fresh request and wins over any typed search still out; all of it except on touch screens, where focusing pops up the keyboard. What is typed is never lost to a page that loads or is swapped under it. A paper's link or id shows that paper alone, with its related papers (open), references and citing papers below. Off-site links open in a new tab.
- The citation graph runs at a steady 60 fps (user): nothing slow to paint goes on the page's thread.

## Infrastructure

- Docker: every service is on the one external network `arxiv-resanity`, and services and containers are both named `arxiv_resanity_<x>` with underscores (user preference; the network keeps its dash).
- All file and database access goes through `aslite/db.py`.

## Commands

The shell is zsh: expand a command stored in a variable as `${=VAR}` and loop over ids as an array (`for p in ${=P}`); a failed split often shows only as an empty log. Scripts run from the repo root (`data/` is relative). Dependencies are uv (`pyproject.toml` + `uv.lock`); `uv sync` drops extras you don't list.

```bash
uv sync --extra embed                      # extras: embed|embed-gpu|enrich|bulk|serve
uv run pytest tests/test_rank.py -k logreg # single test
uv run python arxiv_daemon.py --num 2000   # new papers from the arxiv API
uv run python compute.py                   # rebuild data/features/ (--embed_model to embed, --refit)
uv run python fetch_papers.py <arxiv ids>  # add papers by id
ARXIV_SANITY_DATA=data/5y uv run python import_snapshot.py --years 5 --check data/papers.sqlite   # bulk import (extra bulk)
./gpu_embed.sh user@host st:google/embeddinggemma-2 data/5y   # embeddings on a GPU box over ssh
uv run flask --app serve run               # web UI
docker network create --ipv6=false arxiv-resanity && docker compose up -d --build   # deployment
uv run flask --app serve set-password <user>
uv run python send_emails.py --dry-run 1 -u <user> --save d.html   # a digest without sending
uv run python enrich_daemon.py --once     # references, thumbnails, summaries
uv run python eval.py run --source tags    # ranking quality; eval.py shortlist for the two-stage ranking
make native                                # C scorers in aslite/native (optional, Python fallback)
```
