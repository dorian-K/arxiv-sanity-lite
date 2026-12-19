#!/bin/sh
# The updater service: fetch new papers from arXiv, then recompute the features the web
# service ranks with (it picks up the new data/features by itself). That happens every
# UPDATE_INTERVAL seconds. arxiv_daemon.py pauses 3-6s between its requests and stops
# as soon as it reaches papers it already has, so a daily run is a handful of requests.
#
# In between, papers users added through the web page (/import) get their features
# within COMPUTE_MIN_INTERVAL seconds: serve.py leaves data/compute_requested behind.
set -u

compute() {
    echo "== $(date -u) computing features ${EMBED_MODEL:+with $EMBED_MODEL}"
    # word-splitting COMPUTE_ARGS is intended
    # shellcheck disable=SC2086
    python compute.py ${EMBED_MODEL:+--embed_model "$EMBED_MODEL"} ${COMPUTE_ARGS:-} \
        || echo "compute.py failed, keeping the previous features"
    last_compute=$(date +%s)
}

last_daily=0
last_compute=0

# embeddings trickle in from a background process at the lowest priority (embed_daemon.py),
# so neither new papers nor a backlog keep the server busy; it asks for a compute run when
# the new ones are done. restarted if it ever exits
if [ -n "${EMBED_MODEL:-}" ]; then
    (while true; do python embed_daemon.py || echo "embed_daemon.py exited, restarting in 5 min"; sleep 300; done) &
fi

# references and thumbnails of saved and digest papers, from arXiv's HTML pages and PDFs, one
# request per ENRICH_PAUSE seconds (at least 15, arxiv.org's robots.txt). off unless ENRICH_ENABLED=1
if [ "${ENRICH_ENABLED:-0}" = 1 ]; then
    (while true; do python enrich_daemon.py || echo "enrich_daemon.py exited, restarting in 5 min"; sleep 300; done) &
fi

# where papers stand on OpenReview (under review, decided, the reviewers' ratings), from every venue
# whose submissions are public there, a few requests an hour at most. off unless OPENREVIEW_SYNC=1;
# needs OPENREVIEW_USERNAME/OPENREVIEW_PASSWORD. it reads the venues that are due once an hour
if [ "${OPENREVIEW_SYNC:-0}" = 1 ]; then
    (while true; do python openreview_sync.py || echo "openreview_sync.py exited, restarting in 5 min"; sleep 300; done) &
fi

# the weekly digest emails, when DIGEST_ENABLED=1: send_emails.py --if-due sends at the
# DIGEST_SCHEDULE slot (default sunday 08:00 Europe/Berlin) and otherwise exits right away.
# its first run only starts the clock, so turning the digest on never mails everyone on the
# spot (send a test with `docker compose exec arxiv_resanity_updater python send_emails.py -u <you>`)
digest() {
    [ "${DIGEST_ENABLED:-0}" = 1 ] || return 0
    # with AI summaries: the digests are made hours ahead, so their papers get summaries in time
    python send_emails.py --prepare-if-due || echo "send_emails.py --prepare-if-due failed"
    python send_emails.py --if-due ${DIGEST_DAYS:+--time-delta "$DIGEST_DAYS"} || echo "send_emails.py failed"
}
while true; do
    now=$(date +%s)
    if [ $((now - last_daily)) -ge "${UPDATE_INTERVAL:-86400}" ]; then
        last_daily=$now
        echo "== $(date -u) fetching new papers"
        requested=0
        if [ -f data/compute_requested ]; then requested=1; fi
        rm -f data/compute_requested  # this run covers those papers too
        # one copy of the accounts/tags/votes database, refreshed daily, in data/backups/
        python -c "from aslite.db import backup_users; print('backed up users to', backup_users())" \
            || echo "backup failed"
        if python arxiv_daemon.py --num "${DAEMON_NUM:-5000}" || [ "$requested" = 1 ]; then
            compute
        else
            echo "no new papers (or arXiv unreachable)"
        fi
    elif [ -f data/compute_requested ] && [ $((now - last_compute)) -ge "${COMPUTE_MIN_INTERVAL:-3600}" ]; then
        echo "== $(date -u) users added papers"
        rm -f data/compute_requested  # before computing, so papers added meanwhile trigger another run
        compute
    fi
    digest
    sleep 300
done
