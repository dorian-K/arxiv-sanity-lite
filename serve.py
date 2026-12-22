"""
Flask server backend

ideas:
- allow delete of tags
- unify all different pages into single search filter sort interface
- special single-image search just for paper similarity
"""

import os
import sys
import re
import json
import base64
import gzip

try:
    import brotli
except ImportError:  # gzip then
    brotli = None
import hashlib
from urllib.parse import urlparse, quote
import time
import threading
from collections import Counter, OrderedDict
from itertools import zip_longest

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import click
from flask import Flask, request, redirect, url_for, abort
from flask import render_template, send_file
from flask import g  # global session-level object
from flask import has_request_context
from flask import session
from flask.sessions import SecureCookieSessionInterface
from itsdangerous import URLSafeSerializer, URLSafeTimedSerializer, BadSignature
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import generate_password_hash, check_password_hash

from aslite import db, digest, mail, metrics, summary, thumbs
from aslite.spell import Speller
from aslite.refs import arxiv_twin, may_reread, same_paper, twin_here
from aslite.db import get_papers_db, get_secret_key, load_features, features_exist, PAPERS_DB_FILE
from aslite.arxiv import OLD_ARXIV_ID_RE, categories_text
from aslite import sources
from aslite.sources import find_paper_id, is_paper_id, source_of
from aslite import scoring
from aslite.rank import (
    fit,
    shortlist,
    COARSE_K,
    usable,
    apply,
    pct,
    fingerprint,
    holdout_ranks,
    resolve_feats,
    resolve_model,
    has_embeddings,
    FEATS,
    MODELS,
    DEFAULT_C,
    DEFAULTS,
    warm as warm_rank,
    _scorable,
)

# -----------------------------------------------------------------------------
# inits and globals

RET_NUM = 25  # number of papers to return per page
FOR_YOU_DAYS = 30  # "For you", the main page of users with tags: the best papers of this many days
USERNAME_RE = re.compile(r'^[A-Za-z0-9_.-]{1,40}$')
MIN_PASSWORD = 8

app = Flask(__name__)

# signs the session cookie; see get_secret_key for where it comes from
app.secret_key = get_secret_key()
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',  # browsers don't send the cookie with cross-site POSTs
    SESSION_COOKIE_SECURE=os.environ.get('SECURE_COOKIES', '0') == '1',  # set when served over https
    PERMANENT_SESSION_LIFETIME=90 * 24 * 3600,
)

# files that are the same for everyone: they never look at the session. a logged-in session is
# permanent, so Flask would send it anew (with a new timestamp) on every response, plus
# Vary: Cookie: the browser's cached scripts then no longer matched the next request's cookie, and
# every page load fetched all its modules again, one import level after the other
COOKIELESS = ('static', 'thumb', 'service_worker', 'robots_txt', 'paper_page', 'shell')
# (shell: the app's html is the same for everyone; its /ui/me right after reads and refreshes the session)


class _Sessions(SecureCookieSessionInterface):
    def save_session(self, app, session, response):
        if request.endpoint in COOKIELESS:
            return
        super().save_session(app, session, response)


app.session_interface = _Sessions()
# behind a reverse proxy, take the client's scheme/host/ip from its X-Forwarded-* headers.
# TRUST_PROXY is the number of proxies in front; leave it 0 when clients connect directly,
# or anyone could spoof those headers
if int(os.environ.get('TRUST_PROXY', '0')) > 0:
    n = int(os.environ['TRUST_PROXY'])
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=n, x_proto=n, x_host=n, x_prefix=n)
ALLOW_SIGNUP = os.environ.get('ALLOW_SIGNUP', '1') == '1'
# where the site is reachable, for links in mails. when set, requests for any other host are
# refused, so a forged Host / X-Forwarded-Host header can't put another domain into them
PUBLIC_URL = os.environ.get('PUBLIC_URL', '').rstrip('/')
if PUBLIC_URL:
    # localhost too, for the docker healthcheck
    app.config['TRUSTED_HOSTS'] = [urlparse(PUBLIC_URL).hostname, 'localhost', '127.0.0.1']
# papers a user (and everyone together) may fetch from arXiv per day via /import, so the
# server can't be used to hammer arXiv. papers we already have don't count
FETCH_LIMIT_USER = int(os.environ.get('FETCH_LIMIT_USER', '200'))
FETCH_LIMIT_TOTAL = int(os.environ.get('FETCH_LIMIT_TOTAL', '2000'))
IMPORT_MAX_LINES = 100

# generous per-client limits on the expensive requests: (requests, per seconds). a client
# is the logged-in user, else the ip (correct behind the proxy thanks to TRUST_PROXY).
# kept in memory per worker process, so with N workers a client gets up to N times this.
# RATE_LIMITS=0 turns them off
RATE_LIMITS = {
    'rank': (120, 60),  # ranking by tags or by a paper trains a model, ~0.5-1s of cpu
    'search': (240, 60),
    'login': (30, 300),  # password hashing is deliberately slow
    'import': (60, 3600),
    'digest': (20, 3600),  # recomputing a digest trains one model per tag
    'check': (30, 3600),  # a tag check trains 5 models
    'copy': (30, 3600),  # copying someone's shared tag into one's own
    'confirm': (5, 86400),  # confirmation mails, so the email form can't be used to mail people
    'agent': (300, 60),  # every call of an agent tool (agents.py), on top of its own kind
    'agent_rank': (30, 60),  # rank_like without a token: a model fit per call, per ip
    'agent_write': (120, 60),
    'oauth_register': (20, 3600),  # apps registering for OAuth (claude.ai does once per connector)
    'analyze': (30, 3600),  # papers asked to analyze on the citation graph: arXiv requests (enrich_daemon.py)
    'summary': (60, 60),  # requests that start AI summaries (each a model call that costs money)
    'offline': (20, 3600),  # asking for PDFs to read offline: requests to arxiv.org (enrich_daemon.py)
    # every visitor without a login together (see visitor_waits): a crawler swarm comes from a new
    # ip per request, so per-ip limits never hold it. logged-in users are never counted here
    'visitors': (60, 60),
    'agent visitors': (60, 60),  # the same for agents without a token, kept apart (see _visitor_slots)
}
GRAPH_PICK = 8  # papers the graph's open box offers for words typed into it
RATE_LIMITS_ON = os.environ.get('RATE_LIMITS', '1') != '0'

# logged-in users go first (user decision): the slow work of visitors without a login (model fits,
# searches, the graph's alike papers) runs at most VISITOR_SLOTS at a time per worker process, and
# at most RATE_LIMITS['visitors'] of it per minute for all of them together, so crawlers (a headless
# Chrome swarm from a new ip per request opened ~80k similar-paper pages a day) can't take every thread. a visitor's request that finds them all busy is turned away
# at once (503, Retry-After) instead of waiting, which would hold a thread too. 0 = no limit
VISITOR_SLOTS = int(os.environ.get('VISITOR_SLOTS', '1'))
VISITOR_KINDS = ('rank', 'search', 'agent_rank')
# AI agents should stay free to use the site (user decision), so anonymous agent calls (/api, /mcp)
# get a pool and a bucket of their own: the browser crawlers can't use up theirs, nor they the browsers'
_visitor_slots = {pool: threading.BoundedSemaphore(max(1, VISITOR_SLOTS)) for pool in ('visitors', 'agent visitors')}


def visitor_waits(kind):
    """True if this is a visitor's slow request and the visitors' slots are all taken; else it holds one until the request ends"""
    if VISITOR_SLOTS <= 0 or kind not in VISITOR_KINDS or g.get('user') or g.get('visitor_slot'):
        return False
    pool = 'agent visitors' if request.blueprint == 'agents' else 'visitors'
    if rate_limited(pool, 'all ' + pool) or not _visitor_slots[pool].acquire(blocking=False):
        g.visitor_busy = True
        return True
    g.visitor_slot = pool
    return False


_buckets = {}
_buckets_lock = threading.Lock()
_last_prune = 0.0


def rate_limited(kind, client=None):
    """token bucket per (kind, client): True if this request is over the limit (or a visitor's, while logged-in users go first)"""
    if client is None and visitor_waits(kind):
        return True
    if not RATE_LIMITS_ON:
        return False
    n, per = RATE_LIMITS[kind]
    client = client or (('user:' + g.user) if g.user else ('ip:' + str(request.remote_addr)))
    now = time.monotonic()
    with _buckets_lock:
        global _last_prune
        if now - _last_prune > 60:
            # forget clients whose window has passed (their bucket would be full again anyway),
            # so ips and addresses are only held as long as a limit needs them
            for k in [k for k, (_, last) in _buckets.items() if now - last > RATE_LIMITS[k[0]][1]]:
                del _buckets[k]
            _last_prune = now
        tokens, last = _buckets.get((kind, client), (n, now))
        tokens = min(n, tokens + (now - last) * n / per)
        if tokens < 1:
            _buckets[(kind, client)] = (tokens, now)
            return True
        _buckets[(kind, client)] = (tokens - 1, now)
        return False


def wants_json():
    """
    a request of the app (static/app): its data (/ui/...) and the actions it posts with
    Accept: application/json. the few pages still made here (oauth consent, email links) post
    plain forms and get pages back
    """
    return request.path.startswith('/ui/') or request.accept_mimetypes.best == 'application/json'


def error_page(title, message, code):
    """an error: {error, title} for the app, which shows it in place, else a page of the site"""
    if wants_json():
        return {'error': message, 'title': title}, code
    return render_template('error.html', title=title, message=message, **default_context()), code


def too_many(kind):
    if g.get('visitor_busy'):
        g.metric_name = 'busy'  # counted on /stats
        msg = 'Busy right now: logged-in users go first. Please try again in a moment, or log in.'
        body, code = error_page('Busy', msg, 503)
        return body, code, {'Retry-After': '5'}
    n, per = RATE_LIMITS[kind]
    window = f"{per // 60} minutes" if per >= 120 else f"{per} seconds"
    msg = f"Too many requests ({n} per {window} for this kind of request), please wait a bit."
    headers = {'Retry-After': str(max(1, per // n))}
    body, code = error_page('Slow down a little', msg, 429)
    return body, code, headers


# -----------------------------------------------------------------------------
# globals that manage the (lazy) loading of various state for a request


# these read the tags of the page's owner: the user, or whoever ?u= names on a shared page
# (see before_request). writes always go to g.user's own tags


def get_tags():
    if g.owner is None:
        return {}
    if not hasattr(g, '_tags'):
        g._tags = db.get_tags(g.owner)
    return g._tags


def get_seen_tags():
    if g.owner is None:
        return {}
    if not hasattr(g, '_seen_tags'):
        g._seen_tags = db.get_tags(g.owner, neg=db.SEEN)
    return g._seen_tags


def get_neg_tags():
    if g.owner is None:
        return {}
    if not hasattr(g, '_neg_tags'):
        g._neg_tags = db.get_tags(g.owner, neg=True)
    return g._neg_tags


def get_reads():
    if g.owner is None:
        return set()
    if not hasattr(g, '_reads'):
        g._reads = db.get_reads(g.owner)
    return g._reads


def own_page():
    """whether the page shows the user's own data to themselves (or their agent): notes are only shown then"""
    return bool(g.user) and g.owner == g.user and (g.token or not g.readonly)


def get_notes():
    if not own_page():
        return {}
    if not hasattr(g, '_notes'):
        g._notes = db.get_notes(g.user)
    return g._notes


def get_features():
    """the features, the same ones for the whole request even if compute.py swaps in new ones meanwhile"""
    if not hasattr(g, '_features'):
        g._features = load_features()
    return g._features


def get_papers():
    if not hasattr(g, '_pdb'):
        g._pdb = get_papers_db()
    return g._pdb


_times = None  # (mtime, *what get_times returns), swapped in one piece
_times_lock = threading.Lock()


def _load_times():
    pdb = get_papers_db()
    try:
        times = pdb.times()
        venues = pdb.venues()
    finally:
        pdb.close()
    pids = sorted(times, key=times.get, reverse=True)
    return times, pids, np.array([times[p] for p in pids], dtype=np.float64), venues


def get_times():
    """
    (pid -> time, pids newest first, their times as an array, pid -> venue for the papers that
    say where they were accepted or published, see aslite.arxiv.venue) for all papers. reading every meta takes seconds on a
    big corpus, so each worker keeps them in memory until the papers database changes.
    while one thread re-reads them, the others keep answering from the old ones
    """
    global _times
    mtime = db.db_mtime(PAPERS_DB_FILE)
    cached = _times
    if cached and cached[0] == mtime:
        return cached[1:]
    if not _times_lock.acquire(blocking=cached is None):
        return cached[1:]
    try:
        if not (_times and _times[0] == mtime):
            _times = (mtime, *_load_times())
        return _times[1:]
    finally:
        _times_lock.release()


_speller = (None, None)  # (mtime of the words file, Speller), see get_speller
_speller_lock = threading.Lock()


def get_speller():
    """typo correction for search (aslite/spell.py), None until compute.py wrote its words"""
    global _speller
    try:
        mtime = os.path.getmtime(db.SEARCH_TERMS_FILE)
    except OSError:
        return None
    if _speller[0] != mtime:
        with _speller_lock:
            if _speller[0] != mtime:
                terms, mtime = db.load_terms()
                _speller = (mtime, Speller(terms) if terms else None)
    return _speller[1]


def _warm_caches():
    """
    keeps this worker's features and paper times loaded, also right after the updater
    wrote new ones, so no request has to wait seconds for them (WARM_CACHES=1, docker)
    """
    warmed = [None]  # the features version rank.warm ran on
    while True:
        try:
            get_times()
            if features_exist():
                features = load_features()
                row_times(features)
                if warmed[0] != features['_version']:
                    warm_rank(features)  # what the first fit on new features would build (rank.warm)
                    warmed[0] = features['_version']
            get_speller()
            with db.get_papers_db() as pdb:
                pdb.warm_new_papers()  # the words of papers newer than the searches made ahead
        except Exception as e:  # e.g. a database mid-replace: try again next round
            print("cache warmup failed: %s" % (e,))
        time.sleep(15)


if os.environ.get('WARM_CACHES') == '1':
    threading.Thread(target=_warm_caches, daemon=True, name='warm-caches').start()


def _session_version(user):
    """ties a session to the account's current password hash (and so to this very account)"""
    return hashlib.sha256((user['pw_hash'] or '').encode()).hexdigest()[:16]


def _start_session(user, readonly=False):
    session.clear()
    session.permanent = True
    session.update(user=user['name'], v=_session_version(user))
    if readonly:
        session['readonly'] = True


SHAREABLE = (
    'ui_list',
    'ui_digest',
    'digest_more',
    'tag_check',
    'ui_fit',
    'ui_graph',
    'ui_graph_alike',
)  # data a ?u= link can show of another user
# what only the user, logged in on the site, may change: never an agent's token, whatever its scope
ACCOUNT_ENDPOINTS = ('sharing', 'register_email', 'delete_account', 'history_undo')
AGENT_ENDPOINTS = (
    'agents.mcp',
    'agents.mcp_me',
    'agents.api',
    'agents.api_index',
    'agents.oauth_token',
    'agents.oauth_register',
)  # agents.py: access tokens only, never the session cookie


@app.before_request
def before_request():
    g.t0 = time.perf_counter()  # for /stats, see record_timing
    db.set_actor('')  # who the history says made this request's changes (a thread serves many requests)
    if request.endpoint in COOKIELESS:
        return
    # everything that changes state is a POST. SameSite=Lax already keeps the session
    # cookie off cross-site POSTs; rejecting them by Sec-Fetch-Site covers old browsers too
    if request.method == 'POST' and request.headers.get('Sec-Fetch-Site') == 'cross-site':
        abort(403)

    g.user = session.get('user', None)
    g.readonly = bool(session.get('readonly'))
    g.token, g.scope = False, None

    # agents (agents.py) send an access token instead of a cookie: it acts as its user, read-only
    # unless it was made with write access. their endpoints ignore the cookie, so a browser
    # can't be made to call them as its logged-in user
    auth = request.headers.get('Authorization', '')
    if auth[:7].lower() == 'bearer ':
        found = db.check_token(auth[7:].strip())
        if found is None:
            return {'error': 'invalid or revoked access token'}, 401, {'WWW-Authenticate': agents.www_authenticate()}
        # only a token with full write access may use the site's own endpoints (/add, ...): an
        # agent-tags token changes things through the agent tools alone, which check its tags
        g.user, g.token, g.scope = found[0], True, found[1]
        g.readonly = g.scope != 'write'
        db.set_actor(found[2] or 'agent')
    elif request.endpoint in AGENT_ENDPOINTS:
        g.user, g.readonly = None, False

    u = None
    if g.user and not g.token:
        # a session is only as good as the account it was made for: deleting the account,
        # changing its password or a new account under the same name ends it
        u = db.get_user(g.user)
        if not u or session.get('v') != _session_version(u) or (g.readonly and not u['public']):
            session.clear()
            g.user, g.readonly, u = None, False, None

    if g.user and g.readonly:
        # a read-only view of someone's tags (login without password, if they allow it):
        # ends as soon as they stop sharing, and can't change anything
        if request.method == 'POST' and request.endpoint not in (
            'login',
            'logout',
            'confirm_email',
            'unsubscribe',
            *AGENT_ENDPOINTS,  # they check the token's scope per call
        ):
            if g.token:
                return "error, this access token is read-only", 403
            return "error, this is a read-only view: log in with the password to make changes", 403
    if g.token and request.endpoint in ACCOUNT_ENDPOINTS:
        # the account itself is the user's own: an agent may change any tag (the history undoes
        # that), but not who sees the profile, where mail goes, the account, or the history
        return {'error': "an access token can't change account settings: log in on the site"}, 403
    elif g.user:
        # record activity on this user so we can reserve periodic
        # recommendations heavy compute only for active users. touch_user writes once per 300 s at most:
        # when the account row read above says it did lately, not even the attempt (a write transaction)
        if not (u and time.time() - (u['last_active'] or 0) < 240):
            db.touch_user(g.user)

    # whose tags the page shows: one's own, or on a shared link (?u=<name>) the tags of a user
    # whose profile is public. someone else's page is read-only: votes and edits
    # still only ever go to g.user's own tags, and "copy to my tags" takes a tag over
    g.owner, g.viewing, g.not_shared = g.user, False, ''
    u = request.args.get('u', '')
    if u and u != g.user and request.method == 'GET' and request.endpoint in SHAREABLE:
        o = db.get_user(u) if USERNAME_RE.match(u) else None
        if o and o['public']:
            g.owner, g.viewing = u, True
        else:
            g.owner, g.viewing, g.not_shared = None, True, u


@app.url_defaults
def static_version(endpoint, values):
    """every url_for('static') carries the file's mtime, so browsers can keep it for good (see security_headers)"""
    if endpoint == 'static' and 'filename' in values:
        try:
            values['v'] = int(os.path.getmtime(os.path.join(app.static_folder, values['filename'])))
        except OSError:
            pass


def who():
    """for /stats: whether a logged-in user ('user') or a visitor asked, '' where no login is read (COOKIELESS)"""
    if request.endpoint == 'shell':  # no login is checked for it: the cookie says whether there is one
        return 'user' if session.get('user') else 'visitor'
    if request.endpoint in COOKIELESS:
        return ''
    return 'user' if g.get('user') else 'visitor'


@app.after_request
def record_timing(resp):
    """how long this kind of page took (aslite/metrics.py), shown on /stats; static files aren't counted"""
    if request.endpoint not in (None, 'static', 'health') and 't0' in g:
        metrics.record(g.get('metric_name') or request.endpoint, time.perf_counter() - g.t0, who())
    return resp


# everything comes from this server: no third party ever sees a visitor's ip (GDPR), and the
# browser enforces it. no inline scripts (the app is modules, its data comes from /ui/); inline
# styles because KaTeX positions math with them
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; form-action 'self'; "
    "frame-ancestors 'none'; base-uri 'self'"
)


@app.after_request
def security_headers(resp):
    # a versioned static file (or one in a versioned vendor folder) never changes under its
    # url: no revalidation round trip per file on every page
    if request.endpoint == 'static' and resp.status_code == 200:
        if 'v' in request.args or (request.view_args or {}).get('filename', '').startswith('vendor/'):
            resp.headers['Cache-Control'] = 'public, max-age=31536000, immutable'
    resp.headers.setdefault('X-Content-Type-Options', 'nosniff')
    resp.headers.setdefault('X-Frame-Options', 'DENY')
    resp.headers.setdefault('Referrer-Policy', 'same-origin')
    resp.headers.setdefault('Content-Security-Policy', CSP)  # a page may widen it for itself (oauth_authorize)
    return resp


# the app's data (/ui/..., an /ui/list of 25 cards is ~50 kB) and pages go out gzipped: a slow
# connection gets a third of it. static files are left to send_file (and the proxy)
GZIP_TYPES = ('application/json', 'text/html', 'text/plain', 'text/javascript', 'application/manifest+json')
GZIP_MIN = 1000
# answers kept on a device and downloaded in the background, where bytes count more than ms (user):
# brotli 9 is ~20% smaller than gzip 5 for a pack (~430 vs ~530 kB of 1.5 MB, ~150 ms); 11 took 3.4 s
PACKED = ('ui_offline',)


@app.after_request
def compress(resp):
    if (
        resp.direct_passthrough
        or resp.is_streamed
        or resp.status_code < 200
        or resp.status_code in (204, 304)
        or 'Content-Encoding' in resp.headers
        or resp.mimetype not in GZIP_TYPES
        or 'gzip' not in request.headers.get('Accept-Encoding', '').lower()
    ):
        return resp
    data = resp.get_data()
    if len(data) < GZIP_MIN:
        return resp
    accept = request.headers.get('Accept-Encoding', '').lower()
    if request.endpoint in PACKED and brotli and 'br' in accept:
        resp.set_data(brotli.compress(data, quality=9, mode=brotli.MODE_TEXT))
        resp.headers['Content-Encoding'] = 'br'
    else:
        resp.set_data(gzip.compress(data, compresslevel=9 if request.endpoint in PACKED else 5))
        resp.headers['Content-Encoding'] = 'gzip'
    resp.vary.add('Accept-Encoding')
    return resp


@app.teardown_request
def close_connection(error=None):
    pool = g.pop('visitor_slot', None)
    if pool:
        _visitor_slots[pool].release()
    # close any opened database connections
    if hasattr(g, '_pdb'):
        g._pdb.close()


# -----------------------------------------------------------------------------
# ranking utilities for completing the search/rank/filter requests


# which thumbnail paper cards show (enrich_daemon.py makes both): the paper's first figure or
# its first page; the other one stands in when a paper has only that
THUMB_KIND = 'page' if os.environ.get('THUMB_KIND') == 'page' else 'figure'
THUMB_KINDS = (THUMB_KIND, 'page' if THUMB_KIND == 'figure' else 'figure')


def _thumb_license(pid):
    """the open license a paper's thumbnails were made under, '' if they may not be shown"""
    code = _refs_db().thumb_license(pid)
    return code if thumbs.is_open(code) else ''


@app.teardown_appcontext
def _close_refs_db(exc):
    rdb = g.pop('refs_db', None)
    if rdb is not None:
        rdb.close()


def thumb_info(pid):
    """(url, license label, license url) of the thumbnail a card shows, or ('', '', '')"""
    _, kind = db.thumb_file(pid, THUMB_KINDS)
    try:
        code = _thumb_license(pid) if kind else ''
    except Exception as e:  # refs.sqlite trouble: no thumbnail, but never a broken page
        print("thumbnail license of %s: %s" % (pid, e))
        code = ''
    if not code:
        return '', '', ''
    return url_for('thumb', kind=kind, pid=pid), thumbs.license_label(code), thumbs.license_url(code)


@app.route('/thumb/<kind>/<path:pid>')
def thumb(kind, pid):
    if kind not in ('figure', 'page') or not is_paper_id(pid):
        abort(404)  # only paper ids (2610.12345, cs/0701001, 2026.emnlp-main.2349) become file names
    path, _ = db.thumb_file(pid, (kind,), big=request.args.get('size') == 'big')
    if path is None or not _thumb_license(pid):
        abort(404)  # also a thumbnail made before its license was known not to allow it
    return send_file(os.path.abspath(path), mimetype='image/jpeg', max_age=86400)


def _refs_db():
    if 'refs_db' not in g:
        g.refs_db = db.get_refs_db()
    return g.refs_db


def add_cites(cards):
    """
    each card's 'cites': how many papers cite it, of all whose references the site has read
    (everyone's digests and saved papers, the graph page's), so a lower bound; the card links it to
    the list of them (rank=citing). decorates the cards: an error leaves the counts out
    """
    try:
        n = _refs_db().cited_counts([c['id'] for c in cards])
    except Exception as e:
        print("counting citations failed: %s" % (e,))
        return
    for c in cards:
        c['cites'] = n.get(c['id'], 0)


def summary_info(pid):
    """the paper's AI summary for its card ({problem, approach, result, caveat, model, source}), or None"""
    if not summary.enabled():
        return None
    try:
        return _refs_db().summary_of(pid)
    except Exception as e:  # refs.sqlite trouble: no summary, but never a broken page
        print("summary of %s: %s" % (pid, e))
        return None


def prefetch_reviews(pids):
    """looks up review_info of many papers in one query, for the cards of a list rendered next (one per card took
    ~a third of render_pid); an error leaves them to review_info"""
    try:
        found = _refs_db().reviews_of(list(pids))
    except Exception as e:
        print("reviews: %s" % (e,))
        return
    g.setdefault('_reviews', {}).update({p: _review_order(found.get(p)) for p in pids})


def _review_order(info):
    """
    a paper's OpenReview submissions, the one the card leads with first: a paper is often on OpenReview
    several times (a workshop, a resubmission, another venue) and only one may have public reviews (user:
    MoshiRAG led with a version without any), so the one with ratings, then accepted, then under review, then
    the newest. the others follow on the card, each with its own ratings
    """
    if not info or not info.get('matches'):
        return info
    rank = lambda s: (bool(s.get('ratings')), s.get('status') == 'accepted', s.get('status') == 'review', s.get('t', 0))  # noqa: E731
    return {**info, 'matches': sorted(info['matches'], key=rank, reverse=True)}


def review_info(pid):
    """where the paper stands on OpenReview ({t, matches}, openreview_ingest.py), or None if it wasn't found there"""
    known = g.get('_reviews')
    if known and pid in known:
        return known[pid]
    try:
        return _review_order(_refs_db().reviews_of([pid]).get(pid))
    except Exception as e:  # refs.sqlite trouble: nothing shown, but never a broken page
        print("review of %s: %s" % (pid, e))
        return None


def summaries_info(pids):
    """summary_info of many papers at once: {pid: summary} of those that have one"""
    if not summary.enabled():
        return {}
    try:
        known = _refs_db().summaries_of(pids)
    except Exception as e:
        print("summaries: %s" % (e,))
        return {}
    keys = (*db.SUMMARY_KEYS, 'model', 'source')
    return {p: {k: s[k] for k in keys} for p, s in known.items() if s['status'] == 'ok'}


# AI summaries of the papers a page shows that have none yet (search results, recommendations):
# the page asks /summaries for them, they are made here in the background from the abstract
# (the full text would take a request to arxiv.org per paper, at most one per 15 s; enrich_daemon.py
# makes full-text ones for saved and digest papers), and the page asks again until they are there.
# a page's papers go out together, close in time, so the provider can reuse its cache of the prompt
SUMMARY_MAX_DAY = int(os.environ.get('SUMMARY_MAX_DAY') or 300)
SUMMARY_BATCH = 60  # papers per /summaries request
_summary_pool = None
_summary_pool_lock = threading.Lock()


def _summarize_abstract(pid):
    try:
        with get_papers_db() as pdb, db.get_refs_db() as rdb:
            d = pdb.get_many([pid]).get(pid)
            if d is None:
                rdb.put_summary(pid, 'error')
                return
            try:
                fields = summary.summarize(' '.join(d['title'].split()), ' '.join(d['summary'].split()), '')
            except Exception as e:  # the model or the network: tried again later (claim_summaries)
                print("summary of %s: %s: %s" % (pid, type(e).__name__, e))
                rdb.put_summary(pid, 'error')
                return
            rdb.put_summary(pid, 'ok', summary.MODEL, 'abstract', fields)
    except Exception as e:  # never kill the pool's thread
        print("summary of %s: %s" % (pid, e))


def _summaries_later(pids):
    global _summary_pool
    from concurrent.futures import ThreadPoolExecutor

    with _summary_pool_lock:
        if _summary_pool is None:
            _summary_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix='summary')
    for pid in pids:
        _summary_pool.submit(_summarize_abstract, pid)


def request_summaries(pids, start=True, charge=True):
    """
    the AI summaries of pids (papers on the site): (ready {pid: fields}, pending [pids being made],
    left out [pids not started: the daily cap, the rate limit, or no logged-in user]). with start,
    a logged-in user starts the missing ones (from the abstract, in the background); a paper whose
    summary failed for good counts as left out
    """
    rdb = _refs_db()
    known = rdb.summaries_of(pids)
    ready = {
        p: {k: s[k] for k in (*db.SUMMARY_KEYS, 'model', 'source')} for p, s in known.items() if s['status'] == 'ok'
    }
    missing = [p for p in pids if p not in ready]
    started = []
    # only logged-in users start model calls (they cost money); others see the ones that exist
    may_start = start and g.user is not None and not (g.readonly and not g.get('token'))
    # the rate limit is spent only on asking for new ones: a page polling for those being written
    # (every few seconds) mustn't use it up. charge=False: the caller spent it already (agents.call)
    new = [p for p in missing if (known.get(p) or {}).get('status') != 'pending']
    if (
        missing
        and may_start
        and rdb.summaries_since(time.time() - 86400) < SUMMARY_MAX_DAY
        and not (new and charge and rate_limited('summary'))
    ):
        left = SUMMARY_MAX_DAY - rdb.summaries_since(time.time() - 86400)
        started = rdb.claim_summaries(missing[: max(0, left)])
        _summaries_later(started)
    now = rdb.summaries_of(missing)
    pending = [p for p in missing if p in started or (now.get(p) or {}).get('status') == 'pending']
    return ready, pending, [p for p in missing if p not in pending]


@app.route('/summaries', methods=['POST'])
def summaries():
    """
    {summaries: {pid: fields}, pending: [pids]} for the papers in the form field pids
    (comma-separated): the ready ones, and the ones being made, which this request starts
    for those that have none (from the abstract, in the background; logged-in users only).
    ask again for pending
    """
    if not summary.enabled():
        return {'summaries': {}, 'pending': []}
    papers = get_papers()
    pids = [p for p in request.form.get('pids', '').split(',')[:SUMMARY_BATCH] if p and p in papers]
    ready, pending, left = request_summaries(pids)
    # left out for the daily cap or the rate limit (not a summary that failed): the card says so rather than
    # dropping its tabs (user: summaries "suddenly gone" once typed searches had used up the day's cap)
    known = _refs_db().summaries_of(left) if left and g.user else {}
    limited = [p for p in left if (known.get(p) or {}).get('status') != 'error'] if g.user else []
    return {'summaries': ready, 'pending': pending, 'limited': limited}


def render_pid(pid, d=None, thumb=True, ai=...):
    # render a single paper with just the information we need for the UI (thumb=False: without its thumbnail;
    # ai: its AI summary if the caller looked it up already, for many papers at once (summaries_info))
    tags = get_tags()
    neg_tags = get_neg_tags()
    d = d or get_papers()[pid]
    t_url, t_label, t_license = thumb_info(pid) if thumb else ('', '', '')
    return dict(
        ai=summary_info(pid) if ai is ... else ai,
        weight=0.0,
        id=d['_id'],
        title=d['title'],
        time=d['_time_str'],
        authors=', '.join(a['name'] for a in d['authors']),
        tags=', '.join(t['term'] for t in d['tags']),
        utags=[t for t, pids in tags.items() if pid in pids],
        ntags=[t for t, pids in neg_tags.items() if pid in pids],
        stags=[t for t, pids in get_seen_tags().items() if pid in pids],
        summary=d['summary'],
        venue=d.get('venue', ''),
        review=review_info(pid),  # where it stands on OpenReview (openreview_ingest.py), if it is there
        **sources.links(pid),  # url, pdf, source: where the paper lives
        read=pid in get_reads(),
        note=get_notes().get(pid, ''),
        thumb_url=t_url,
        thumb_license=t_label,  # the image is the authors' work under this license: credit it
        thumb_license_url=t_license,
    )


def _newer_than(opt_time_filter):
    """how many papers came out in the last opt_time_filter days (all without one); they come first in get_times()"""
    tarr = get_times()[2]
    if not opt_time_filter:
        return len(tarr)
    # the times are sorted newest first, so their negatives ascend
    return int(np.searchsorted(-tarr, -(time.time() - int(opt_time_filter) * 86400)))


def random_rank(opt_time_filter=''):
    """random papers of the time window (enough for the pages that get looked at, not a shuffle of all)"""
    pids = get_times()[1]
    rows = np.random.permutation(_newer_than(opt_time_filter))[:RANK_CACHE_RESULTS]
    return [pids[i] for i in rows], [0] * len(rows)


def time_rank(opt_time_filter='', skip_have=False, published=False, limit=None):
    """
    the newest papers of the window, filtered as _filtered would (skip_have: not rated ones; published),
    the first `limit` of them: walks from the newest and stops there, instead of copying and filtering
    every paper of the corpus on each page (~200 ms on 721k with a filter)
    """
    _, pids, tarr, venues = get_times()
    n = _newer_than(opt_time_filter)
    have = _rated() if skip_have else ()
    limit = n if limit is None else limit
    out, ages, now = [], [], time.time()
    for i in range(n):
        p = pids[i]
        if (have and p in have) or (published and p not in venues):
            continue
        out.append(p)
        ages.append((now - tarr[i]) / 86400)  # time delta in days
        if len(out) >= limit:
            break
    return out, ages


def own_tags(*tag_dbs):
    """
    the tags 'all' stands for: the user's own, without the agent:... ones that agents fill
    (agents.py), so an agent's picks never shape the user's All tags page, its reading list or
    what it hides
    """
    return {t for d in tag_dbs for t in d if not t.startswith(db.AGENT_TAG_PREFIX)}


def training_set(tags_db, neg_db, tags):
    """(liked, downvoted) papers of these tags: one, several (a,b) or 'all' (own_tags)"""
    names = own_tags(tags_db, neg_db) if tags == 'all' else set(tags.split(','))
    pos = set().union(*(pids for t, pids in tags_db.items() if t in names))
    neg = set().union(*(pids for t, pids in neg_db.items() if t in names))
    return pos, neg


# trained models, per process in front of models.sqlite (shared by all workers). the key names
# the exact training set and features version, so a model is only ever used for the state it
# was trained on: a vote, or new features, while a fit runs just make the next lookup a miss
MODEL_LRU = 64


# one LRU for logged-in users (and the background refits), one for visitors: crawlers opening thousands
# of similar-paper pages a day turned the shared one over in minutes, so users' models kept being dropped.
# a lookup reads both (the key says what a model is, not who asked); a new model goes into the asker's
class _LRUs(dict):
    """{'user': LRU, 'visitor': LRU}; clear() empties both (as if this were another worker)"""

    def clear(self):
        for lru in self.values():
            lru.clear()


_models = _LRUs(user=OrderedDict(), visitor=OrderedDict())
_models_inflight = {}  # key -> Event, set when the fit of that key is done (or failed)
_models_lock = threading.Lock()


def _model_lru():
    """the LRU a model trained now goes into: the visitors' for a request without a login, else the users'"""
    return _models['visitor' if has_request_context() and not g.get('user') else 'user']


def _cached_model(key):
    """the model of key from either LRU (marked as just used there), or None. call with _models_lock held"""
    for lru in _models.values():
        m = lru.get(key)
        if m is not None:
            lru.move_to_end(key)
            return m
    return None


def _drop_orphan_models(user, tags):
    """erases the models of a user or tags that were deleted while a model for them trained"""
    have = set(db.get_tags(user)) | set(db.get_tags(user, neg=True))
    if db.get_user(user) is None and not have:
        db.delete_models(user)
    elif tags != 'all':
        for t in set(tags.split(',')) - have:
            db.delete_models(user, t)


# the ranking settings models are trained with: retuning them (rank.py) makes new models, not old ones served
_RANK_SETTINGS = hashlib.sha256(
    json.dumps([DEFAULTS, sorted(map(list, DEFAULT_C.items()))], sort_keys=True, default=str).encode()
).hexdigest()[:8]


def _model_key(features, user, tags, pos, neg, feats, model, C):
    """
    the cache key of a model. only the site's own variant goes to models.sqlite (shared, on disk): one
    picked under Advanced (C, features, model) stays in this worker's memory, since every distinct value
    in a url would otherwise be one more stored model. the same tags in another order or twice are one key
    """
    default = (
        C is None
        and resolve_feats(features, feats) == resolve_feats(features, 'auto')
        and resolve_model(features, model) == resolve_model(features, 'auto')
    )
    feats, model = resolve_feats(features, feats), resolve_model(features, model)
    if tags != 'all' and not tags.startswith('pid:'):
        tags = ','.join(sorted(set(tags.split(','))))
    stored = default and not tags.startswith('pid:')
    variant = f'{feats}|{model}|{C}|{_RANK_SETTINGS}'
    return (user if stored else '', tags, variant, fingerprint(pos, neg), features['_version'])


def get_model(features, user, tags, pos, neg, feats='auto', model='auto', C=None):
    """
    the model for this training set: from memory, else models.sqlite, else trained now. if
    another thread of this worker is training the same one (a request, or the refit after a
    vote), waits for it instead of training it twice. tags is what it ranks by ('pid:<id>'
    for "similar to"; those stay in memory only). None if no liked paper has features yet
    """
    key = _model_key(features, user, tags, pos, neg, feats, model, C)
    stored = bool(key[0])
    while True:
        with _models_lock:
            m = _cached_model(key)
            if m is not None:
                return m
            done = _models_inflight.get(key)
            if done is None:
                done = _models_inflight[key] = threading.Event()
                break  # this thread trains it
        done.wait(120)  # then look again: if that fit failed, this thread takes over
    try:
        m = None
        if stored:
            try:
                m = db.get_model(*key)
            except Exception as e:  # only a cache: rank without it
                print("reading a cached model failed: %s" % (e,))
        if m is None:
            t0 = time.perf_counter()
            m, scores = fit(features, pos, neg, feats, model, C, scores=False)  # None with the rough pass
            short = m.pop('_shortlist', None) if m is not None else None
            if has_request_context():
                # what the fit scored already (every paper, or the rough pass's shortlist), so the ranking
                # right after needn't score them again
                g.fresh_scores = (m, scores, short)
            metrics.record('model training', time.perf_counter() - t0, who() if has_request_context() else 'user')
            if m is not None and stored:
                try:
                    db.put_model(*key, m)
                    # deleted meanwhile (tag or account): its models must not stay behind. a
                    # deletion before put_model is seen here, one after it erases the row itself
                    _drop_orphan_models(user, tags)
                except Exception as e:
                    print("storing a model failed: %s" % (e,))
        if m is not None:
            with _models_lock:
                lru = _model_lru()
                lru[key] = m
                while len(lru) > MODEL_LRU:
                    lru.popitem(last=False)
        return m
    finally:
        with _models_lock:
            del _models_inflight[key]
        done.set()


# after a vote, the models its pages will want (the tag's and 'all') are trained in the
# background, so the next page finds them ready. one thread per worker; the other worker
# finds the result in models.sqlite. off with PREFIT=0 (the tests drive prefit() themselves)
PREFIT = os.environ.get('PREFIT', '1') == '1'
PREFIT_DELAY = 1.0  # seconds after the latest vote, so a burst of votes ends in one fit
PREFIT_MAX = 200  # pending (user, tags); beyond that pages just train on demand
_prefit_pending = OrderedDict()  # (user, tags) -> time of its latest vote, oldest first
_prefit_cv = threading.Condition()
_prefit_thread = None


def prefit_later(user, *tag_sets):
    """queues the models of these tag sets of the user for training, after PREFIT_DELAY"""
    global _prefit_thread
    if not PREFIT:
        return
    with _prefit_cv:
        for tags in tag_sets:
            key = (user, tags)
            if key in _prefit_pending or len(_prefit_pending) < PREFIT_MAX:
                _prefit_pending[key] = time.time()
                _prefit_pending.move_to_end(key)
        if _prefit_thread is None or not _prefit_thread.is_alive():
            _prefit_thread = threading.Thread(target=_prefit_loop, daemon=True, name='prefit')
            _prefit_thread.start()
        _prefit_cv.notify()


def _prefit_loop():
    while True:
        with _prefit_cv:
            while True:
                if not _prefit_pending:
                    _prefit_cv.wait()
                    continue
                key, voted = next(iter(_prefit_pending.items()))
                wait = voted + PREFIT_DELAY - time.time()
                if wait <= 0:
                    del _prefit_pending[key]  # a vote from now on queues it again
                    break
                _prefit_cv.wait(wait)
        try:
            prefit(*key)
        except Exception as e:  # one failed job must not end the thread
            print("training a model in the background failed: %s" % (e,))


def prefit(user, tags):
    """
    trains (or finds) the model that a page of these tags will want. reads the user's tags now,
    not when the vote queued it, so it trains on the latest state; a vote during the fit queues
    it again, and the model of the older state is stored under that state's fingerprint
    """
    if not features_exist():
        return
    tags_db, neg_db = db.get_tags(user), db.get_tags(user, neg=True)
    if tags != 'all' and tags not in tags_db:
        return  # deleted meanwhile, or only downvotes left: nothing to train
    pos, neg = training_set(tags_db, neg_db, tags)
    get_model(load_features(), user, tags, pos, neg)


def svm_rank(tags: str = '', pid: str = '', C=None, feats='auto', model='auto'):
    """
    (model, unindexed, n_pos): the model that ranks by these tags of the page's owner (or by
    one paper, pid), None if there is nothing to rank by. _model_ranking ranks with it
    """
    # tag can be one tag or a few comma-separated tags or 'all' for all tags we have in db
    # pid can be a specific paper id to set as positive for a kind of nearest neighbor search
    if not (tags or pid) or not features_exist():  # no features before compute.py's first run
        return None, 0, 0
    features = get_features()
    if pid:
        pos, neg = {pid}, set()
    else:
        pos, neg = training_set(get_tags(), get_neg_tags(), tags)
    # papers added since the last compute.py run have no features yet, so they can't count
    unindexed = sum(p not in features['ptoi'] for p in pos)
    m = get_model(features, g.owner or '', 'pid:' + pid if pid else tags, pos, neg, feats, model, C)
    return m, unindexed, len(pos)


def _model_ready(features, tags):
    """whether the default model for these tags of the owner is trained (in memory or models.sqlite)"""
    pos, neg = training_set(get_tags(), get_neg_tags(), tags)
    key = _model_key(features, g.owner or '', tags, pos, neg, 'auto', 'auto', None)
    with _models_lock:
        if any(key in lru for lru in _models.values()):
            return True
    try:
        return bool(key[0]) and db.has_model(*key)
    except Exception:
        return False


_row_times = (None, None, None, None)  # (features, times, time of each row, venue mask), see row_times
_row_times_lock = threading.Lock()


def _rows_info(features):
    """
    (features, times, row times, venue mask), made again when the features or the paper times change
    (~0.5 s on 657k papers). after a change of the times alone, while one thread makes them the others
    keep the old ones: the rows are the same, only papers updated since have an older time there
    """
    global _row_times
    times, venues = get_times()[0], get_times()[3]
    cached = _row_times
    if cached[0] is features and cached[1] is times:
        return cached
    if not _row_times_lock.acquire(blocking=cached[0] is not features):
        return cached
    try:
        if _row_times[0] is not features or _row_times[1] is not times:
            pids = features['pids']
            _row_times = (
                features,
                times,
                np.array([times.get(p, 0) for p in pids], dtype=np.float64),
                np.array([p in venues for p in pids], dtype=bool),
            )
        return _row_times
    finally:
        _row_times_lock.release()


def row_times(features):
    """the time of every paper in the order of the features' rows (0 if unknown), for numpy filters"""
    return _rows_info(features)[2]


def row_published(features):
    """whether each paper, in the order of the features' rows, says where it was accepted or published"""
    return _rows_info(features)[3]


_all_rows_cache = [None]


def _all_rows(n):
    """np.arange(n), made once per corpus size (read only)"""
    a = _all_rows_cache[0]
    if a is None or len(a) != n:
        a = np.arange(n)
        a.flags.writeable = False
        _all_rows_cache[0] = a
    return a


COARSE_PER_RESULT = 10  # a two-stage ranking scores at least this many papers per result asked for (and COARSE_K)


def _model_ranking(m, opt_time_filter, skip_have, scope=None, limit=None, published=False):
    """
    (pids, scores, pct) of the papers that pass the filters (see _filtered), best first, by
    model m. only the papers of the time window get scored: compute.py stores the rows oldest
    first, so "the last 30 days" is a slice at the end (a view, no copy). pct is where each
    landed among all papers ("top 0.3%"), from the model's sketch. limit: only the best this many
    """
    features = get_features()
    n = len(features['pids'])
    if opt_time_filter:
        rows = np.flatnonzero(row_times(features) > time.time() - int(opt_time_filter) * 86400)
        contiguous = len(rows) and rows[-1] - rows[0] + 1 == len(rows)
        sel = slice(int(rows[0]), int(rows[-1]) + 1) if contiguous else rows  # older features: any order
    else:
        rows, sel = _all_rows(n), None
    if not len(rows):
        return [], [], []
    # which of rows may be shown; for all papers (sel None) without fancy indexing over the whole corpus
    take = (lambda a: np.asarray(a)) if sel is None else (lambda a: np.asarray(a)[sel])  # a slice: a view
    scorable = usable(features, m['feats'])  # papers still waiting for an embedding: not yet
    ok = np.ones(len(rows), dtype=bool) if scorable is None else take(scorable).astype(bool, copy=True)
    if skip_have:
        ptoi = features['ptoi']
        rated = np.array([ptoi[p] for p in _rated(scope) if p in ptoi], dtype=np.int64)
        if sel is None:
            ok[rated] = False
        elif isinstance(sel, slice):  # positions in the window, by arithmetic (np.isin sorts both)
            inside = rated[(rated >= sel.start) & (rated < sel.stop)]
            ok[inside - sel.start] = False
        else:
            ok &= ~np.isin(rows, rated)
    if published:
        ok &= take(row_published(features))
    fresh = g.get('fresh_scores')
    fresh = fresh if fresh and fresh[0] is m else None  # trained in this request: what its fit scored
    k = max(COARSE_K, COARSE_PER_RESULT * limit) if limit else None
    cand = None  # positions (into rows) scored exactly, with their scores: the rest is never looked at
    if fresh and fresh[1] is not None and len(fresh[1]) == n:  # every paper
        s = fresh[1] if sel is None else fresh[1][sel]
    elif fresh and fresh[2] is not None and sel is None and len(fresh[2][0]) >= k:  # the shortlist of all papers
        cand, sc = fresh[2]
    else:
        # a big window and a page of results: only the papers the rough pass picks are scored (rank.shortlist)
        cand = shortlist(features, m, sel, ok, k) if limit else None
        if cand is None:
            s = apply(features, m, sel)
        else:
            sc = scoring.exact(features, m, rows[cand])
    if cand is not None:  # only the shortlist: no arrays the size of the corpus
        good = ok[cand]
        keep, sk = cand[good], np.asarray(sc)[good]
    else:
        keep = np.flatnonzero(ok)
        sk = s[keep]
    if limit and limit < len(keep):  # the best few first, then sort only those
        top = np.sort(np.argpartition(-sk, limit - 1)[:limit])
        keep, sk = keep[top], sk[top]
    order = np.argsort(-sk, kind='stable')
    pids = features['pids']
    best = sk[order]
    return [pids[r] for r in rows[keep[order]]], best.tolist(), (pct(m, best) if 'top' in m else [])


def _saved_set(tags, neg=False):
    """the papers saved to these tags ('all': own_tags), as a set; neg: the ones marked not for them"""
    tags_db = get_neg_tags() if neg else get_tags()
    names = own_tags(tags_db) if tags == 'all' else set(tags.split(','))
    return set().union(*(pids for t, pids in tags_db.items() if t in names))


def saved_rank(tags: str = '', neg=False):
    """the papers saved to these tags ('all': own_tags), newest first; neg: the ones marked not for them"""
    pos = _saved_set(tags, neg)
    times = get_times()[0]
    pids = sorted(pos, key=lambda p: times.get(p, 0), reverse=True)
    tnow = time.time()
    return pids, [(tnow - times.get(p, tnow)) / 86400 for p in pids]


def unread_rank(tags: str = ''):
    """the papers saved to these tags that aren't marked as read, newest first"""
    pids, scores = saved_rank(tags)
    reads = get_reads()
    keep = [i for i, p in enumerate(pids) if p not in reads]
    return [pids[i] for i in keep], [scores[i] for i in keep]


def cited_rank(tags: str = ''):
    """
    (pids, scores, info): the papers on this site that the papers saved to these tags cite, cited
    by the most of them first (score = how many), newest first among equals; minus the papers
    already saved or marked not for these tags. info: how many saved papers have known
    references (enrich_daemon.py fetches them), and how many cited papers aren't on this site
    """
    tags_db, neg_db = get_tags(), get_neg_tags()
    names = own_tags(tags_db, neg_db) if tags == 'all' else set(tags.split(','))
    saved = set().union(*(pids for t, pids in tags_db.items() if t in names))
    down = set().union(*(pids for t, pids in neg_db.items() if t in names))
    cited, known = _refs_db().cited_by(saved)  # the request's connection (the page's other lookups use it too)
    times = get_times()[0]
    here = {c: by for c, by in cited.items() if c in times and c not in saved and c not in down}
    pids = sorted(here, key=lambda c: (-len(here[c]), -times[c]))
    info = {'saved': len(saved), 'known': len(known), 'elsewhere': sum(1 for c in cited if c not in times)}
    return pids, [len(here[c]) for c in pids], info


def citing_rank(pid):
    """(pids, scores): the papers here that cite pid, newest first (score = time), among the papers
    whose references the site has read: the list behind a card's citation count"""
    try:
        with db.get_refs_db() as rdb:
            citing = set(rdb.citing(pid)) - {pid}
    except Exception as e:  # refs.sqlite trouble: an empty list, not a broken page
        print("reading citations failed: %s" % (e,))
        return [], []
    times = get_times()[0]
    pids = sorted((c for c in citing if c in times), key=lambda c: -times[c])
    return pids, [times[c] for c in pids]


def references_rank(pid):
    """(pids, scores, info): the papers here that pid cites, in the order of its bibliography. info: whether its
    references are known, whether enrich_daemon.py tried (read), and how many of them aren't on this site"""
    try:
        status, _, rows = _refs_db().references_of(pid)
    except Exception as e:  # refs.sqlite trouble: an empty list, not a broken page
        print("reading references failed: %s" % (e,))
        return [], [], {'known': False, 'read': False, 'elsewhere': 0}
    times = get_times()[0]
    pids = list(dict.fromkeys(r[1] for r in rows if r[1] in times and r[1] != pid))
    elsewhere = sum(1 for r in rows if r[1] not in times)
    return pids, [0.0] * len(pids), {'known': bool(rows), 'read': status == 'ok', 'elsewhere': elsewhere}


def one_paper(q):
    """what a search for one paper's link or id shows below its card: {pid, references: how many of those it cites
    are here (None: not read yet), citing: how many here cite it}, or None for any other search"""
    pid = find_paper_id(q) if q and len(q.split()) == 1 else None
    if not pid or pid not in get_papers():
        return None
    refs, _, info = references_rank(pid)
    return {'pid': pid, 'references': len(refs) if info['known'] else None, 'citing': len(citing_rank(pid)[0])}


_cited_counts = OrderedDict()  # (owner, tags, their state, refs and papers versions) -> how many
_cited_counts_lock = threading.Lock()


def _cited_count(tags):
    """the Cited tab's count, which every page of a tag shows: cited_rank looks up the references of
    every saved paper, so it is kept until the tags, the references or the papers change"""
    key = (g.owner, tags, _tags_fingerprint(), db.db_mtime(db.REFS_DB_FILE), db.db_mtime(PAPERS_DB_FILE))
    with _cited_counts_lock:
        n = _cited_counts.get(key)
    if n is None:
        n = len(cited_rank(tags)[0])
        with _cited_counts_lock:
            _cited_counts[key] = n
            while len(_cited_counts) > 1000:
                _cited_counts.popitem(last=False)
    return n


def _cited_notice(info):
    if not info['known']:
        return (
            "The references of the papers saved here aren't known yet. The server reads them from "
            "arXiv's HTML version of each paper in the background, a few hundred papers a day (if it "
            "has that turned on); papers without an HTML version can't be read."
        )
    more = f"; {info['elsewhere']} more cited papers aren't on this site" if info['elsewhere'] else ''
    return f"From the references of {info['known']} of the {info['saved']} papers saved here{more}."


def missing_paper(q):
    """the paper a search for its link or id points to, if it isn't here: the page offers to add it"""
    pid = find_paper_id(q) if q else None
    if not pid or pid in get_papers():
        return None
    src = source_of(pid)
    return {'pid': pid, 'source': src.label, 'url': src.abs_url(pid)}


def note_matches(q):
    """
    the papers whose note (the user's own, on their own pages) has every word of the query, at the
    start of a word ('diffus' finds diffusion), the most mentions first. a user has few notes: a scan
    """
    notes = get_notes()
    if not notes or not q:
        return []
    memo = g.setdefault('_note_matches', {})  # ui_list asks twice (the typo fix, then the search)
    if q not in memo:
        memo[q] = _note_matches(notes, q)
    return memo[q]


def _note_matches(notes, q):
    words = [w for w in re.findall(r'\w+', q.lower()) if len(w) > 1]
    if not words:
        return []
    pats = [re.compile(r'(?<!\w)' + re.escape(w)) for w in words]
    hits = []
    for pid, text in notes.items():
        low = text.lower()
        counts = [len(p.findall(low)) for p in pats]
        if all(counts):
            hits.append((-sum(counts), pid))
    papers = get_papers()
    return [pid for _, pid in sorted(hits) if pid in papers]


def search_highlight(q):
    """
    [[word, is_stopword], ...] of a search, for the cards to mark where it matched (static/app/highlight.js):
    the words the search used, and stopwords only as part of the query's own phrases
    """
    if not q or find_paper_id(q):
        return []
    authors, q = db.split_authors(q)  # author:"Song Han" gpu marks song, han and gpu
    q = ' '.join([w for words, _ in authors for w in words] + [q])
    return [[w, w in ENGLISH_STOP_WORDS] for w in re.findall(r'\w+', q.lower())[:8]]


def search_rank(q: str = ''):
    """(pids, scores) of a search: the papers whose note matches first (note_matches), then the full-text index's"""
    if not q:
        return [], []  # no query? no results
    authors, rest = db.split_authors(q)
    if authors:
        return get_papers().search_authors(authors, rest)
    # a paper's link or id in the query: show that paper first
    pid = find_paper_id(q)
    if pid and len(q.split()) == 1:  # just a link or id: that paper alone, with what is around it (one_paper), or
        return (
            ([pid], [1.0]) if pid in get_papers() else ([], [])
        )  # none, and the page offers to add it (missing_paper)
    pids, scores = get_papers().search(q)  # full-text index, see aslite/db.py
    noted = note_matches(q)
    if noted:
        top = max(scores, default=0) + 1
        seen = set(noted)
        rest = [(p, sc) for p, sc in zip(pids, scores, strict=True) if p not in seen]
        pids = noted + [p for p, _ in rest]
        scores = [top + len(noted) - i for i in range(len(noted))] + [sc for _, sc in rest]
    if pid and pid in get_papers():
        pids, scores = (
            [pid] + [p for p in pids if p != pid],
            [max(scores, default=0) + 1] + [sc for p, sc in zip(pids, scores, strict=True) if p != pid],
        )
    return pids, scores


# -----------------------------------------------------------------------------
# primary application endpoints


def default_context():
    # any global context across all pages, e.g. related to the current user
    context = {}
    context['user'] = g.user if g.user is not None else ''
    context['readonly'] = bool(g.user and g.readonly)
    context['owner'] = g.owner or ''
    context['viewing'] = g.viewing
    context['not_shared'] = g.not_shared
    # whether the user's own pages can be shared by their address (sharing on, see /sharing)
    me = db.get_user(g.user) if g.user and not g.readonly and not g.viewing else None
    context['sharing'] = bool(me and me['public'])
    context['ask_public'] = bool(me and session.get('ask_public'))
    context['summaries_on'] = summary.enabled()
    # whether this visitor's pages ask for missing summaries: model calls cost money, so only logged-in users
    context['summaries_ask'] = summary.enabled() and g.user is not None and not g.readonly
    # what paper cards open on, the AI summary or the abstract (profile setting; visitors: their browser's)
    context['card_tab'] = ((me or {}).get('card_tab') or 'summary') if g.user and not g.viewing else ''
    context['logged_in'] = bool(g.user and not g.readonly)
    return context


RANKS = ('search', 'tags', 'saved', 'unread', 'down', 'cited', 'citing', 'references', 'pid', 'time', 'random')
# rankings that train a model, seconds on a big corpus unless it is cached: the app shows a
# skeleton of the list meanwhile (static/app/papers.js)
SLOW_RANKS = ('tags', 'pid')
# results are cached per user and query, so paging, going back and reloading are instant.
# a vote changes the user's tags and with them the key; the TTL covers "last N days"
RANK_CACHE_SIZE = 200
RANK_CACHE_TTL = 600
RANK_CACHE_RESULTS = 40 * RET_NUM  # pages beyond the 40th are ranked again
_rank_cache = _LRUs(user=OrderedDict(), visitor=OrderedDict())  # visitors' entries can't push out users'
_rank_cache_lock = threading.Lock()


def _rank_cache_get(key):
    with _rank_cache_lock:
        for lru in _rank_cache.values():
            hit = lru.get(key)
            if hit is not None and time.time() - hit[0] <= RANK_CACHE_TTL:
                lru.move_to_end(key)
                return hit[1]
        return None


def _rank_cache_put(key, value):
    with _rank_cache_lock:
        lru = _rank_cache['user' if g.get('user') else 'visitor']
        lru[key] = (time.time(), value)
        lru.move_to_end(key)
        while len(lru) > RANK_CACHE_SIZE:
            lru.popitem(last=False)


def _rank_key(query):
    """the _rank_cache key of a query of _ranked (its arguments but limit) for the page's owner"""
    key = (g.owner, query, features_exist() and db.features_version(), db.db_mtime(PAPERS_DB_FILE), _tags_fingerprint())
    if query[0] == 'search':
        key += (hash(frozenset(get_notes().items())),)  # searches go over the notes too
    return key


def _cache_part(res):
    """what of a ranking the cache keeps: its first RANK_CACHE_RESULTS"""
    res['pids'], res['scores'] = res['pids'][:RANK_CACHE_RESULTS], res['scores'][:RANK_CACHE_RESULTS]
    for k in ('pct', 'for_tag'):
        res[k] = res[k] and res[k][:RANK_CACHE_RESULTS]
    return res


def _tags_fingerprint():
    """changes with any like, downvote or neutral of the user"""
    return hash(
        tuple((k, frozenset(v)) for d in (get_tags(), get_neg_tags(), get_seen_tags()) for k, v in sorted(d.items()))
    )


def _rated(scope=None):
    """
    papers to hide as already rated: saved to any of the user's own tags (or to one in scope),
    or marked not for / neutral for one of the tags in scope (None: the own ones). a paper
    marked "not for" one tag can still be right for another, so it only disappears where it
    was rated; and what an agent saved to its agent: tags the user hasn't seen
    """
    tags, neg, seen = get_tags(), get_neg_tags(), get_seen_tags()
    names = own_tags(tags, neg, seen) if scope is None else scope
    saved = (pids for t, pids in tags.items() if t in names or not t.startswith(db.AGENT_TAG_PREFIX))
    return set().union(*saved, *(neg.get(t, ()) for t in names), *(seen.get(t, ()) for t in names))


def _filtered(pids, opt_time_filter, skip_have, scope=None, published=False):
    """
    indices of the papers that pass the time window and, with skip_have, aren't rated (see
    _rated); with published, only those that say where they were accepted or published
    """
    keep = range(len(pids))
    if opt_time_filter:
        times = get_times()[0]
        tnow = time.time()
        deltat = int(opt_time_filter) * 60 * 60 * 24  # allowed time delta in seconds
        keep = [i for i in keep if (tnow - times.get(pids[i], 0)) < deltat]
    if skip_have:
        have = _rated(scope)
        keep = [i for i in keep if pids[i] not in have]
    if published:
        venues = get_times()[3]
        keep = [i for i in keep if pids[i] in venues]
    return list(keep)


def _ranked_tags_in_turns(
    tag_names, opt_time_filter, opt_skip_have, C, opt_feats, opt_model, limit=None, published=False
):
    """
    several tags (or all) with mix=turns: one model per tag, and the tags take turns picking
    their next best paper. the default, one model trained on all the tags at once, is one
    ranking instead of one per tag, but with unrelated tags it likes papers halfway between
    topics. merging per-tag lists by score would let small tags crowd out big ones
    """
    lists, unindexed, n_pos = [], 0, 0
    for t in sorted(tag_names):
        m, u, n = svm_rank(tags=t, C=C, feats=opt_feats, model=opt_model)
        unindexed, n_pos = unindexed + u, n_pos + n
        if m is not None:
            pids, scores, pcts = _model_ranking(m, opt_time_filter, opt_skip_have == 'yes', {t}, limit, published)
            lists.append([(p, sc, pc, t) for p, sc, pc in zip(pids, scores, pcts, strict=True)])
    out, seen = [], set()
    for row in zip_longest(*lists):
        for item in row:
            if item is not None and item[0] not in seen:
                seen.add(item[0])
                out.append(item)
    return {
        'pids': [x[0] for x in out],
        'scores': [float(x[1]) for x in out],
        'pct': [x[2] for x in out],
        'for_tag': [x[3] for x in out],
        'words': [],
        'unindexed': unindexed,
        'n_pos': n_pos,
    }


def _ranked(
    opt_rank,
    opt_q,
    opt_tags,
    opt_pid,
    opt_time_filter,
    opt_skip_have,
    C,
    opt_feats,
    opt_model,
    opt_mix,
    opt_published=False,
    limit=None,
):
    """the ranked and filtered results of a query (model rankings: the best `limit`), see main()"""
    if opt_rank == 'tags' and opt_mix == 'turns':
        tag_names = own_tags(get_tags()) if opt_tags == 'all' else {t for t in opt_tags.split(',') if t}
        if len(tag_names) > 1:
            return _ranked_tags_in_turns(
                tag_names, opt_time_filter, opt_skip_have, C, opt_feats, opt_model, limit, opt_published
            )
    if opt_rank in SLOW_RANKS:
        if opt_rank == 'tags':
            m, unindexed, n_pos = svm_rank(tags=opt_tags, C=C, feats=opt_feats, model=opt_model)
        else:
            m, unindexed, n_pos = svm_rank(pid=opt_pid, C=C, feats=opt_feats, model=opt_model)
        scope = {t for t in opt_tags.split(',') if t} if opt_rank == 'tags' and opt_tags != 'all' else None
        pids, scores, pcts = [], [], []
        if m is not None:
            pids, scores, pcts = _model_ranking(m, opt_time_filter, opt_skip_have == 'yes', scope, limit, opt_published)
        return {
            'pids': pids,
            'scores': scores,
            'pct': pcts,
            'for_tag': None,
            'words': m['words'] if m is not None else [],
            'unindexed': unindexed,
            'n_pos': n_pos,
        }
    cited = references = None
    if opt_rank == 'search':
        pids, scores = search_rank(q=opt_q)
    elif opt_rank == 'cited':
        pids, scores, cited = cited_rank(tags=opt_tags)
    elif opt_rank in ('saved', 'down'):
        pids, scores = saved_rank(tags=opt_tags, neg=opt_rank == 'down')
    elif opt_rank == 'unread':
        pids, scores = unread_rank(tags=opt_tags)
    elif opt_rank == 'citing':
        pids, scores = citing_rank(opt_pid)
    elif opt_rank == 'references':
        pids, scores, references = references_rank(opt_pid)
    elif opt_rank == 'time':
        pids, scores = time_rank(opt_time_filter, opt_skip_have == 'yes', opt_published, limit)
        opt_time_filter, opt_skip_have, opt_published = '', 'no', False  # done
    else:
        pids, scores = random_rank(opt_time_filter)
        opt_time_filter = ''

    skip_have = opt_skip_have == 'yes' and opt_rank not in ('saved', 'unread', 'down', 'cited', 'citing', 'references')
    if opt_time_filter or skip_have or opt_published:
        keep = _filtered(pids, opt_time_filter, skip_have, published=opt_published)
        pids, scores = [pids[i] for i in keep], [scores[i] for i in keep]
    return {
        'pids': pids,
        'scores': scores,
        'pct': None,
        'for_tag': None,
        'words': [],
        'unindexed': 0,
        'n_pos': 0,
        'cited': cited,
        'references': references,
    }


def _notice(opt_rank, opt_pid, res, features_ok):
    """why a ranking is empty or incomplete because papers are still being processed"""
    if opt_rank not in SLOW_RANKS:
        return ''
    if not features_ok:
        return (
            "The recommendation index is still being built (this happens once, after the first start). "
            "Search and the newest papers work meanwhile; recommendations show up when it is done."
        )
    if opt_rank == 'pid' and opt_pid not in get_papers():
        return "There's no paper with this id here. Paste its link on the add page to fetch it."
    if not res['unindexed']:
        return ''
    if opt_rank == 'pid':
        return (
            "This paper was added recently and isn't in the recommendation index yet. "
            "Similar papers show up after the next index update, usually within an hour."
        )
    if res['unindexed'] == res['n_pos']:
        return (
            "The papers in this tag were added recently and aren't in the recommendation index yet. "
            "Recommendations show up after the next index update, usually within an hour."
        )
    return (
        f"{res['unindexed']} of the {res['n_pos']} papers here were added recently and only count "
        "once the recommendation index is updated, usually within an hour."
    )


@app.route('/ui/list')
def ui_list():
    """a list of papers, the app's main page (/ and its ?rank=... in the address bar): the same query"""

    # default settings
    default_rank = 'time'
    default_tags = ''
    default_time_filter = ''
    default_skip_have = 'no'
    # (page_number, u and published don't count: page 2 of the default is /?page_number=2, ?u=
    # is a shared link, and published=yes a filter on top; all stay "For you")
    # own tags: 'all' trains on those alone, so a user with only an agent's tags would land on an empty list
    if not (set(request.args) - {'page_number', 'u', 'published'}) and own_tags(get_tags()):
        # the main use: a user with tags lands on the best recent papers for them (FOR_YOU_DAYS)
        default_rank, default_tags, default_time_filter, default_skip_have = 'tags', 'all', str(FOR_YOU_DAYS), 'yes'

    # override variables with any provided options via the interface
    opt_rank = request.args.get('rank', default_rank)  # rank type, one of RANKS
    opt_q = request.args.get('q', '')  # search request in the text box
    opt_tags = request.args.get('tags', default_tags)  # tags to rank by if opt_rank == 'tags' (or list, 'saved')
    opt_pid = request.args.get('pid', '')  # pid to find nearest neighbors to
    opt_time_filter = request.args.get('time_filter', default_time_filter)  # number of days to filter by
    opt_skip_have = request.args.get('skip_have', default_skip_have)  # hide papers we already have?
    opt_svm_c = request.args.get('svm_c', '')  # C (inverse regularization) of the ranking model, '' = default
    opt_feats = request.args.get('feats', 'auto')  # auto|tfidf|emb|concat|fusion, see aslite/rank.py
    opt_model = request.args.get('model', 'auto')  # auto|svm|logreg, see aslite/rank.py
    opt_mix = request.args.get('mix', 'one')  # several tags: one model on all of them, or one per tag taking turns
    opt_published = request.args.get('published') == 'yes'  # only papers accepted/published somewhere
    opt_page_number = request.args.get('page_number', '1')  # page number for pagination

    # if a query is given, override rank to be of type "search"
    # this allows the user to simply hit ENTER in the search field and have the correct thing happen
    if opt_q:
        # the search box sits in the same form as the ranking options, so it sends the current
        # page's filters along: a search from "For you" would only find unrated papers of the
        # last 30 days. they apply only when "search" is picked under ranking options
        if request.args.get('rank') != 'search':
            opt_time_filter, opt_skip_have = '', 'no'
        opt_rank = 'search'
    # typos fixed ('difusion' -> 'diffusion'), unless the user asked for exactly what they typed
    corrected = ''
    if (
        opt_rank == 'search'
        and opt_q
        and request.args.get('exact') != 'yes'
        and not find_paper_id(opt_q)
        and not db.split_authors(opt_q)[0]  # names aren't typos
        and not note_matches(opt_q)  # a word of the user's own notes is no typo
    ):
        try:
            speller = get_speller()
            corrected = (speller and speller.correct(opt_q, get_papers().term_docs)) or ''
        except Exception as e:  # only a nicety: search what was typed
            print("typo correction failed: %s" % (e,))

    # C from the url, within sane bounds (0, nan or 1e12 would crash the fit or hold a worker
    # for a long time); None means the tuned per-model default
    try:
        C = float(opt_svm_c)
        if not (1e-4 <= C <= 1e4):
            C = None
    except ValueError:
        C = None
    if opt_rank not in RANKS:
        opt_rank = default_rank
    try:
        opt_time_filter = str(min(36500, max(1, int(opt_time_filter)))) if opt_time_filter else ''
    except ValueError:
        opt_time_filter = ''
    try:
        page_number = max(1, int(opt_page_number))
    except ValueError:
        page_number = 1
    features_ok = features_exist()
    if opt_model not in MODELS:
        opt_model = 'auto'
    if opt_mix not in ('one', 'turns'):
        opt_mix = 'one'
    if opt_feats not in FEATS or (features_ok and opt_feats != 'tfidf' and not has_embeddings(load_features())):
        opt_feats = 'auto'  # e.g. embeddings were asked for but not computed
    eff_feats = resolve_feats(load_features(), opt_feats) if features_ok else 'tfidf'
    eff_model = resolve_model(load_features(), opt_model) if features_ok else 'svm'

    # rank and filter, from the cache if this user asked the same recently
    query = (
        opt_rank,
        corrected or opt_q,
        opt_tags,
        opt_pid,
        opt_time_filter,
        opt_skip_have,
        C,
        opt_feats,
        opt_model,
        opt_mix,
        opt_published,
    )
    cacheable = opt_rank in ('search', 'tags', 'pid') and page_number * RET_NUM <= RANK_CACHE_RESULTS
    key = _rank_key(query)
    res = _rank_cache_get(key) if cacheable else None
    if res is None:
        if opt_rank in ('tags', 'pid', 'search') and rate_limited('search' if opt_rank == 'search' else 'rank'):
            return too_many('search' if opt_rank == 'search' else 'rank')
        # enough for the cache, or for this page and whether there is a next one
        res = _ranked(*query, limit=max(RANK_CACHE_RESULTS, page_number * RET_NUM + 1))
        if cacheable:
            res = _cache_part(res)
            _rank_cache_put(key, res)

    # the requested page, rendered to just the information the UI needs
    papers = []
    notice = _cited_notice(res['cited']) if res.get('cited') else _notice(opt_rank, opt_pid, res, features_ok)
    start_index = (page_number - 1) * RET_NUM
    pids = res['pids'][start_index : start_index + RET_NUM]
    has_next = len(res['pids']) > start_index + RET_NUM
    found = get_papers().get_many(pids)
    prefetch_reviews(found)
    ais = summaries_info(list(found))  # one lookup for the page, not one per card
    for i, pid in enumerate(pids, start=start_index):
        if pid not in found:
            continue  # e.g. a paper gone from the database: skip it, keeping scores aligned
        p = render_pid(pid, found[pid], ai=ais.get(pid))
        p['weight'] = res['scores'][i]
        if res['pct']:
            p['pct'] = res['pct'][i]
        if res['for_tag']:
            p['for_tag'] = res['for_tag'][i]  # picked by this tag (see _ranked_tags_in_turns)
        papers.append(p)
    add_cites(papers)
    words = res['words']
    g.metric_name = f"list:{opt_rank}"  # the kind of list, for /stats

    # the user's tags, and 'all' for all of them together (the "For you" page)
    tags = get_tags()
    rtags = [{'name': t, 'n': len(pids)} for t, pids in sorted(tags.items())]
    if rtags:
        rtags.insert(0, {'name': 'all'})

    context = page_info()
    context['papers'] = papers
    context['tags'] = rtags
    context['words'] = words
    context['words_desc'] = (
        "Here are the top 40 most positive and bottom 20 most negative tfidf word weights of the model. "
        "If they don't look great then try tuning the regularization strength hyperparameter, svm_c, above. "
        "Lower C is higher regularization."
        + (
            " (With feats=fusion these are from the tfidf half; the embedding half has no words to show.)"
            if eff_feats == 'fusion'
            else ""
        )
    )
    # the page about one tag (or 'all'): tabs for its recommendations and its saved papers
    tag_names = (
        [t for t in opt_tags.split(',') if t] if opt_rank in ('tags', 'saved', 'unread', 'down', 'cited') else []
    )
    context['tag_view'] = bool(tag_names) and all(t == 'all' or t in tags for t in tag_names)
    # the tabs' counts: saved_rank's and unread_rank's lengths, without sorting the papers by time
    saved = _saved_set(opt_tags) if context['tag_view'] else set()
    context['n_saved'] = len(saved)
    context['n_down'] = len(_saved_set(opt_tags, neg=True)) if context['tag_view'] else 0
    context['n_unread'] = len(saved - get_reads()) if saved else 0
    try:
        if not context['tag_view']:
            context['n_cited'] = 0
        elif opt_rank == 'cited':
            context['n_cited'] = len(res['pids'])  # the list on this page is that one
        else:
            context['n_cited'] = _cited_count(opt_tags)
    except Exception as e:  # refs.sqlite trouble must never break the page itself
        print("counting cited papers failed: %s" % (e,))
        context['n_cited'] = 0
    # what the other lists are, as their page's title
    days = f" of the last {opt_time_filter} days" if opt_time_filter else ''
    one = context['one'] = one_paper(opt_q) if opt_rank == 'search' else None
    about = get_papers().get_many([opt_pid]).get(opt_pid) if opt_rank in ('pid', 'citing', 'references') else None
    context['heading'] = {
        'time': 'Newest papers' + (f" (last {opt_time_filter} days)" if opt_time_filter else ''),
        'random': 'Random papers' + days,
        'search': '' if one else f'Search: {corrected or opt_q}',
        'pid': f"Similar to: {about['title']}" if about else 'Similar papers',
        'citing': f"Citing: {about['title']}" if about else 'Citing papers',
        'references': f"References of: {about['title']}" if about else 'References',
    }.get(opt_rank, '')
    context['gvars'] = {}
    context['gvars']['rank'] = opt_rank
    context['gvars']['tags'] = opt_tags
    context['gvars']['pid'] = opt_pid
    context['gvars']['time_filter'] = opt_time_filter
    context['gvars']['skip_have'] = opt_skip_have
    context['gvars']['search_query'] = opt_q
    context['gvars']['corrected'] = corrected
    context['gvars']['highlight'] = search_highlight(corrected or opt_q) if opt_rank == 'search' else []
    context['gvars']['svm_c'] = '' if C is None else str(C)
    context['gvars']['feats'] = opt_feats
    context['gvars']['model'] = opt_model
    context['gvars']['mix'] = opt_mix
    context['gvars']['published'] = opt_published
    context['gvars']['eff_feats'] = eff_feats
    context['gvars']['eff_model'] = eff_model
    # the C the model uses when the field is empty (fusion trains two models, one C each)
    context['gvars']['default_c'] = (
        f"{DEFAULT_C[(eff_model, 'tfidf')]:g} / {DEFAULT_C[(eff_model, 'emb')]:g}"
        if eff_feats == 'fusion'
        else f"{DEFAULT_C[(eff_model, eff_feats)]:g}"
    )
    context['gvars']['has_emb'] = features_ok and has_embeddings(load_features())
    context['gvars']['page_number'] = str(page_number)
    context['has_next'] = has_next
    if opt_rank == 'citing':
        notice = (
            "Only papers whose references this site has read (papers its users saved or got in a digest, "
            "and the graph page's), so the paper is likely cited more often than this."
        )
    if opt_rank == 'references':
        info = res['references']
        n = info['elsewhere']
        notice = (
            "This paper's references aren't known here yet. Its graph page reads them (from arXiv, about a minute)."
            if not info['known'] and not info['read']
            else "This paper's references couldn't be read from its files."
            if not info['known']
            else f"{n} more of its references {'is' if n == 1 else 'are'}n't on this site."
            if n
            else ''
        )
    if opt_rank == 'search' and res['pids'] and db.split_authors(opt_q)[0]:
        notice = 'Found by name, so papers of others with the same name may be among them.'
    context['notice'] = notice
    context['missing'] = missing_paper(opt_q) if opt_rank == 'search' else None
    context['for_you_days'] = FOR_YOU_DAYS
    return context


FIT_MAX = 50  # papers per /ui/fit request (a page shows RET_NUM)


@app.route('/ui/fit')
def ui_fit():
    """
    how well papers (?pids=a,b,...: a page of search results) fit the owner's tags: for each, the
    tag it fits best and where it lands in that tag's ranking among all papers ("top 2%"), and that for
    every tag (tags: {tag: pct}, the order of a card's Rate panel). one
    model per tag, the same cached ones the tag pages use; the page asks after showing its results
    """
    pids = [p for p in request.args.get('pids', '').split(',') if p][:FIT_MAX]
    names = sorted(own_tags(get_tags()))
    if not pids or not names or not features_exist():
        return {'fit': {}}
    if rate_limited('rank'):
        return too_many('rank')
    features = get_features()
    ptoi = features['ptoi']
    have = [p for p in pids if p in ptoi]
    rows = np.array([ptoi[p] for p in have], dtype=np.int64)
    best, cold = {}, 0
    for t in names:
        if not len(rows):
            break
        # a tag whose model isn't trained yet costs a fit: the call's own token pays for one, each further
        # one takes a token too (a public profile with 30 tags was 30 fits for one token). those over the
        # limit are left out of this answer and trained in the background for the next
        if not _model_ready(features, t):
            cold += 1
            if cold > 1 and rate_limited('rank'):
                if g.owner:
                    prefit_later(g.owner, t)
                continue
        m, _, _ = svm_rank(tags=t)
        if m is None:
            continue
        ok = usable(features, m['feats'])
        keep = [i for i in range(len(have)) if ok is None or ok[rows[i]]]
        if not keep:
            continue
        for i, x in zip(keep, pct(m, apply(features, m, rows[keep])), strict=True):
            b = best.setdefault(have[i], {'pct': x, 'tag': t, 'tags': {}})
            b['tags'][t] = x
            if x < b['pct']:
                b.update(pct=x, tag=t)
    g.metric_name = 'fit'
    return {'fit': best}


@app.route('/ui/inspect')
def ui_inspect():
    """one paper and the words it is indexed by (/inspect?pid=)"""

    # fetch the paper of interest based on the pid
    pid = request.args.get('pid', '')
    pdb = get_papers()
    if pid not in pdb:
        return error_page(
            'Unknown paper',
            "There's no paper with this id here. Paste its link on the add page to fetch it.",
            404,
        )

    # load the tfidf vectors, the vocab, and the idf table
    if not features_exist():
        return error_page('Not ready yet', 'The index of paper words is still being built. Try again later.', 503)
    features = load_features()
    x = features['x']
    idf = features['idf']
    ivocab = {v: k for k, v in features['vocab'].items()}
    if pid not in features['ptoi']:
        return error_page(
            'Not ready yet',
            "This paper was added recently; its words are indexed with the next update, usually within an hour.",
            503,
        )
    pix = features['ptoi'][pid]
    wixs = np.flatnonzero(np.asarray(x[pix].todense()))
    words = []
    for ix in wixs:
        words.append(
            {
                'word': ivocab[ix],
                'weight': float(x[pix, ix]),
                'idf': float(idf[ix]),
            }
        )
    words.sort(key=lambda w: w['weight'], reverse=True)

    return {
        'paper': render_pid(pid),
        'words': words,
        'words_desc': (
            "The following are the tokens and their (tfidf) weight in the paper vector. This is the actual summary "
            "that feeds into the SVM to power recommendations, so hopefully it is good and representative!"
        ),
    }


def me():
    """who is looking and what they may do: the app asks once (/ui/me), and again after logging in or out"""
    context = default_context()
    del context['not_shared']  # per page: /ui/list and /ui/digest say it
    context['allow_signup'] = ALLOW_SIGNUP
    return context


@app.route('/ui/me')
def ui_me():
    return me()


def page_info():
    """whose tags a shared page (?u=) shows, for its banner"""
    return {'owner': g.owner or '', 'viewing': g.viewing, 'not_shared': g.not_shared}


@app.route('/ui/profile')
def ui_profile():
    context = {}
    user = db.get_user(g.user) if g.user and not g.readonly else None  # the email stays private
    context['email'] = user['email'] if user else ''
    context['pending_email'] = user['pending_email'] if user else ''
    context['email_confirmed'] = (
        time.strftime('%b %d %Y', time.localtime(user['email_confirmed'])) if user and user['email_confirmed'] else ''
    )
    context['public'] = bool(user and user['public'])
    sizes = db.get_digest_sizes(g.user) if user else {}
    context['digest_tags'] = (
        [{'name': t, 'n': sizes.get(t, digest.default_size(t))} for t in sorted(get_tags())] if user else []
    )
    context['max_per_tag'] = digest.MAX_PER_TAG
    context['digest_days'] = db.get_digest_days(g.user) if user else db.DIGEST_DAYS
    context['max_digest_days'] = db.DIGEST_DAYS_MAX
    return context


def not_logged_in():
    return {'error': 'Please log in first.'}, 403


HISTORY_PAGE = 50


@app.route('/ui/history')
def ui_history():
    """the history page (/history): what changed in the user's data, by them or their agents, newest first"""
    if g.user is None or g.readonly or g.token:
        return not_logged_in()
    entries = db.get_history(g.user, request.args.get('before', type=int), HISTORY_PAGE + 1)
    more = len(entries) > HISTORY_PAGE
    entries = entries[:HISTORY_PAGE]
    shown = {e['id']: db.history_pids(e) for e in entries}
    titles = get_papers().get_many({p for pids, _ in shown.values() for p in pids})
    return {
        'entries': [
            {
                'id': e['id'],
                'time': e['time'],
                'by': e['actor'],  # '': the user on the site, else the agent's token
                'text': db.describe(e),
                'kind': e['kind'],
                'papers': [{'id': p, 'title': titles[p]['title'] if p in titles else ''} for p in shown[e['id']][0]],
                'more_papers': shown[e['id']][1],
                'can_undo': bool(e['changes']),
                'undone': e['undone'],
            }
            for e in entries
        ],
        'more': more,
        'days': db.HISTORY_DAYS,
    }


@app.route('/history/undo', methods=['POST'])
def history_undo():
    """puts back what a history entry changed (as a new entry, so an undo can be undone too)"""
    if g.user is None:
        return not_logged_in()
    r = db.undo(g.user, request.form.get('id', 0, type=int))
    if r is None:
        return {'error': 'There is no such change in your history.'}, 404
    if r['tags']:
        prefit_later(g.user, *r['tags'], 'all')
    return {'ok': True, **r}


@app.route('/digest_sizes', methods=['POST'])
def digest_sizes():
    """papers per tag in the user's digest (0 = leave the tag out)"""
    if g.user is None:
        return not_logged_in()
    try:
        db.set_digest_days(g.user, request.form.get('days', ''))
    except ValueError:
        pass
    tags = get_tags()
    for tag, n in zip(request.form.getlist('tag'), request.form.getlist('n'), strict=False):
        if tag not in tags:
            continue
        try:
            n = min(digest.MAX_PER_TAG, max(0, int(n)))
        except ValueError:
            continue
        db.set_digest_size(g.user, tag, None if n == digest.default_size(tag) else n)
    return {'ok': True}


def _local_url(url):
    """a path on this site, so redirecting there can't send anyone elsewhere (no open redirect)"""
    return url.startswith('/') and not url.startswith('//') and '\\' not in url


@app.route('/card_tab', methods=['POST'])
def card_tab():
    """what the user's paper cards open on: the AI summary or the abstract (also from a card's suggestion)"""
    if g.user is None:
        return not_logged_in()
    db.set_card_tab(g.user, request.form.get('tab', ''))
    return {'ok': True}


@app.route('/sharing', methods=['POST'])
def sharing():
    """the user's choice whether others may view their tags read-only, without the password"""
    if g.user is None:
        return not_logged_in()
    db.set_public(g.user, request.form.get('public') == '1')
    session.pop('ask_public', None)  # the question after signing up is answered
    return {'ok': True}


# what the kinds of pages on /stats are (aslite/metrics.py names them by endpoint or list)
STAT_LABELS = {
    'shell': 'The app (the same html for every address)',
    'ui_me': 'Who is logged in (once per visit)',
    'list:tags': 'Recommendations',
    'list:pid': 'Similar papers',
    'list:search': 'Search',
    'list:time': 'Newest',
    'list:random': 'Random',
    'list:saved': 'Saved papers of a tag',
    'list:down': "Doesn't fit a tag",
    'list:unread': 'To read',
    'list:cited': 'Cited by a tag',
    'list:citing': 'Papers citing a paper',
    'list:references': 'Papers a paper cites',
    'fit': 'How well papers fit your tags (search, Rate)',
    'service_worker': 'Offline helper (sw.js)',
    'robots_txt': 'robots.txt',
    'paper_page': 'Paper page for crawlers (/p/)',
    'busy': 'Turned away: busy, logged-in users first',
    'agent:search': 'Agent: search',
    'agent:rank_like': 'Agent: rank like these papers',
    'agent:recommend': 'Agent: recommendations',
    'agents.mcp': 'Agent: MCP requests (all)',
    'agents.mcp_me': 'Agent: MCP requests with a login (all)',
    'model training': 'Training a model (after a vote, or while a page waits)',
    'add': 'Rate: fits',
    'sub': 'Rate: undo fits',
    'addneg': "Rate: doesn't fit",
    'subneg': "Rate: undo doesn't fit",
    'seen': 'Rate: unsure',
    'unseen': 'Rate: undo unsure',
    'read': 'Mark read',
    'note': 'Note',
    'delete_tag': 'Delete a tag',
    'copy_tag': 'Copy a tag',
    'import_papers': 'Import papers',
    'ui_import': 'Import page',
    'ui_digest': 'Digest',
    'make_digest': 'Digest: make a fresh one',
    'digest_more': 'Digest: load more',
    'digest_sizes': 'Digest settings',
    'card_tab': 'Card setting (summary or abstract)',
    'summaries': 'AI summaries a page asks for',
    'thumb': 'Thumbnails',
    'ui_inspect': 'Paper details',
    'tag_check': 'Tag check',
    'ui_profile': 'Profile',
    'sharing': 'Public profile setting',
    'ui_stats': 'Stats',
    'ui_page': 'About, privacy, imprint',
    'ui_graph': 'Citation graph',
    'ui_graph_alike': 'Citation graph: alike papers',
    'ui_paper_id': 'Citation graph: reading a typed link',
    'graph_analyze': 'Citation graph: analyze a paper',
    'login': 'Log in',
    'logout': 'Log out',
    'agents.agents_page': 'Agents page',
    'agents.api': 'Agent: JSON API (all)',
    'agents.api_index': 'Agent: JSON API index',
    'agents.llms_txt': 'llms.txt',
    'agents.make_token': 'Agents: make an access token',
    'agents.revoke_token': 'Agents: revoke an access token',
    'agents.oauth_authorize': 'Agents: OAuth consent',
    'agents.oauth_register': 'Agents: OAuth app registration',
    'agents.oauth_token': 'Agents: OAuth token',
    'agents.oauth_server': 'Agents: OAuth metadata',
    'agents.oauth_resource': 'Agents: OAuth resource metadata',
    'ui_offline': 'Offline: the reading pack',
    'ui_offline_pdfs': 'Offline: which PDFs are ready',
    'offline_pdfs': 'Offline: ask for PDFs',
    'offline_pdf': 'Offline: a PDF',
    'unread': 'Mark unread',
    'ui_history': 'History',
    'history_undo': 'History: undo',
    'export_data': 'Export my data',
    'register_email': 'Email: set an address',
    'confirm_email': 'Email: confirm an address',
    'unsubscribe': 'Email: unsubscribe',
    'delete_account': 'Delete the account',
}

# the number of arXiv titles changes only with import_snapshot.py --titles, and counting 3M rows
# takes seconds, so each worker counts once an hour
_ref_counts = [0.0, None]


def ref_counts(rdb):
    """RefsDB.counts() for /stats, a public page: counted over the whole refs table, so once a few minutes"""
    if _ref_counts[1] is None or time.time() - _ref_counts[0] > 300:
        _ref_counts[:] = [time.time(), rdb.counts()]
    return _ref_counts[1]


_n_titles = [0.0, None]


def n_titles(rdb):
    if _n_titles[1] is None or time.time() - _n_titles[0] > 3600:
        _n_titles[:] = [time.time(), rdb.n_titles()]
    return _n_titles[1]


def fmt_seconds(s):
    if s < 1:
        return f"{s * 1000:.0f} ms"
    if s < 120:
        return f"{s:.1f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


def fmt_ago(t):
    return fmt_seconds(max(0.0, time.time() - t)) + ' ago'


STATS_ACTIVE_DAYS = 30  # /stats counts the accounts used in this many days


@app.route('/ui/stats')
def ui_stats():
    context = {}
    tarr = get_times()[2]  # newest first
    tstr = lambda t: time.strftime('%b %d %Y', time.localtime(t))
    context['num_papers'] = len(tarr)
    context['earliest_paper'] = tstr(tarr[-1]) if len(tarr) else 'N/A'  # newest first
    context['latest_paper'] = tstr(tarr[0]) if len(tarr) else 'N/A'
    tnow = time.time()
    # sorted newest first, so their negatives ascend: a binary search per window, not a pass over all
    neg = -tarr
    context['new_papers'] = [
        (h, int(np.searchsorted(neg, -(tnow - h * 3600), side='left'))) for h in (1, 6, 12, 24, 48, 72, 96)
    ]
    # how many accounts: only for those logged in (user request); a read-only view into a public profile is anyone's
    if g.user and not g.readonly:
        try:  # statistics only
            context['users'], context['active_users'] = db.count_users(tnow - STATS_ACTIVE_DAYS * 86400)
            context['active_days'] = STATS_ACTIVE_DAYS
        except Exception as e:
            print("counting users failed: %s" % (e,))

    # how long pages took over the last day, every worker together (aslite/metrics.py)
    try:
        metrics.flush()
        pages = metrics.summary(tnow - 86400)
        jobs = db.get_jobs(tnow - db.METRICS_KEEP)
    except Exception as e:  # statistics only
        print("reading timings failed: %s" % (e,))
        pages, jobs = {}, []
    # one table each for logged-in users and visitors (metrics.record stores name|who)
    context['pages'] = {'user': [], 'visitor': [], '': []}
    for full, v in sorted(pages.items(), key=lambda kv: -kv[1]['n']):
        name, _, group = full.partition('|')
        context['pages'][group if group in context['pages'] else ''].append(
            dict(
                label=STAT_LABELS.get(name) or ('Agent: ' + name[6:] if name.startswith('agent:') else name),
                n=v['n'],
                p50=fmt_seconds(v['p50']),
                p95=fmt_seconds(v['p95']),
                max=fmt_seconds(v['max']),
            )
        )
    context['visitor_slots'] = VISITOR_SLOTS

    # background work
    runs = lambda name: [j for j in jobs if j[1] == name]
    context['computes'] = [
        dict(
            ago=fmt_ago(t),
            took=fmt_seconds(sec),
            papers=i.get('papers'),
            embedded=i.get('embedded'),
            peak=i.get('peak_mb'),
            phases=', '.join(f"{k} {fmt_seconds(v)}" for k, v in i.get('phases', {}).items()),
        )
        for t, _, sec, i in reversed(runs('compute')[-5:])
    ]
    # OpenReview statuses and ratings (openreview_ingest.py): its runs, and a warning when they fail or fall
    # behind what the agent read (two days of failed runs once went unseen)
    ors = runs('openreview')
    context['openreview'] = [
        dict(ago=fmt_ago(t), took=fmt_seconds(sec), ok=i.get('ok', True), read=i.get('read'), matched=i.get('matched'),
             skipped=i.get('n_skipped', 0), first=(i.get('skipped') or [''])[0], error=i.get('error', ''),
             behind=fmt_seconds(i.get('behind') or 0) if (i.get('behind') or 0) > 3600 else '')
        for t, _, sec, i in reversed(ors[-5:])
    ]  # fmt: skip
    context['fetches'] = [
        dict(ago=fmt_ago(t), took=fmt_seconds(sec), new=i.get('new'), ok=i.get('ok', True))
        for t, _, sec, i in reversed(runs('arxiv')[-5:])
    ]
    embeds = runs('embed')
    day = [j for j in embeds if j[0] > tnow - 86400]
    n_day = sum(j[3].get('papers', 0) for j in day)
    left = embeds[-1][3].get('left') if embeds else None
    context['embed'] = (
        dict(
            sessions=len(day),
            papers=n_day,
            busy=fmt_seconds(sum(j[2] for j in day)),
            per_paper=fmt_seconds(sum(j[2] for j in day) / n_day) if n_day else '',
            last=fmt_ago(embeds[-1][0]) if embeds else '',
            left=left,
            eta=f"{left / n_day:.1f} days" if left and n_day else '',
        )
        if embeds
        else None
    )
    try:
        with db.get_refs_db() as rdb:
            enrich = dict(ref_counts(rdb))
            enrich['titles'] = n_titles(rdb)
    except Exception as e:
        print("reading refs failed: %s" % (e,))
        enrich = None
    if enrich is not None:
        day = [j for j in runs('enrich') if j[0] > tnow - 86400]
        enrich['day'] = sum(j[3].get('papers', 0) for j in day)
        enrich['left'] = runs('enrich')[-1][3].get('left') if runs('enrich') else None
    context['enrich'] = enrich
    return context


@app.route('/health')
def health():
    """for the docker healthcheck (once a minute): not counted on /stats, where it drowned out real pages"""
    return 'ok'


# -----------------------------------------------------------------------------
# the citation graph (/graph): a paper, what it cites and what cites it, from the references
# enrich_daemon.py read; any paper on it can be asked for, and the daemon reads it next

ENRICH_ON = os.environ.get('ENRICH_ENABLED', '0') == '1'
GRAPH_MAX = 150  # neighbours of one paper sent at once (a survey cites hundreds)
ANALYZE_QUEUE_MAX = 50  # papers waiting at most: each takes the daemon about a minute


def graph_nodes(ids):
    """
    what the graph shows of each paper: title, first author, year, whether it is on this site,
    whether its references are known (state: analyzed | queued | failed | new), the user's tags
    """
    ids = list(dict.fromkeys(ids))
    found = get_papers().get_many(ids)
    rdb = _refs_db()
    other = rdb.titles_of_cited([p for p in ids if p not in found])
    status = rdb.status_of(ids)
    asked = set(rdb.requested())
    saved = {}
    for t, pids in get_tags().items():
        for p in pids & set(ids):
            saved.setdefault(p, []).append(t)
    out = []
    for p in ids:
        d, st = found.get(p), status.get(p)
        if p in asked:
            state = 'queued'
        elif st and st[0] == 'ok' and not may_reread(st):
            state = 'analyzed'
        elif st and st[0] == 'ok':  # no list found by an older parser: may be asked for again
            state = 'new'
        elif st and st[2] >= 3:  # enrich_daemon.MAX_TRIES
            state = 'failed'
        else:
            state = 'new'
        authors = [a['name'] for a in d['authors']] if d else []
        out.append(
            {
                'id': p,
                'title': ' '.join((d['title'] if d else other.get(p, '')).split()),
                'authors': authors[0] + (' et al.' if len(authors) > 1 else '') if authors else '',
                'year': str(sources.year(p) or ''),
                **sources.links(p),
                'here': d is not None,
                'state': state,
                'readable': not (st and st[0] == 'ok' and not st[1]),  # analyzed, but no reference list found
                'saved': sorted(saved.get(p, [])),
            }
        )
    return out


def neighbours(pid):
    """(the papers pid cites, the analyzed papers citing it, how many references it has)"""
    rdb = _refs_db()
    _, _, rows = rdb.references_of(pid)
    cited = [c for c in dict.fromkeys(r[1] for r in rows if r[1]) if c != pid]
    citing = [c for c in rdb.citing(pid) if c != pid]
    return cited, citing, len(rows)


# the graph's second axis, topic: the main direction in which the embeddings of the root paper's
# neighbourhood differ (their first principal component). papers on similar topics then sit at
# similar heights, so threads of work show up as bands. fixed per root and features, so papers
# added later land on the same scale. ~1 ms for a few hundred papers
_axes = OrderedDict()
TOPIC_NEIGHBOURS = 300


def topic_axis(features, root, tag_pids=None):
    """the axis of root's neighbourhood, or on a tag's graph (tag_pids) the axis of the tag's papers and
    the papers they cite or are cited by, so every fetch for that graph lands on the same scale"""
    key = (root if tag_pids is None else ('tag', tuple(sorted(tag_pids))), features['_version'])
    if key in _axes:
        return _axes[key]
    if tag_pids is None:
        cited, citing, _ = neighbours(root)
        around = [root] + cited + citing
    else:
        around = sorted(tag_pids) + [p for e in _refs_db().links_of(tag_pids) for p in e]
    rows = emb_rows(features, around)
    axis = None
    if len(rows) >= 4:
        x = np.asarray(features['x_emb'][sorted(list(rows.values())[:TOPIC_NEIGHBOURS])], dtype=np.float32)
        mean = x.mean(axis=0)
        pc = np.linalg.svd(x - mean, full_matrices=False)[2][0]
        proj = (x - mean) @ pc
        if proj.max() < -proj.min():  # a fixed sign: the longer tail goes down
            pc, proj = -pc, -proj
        axis = (mean, pc, float(proj.std()) or 1.0)
    _axes[key] = axis
    while len(_axes) > 200:
        _axes.popitem(last=False)
    return axis


def emb_rows(features, pids):
    """{pid: row} of the papers that have an embedding"""
    if not has_embeddings(features):
        return {}
    mask = features.get('emb_mask')
    ptoi = features['ptoi']
    return {p: ptoi[p] for p in dict.fromkeys(pids) if p in ptoi and (mask is None or mask[ptoi[p]])}


def add_topics(features, nodes, axis):
    """each node's height on the topic axis, about -3 to 3; none for papers without an embedding"""
    rows = emb_rows(features, [n['id'] for n in nodes])
    if axis is None or not rows:
        return
    mean, pc, scale = axis
    ids = list(rows)
    proj = (np.asarray(features['x_emb'][[rows[p] for p in ids]], dtype=np.float32) - mean) @ pc / scale
    topic = dict(zip(ids, np.clip(proj, -3, 3).astype(float).round(3).tolist(), strict=True))
    for n in nodes:
        if n['id'] in topic:
            n['topic'] = topic[n['id']]


GHOSTS = 8  # papers close in content to the root paper, but not linked to it by a citation
GHOST_K = 2000  # papers the rough pass hands to the exact comparison (see ghosts; checked against a full scan)


def ghosts(features, pid, skip):
    """the papers whose embeddings are nearest to pid's, leaving out skip: related work nobody cited"""
    rows = emb_rows(features, [pid])
    if pid not in rows:
        return []
    x = features['x_emb']
    q = np.asarray(x[rows[pid]], dtype=np.float32)
    want = GHOSTS + len(skip) + 1
    if features.get('x_coarse') is not None and features.get('coarse_proj') is not None:
        # two stages, as the rankings (rank.shortlist): the rough pass over the int8 index picks the papers
        # worth comparing, only those are read from x_emb (the full scan read all of it, 0.7 GB on 657k papers)
        okm = _scorable(features, 'emb')[0]
        cand = scoring.rough_top(features, features['coarse_proj'].T @ q, None, okm, max(GHOST_K, 4 * want))
        sims = np.asarray(x[cand], dtype=np.float32) @ q
        top = np.argsort(-sims, kind='stable')[:want]
        pids = features['pids']
        out = [(pids[cand[i]], float(sims[i])) for i in top if pids[cand[i]] not in skip and pids[cand[i]] != pid]
        return out[:GHOSTS]
    sims = np.empty(x.shape[0], dtype=np.float32)
    for i in range(0, x.shape[0], 65536):  # in chunks: never a float copy of the whole matrix
        sims[i : i + 65536] = np.asarray(x[i : i + 65536], dtype=np.float32) @ q
    mask = features.get('emb_mask')
    if mask is not None:
        sims[~np.asarray(mask, dtype=bool)] = -1
    top = np.argpartition(-sims, want)[:want]
    pids = features['pids']
    out = [(pids[i], float(sims[i])) for i in top[np.argsort(-sims[top])] if pids[i] not in skip and pids[i] != pid]
    return out[:GHOSTS]


def alike_nodes(features, pid, skip, axis):
    """ghosts() as graph nodes, with their similarity and their height on the topic axis"""
    near = ghosts(features, pid, skip)
    nodes = graph_nodes([p for p, _ in near])
    for n, (_, sim) in zip(nodes, near, strict=True):
        n['similarity'] = round(sim, 3)
    add_topics(features, nodes, axis)
    return nodes


# a tag's graph (/graph?tag=): the tag's papers (the newest TAG_GRAPH_PAPERS), the links among them,
# and the papers outside it that several of them cite or that cite several of them (their common
# ground and what built on them; one is enough for a tag of up to TAG_GRAPH_FEW papers), the most
# linked TAG_GRAPH_MORE. a click on a paper spreads out all its citations, as on a paper's graph
TAG_GRAPH_PAPERS = 300
TAG_GRAPH_MORE = 300
TAG_GRAPH_FEW = 5


def tag_papers(tag):
    """all pids of the page owner's tag ('all': every tag), newest first, or None if there's no such tag"""
    tags = get_tags()
    pids = set().union(*tags.values()) if tag == 'all' else tags.get(tag)
    if not pids:
        return None
    times = get_times()[0]
    return sorted(pids, key=lambda p: -times.get(p, 0))


def no_tag_graph(tag):
    """why a tag's graph can't be shown: a link to someone's tag needs their profile public (u=)"""
    if g.not_shared:
        return (
            "@%s's profile isn't public (or there is no such user), so their tags can't be shown (its owner can make it public on their profile)."
            % g.not_shared
        )
    if g.owner is None:
        return 'Log in to see the graph of one of your tags, or open a link that names its owner.'
    who = 'you have' if g.owner == g.user else '@%s has' % g.owner
    return 'There is no tag "%s" with saved papers that %s.' % (tag, who)


def tag_graph(tag_pids):
    """(ids, outside papers linked to the tag): the tag's papers, then the most linked outside ones"""
    inside = set(tag_pids)
    links = Counter()
    for a, b in _refs_db().links_of(tag_pids):
        if a in inside and b not in inside:
            links[b] += 1
        elif b in inside and a not in inside:
            links[a] += 1
    least = 1 if len(inside) <= TAG_GRAPH_FEW else 2
    more = [p for p, k in links.most_common() if k >= least][:TAG_GRAPH_MORE]
    return list(tag_pids) + more


@app.route('/ui/graph')
def ui_graph():
    """
    one paper's neighbourhood: the papers it cites and the analyzed ones citing it, with the links
    among them, each with its height on the root paper's topic axis; for the root itself also the
    papers closest to it in content that no citation links to it. with tag= (and no pid) a tag's
    graph (tag_graph), with tag= and pid a paper's neighbourhood on the tag's topic axis
    """
    pid = request.args.get('pid', '').strip()
    root = request.args.get('root', '').strip() or pid
    tag = request.args.get('tag', '').strip()
    tag_pids, n_tag = None, 0
    if tag:
        tag_pids = tag_papers(tag)
        if tag_pids is None:
            return {'error': no_tag_graph(tag)}, 404
        n_tag, tag_pids = len(tag_pids), tag_pids[:TAG_GRAPH_PAPERS]
        if not pid:
            root = ''
    if (pid or not tag) and not is_paper_id(pid) or root and not is_paper_id(root):
        return {'error': 'Not a paper id.'}, 400
    rdb = _refs_db()
    if pid:
        cited, citing, n_refs = neighbours(pid)
        ids = [pid] + cited[:GRAPH_MAX] + citing[:GRAPH_MAX]
    else:
        cited, citing, n_refs = [], [], 0
        ids = tag_graph(tag_pids)
    nodes = graph_nodes(ids)
    if tag_pids is not None:
        inside = set(tag_pids)
        for n in nodes:
            n['intag'] = n['id'] in inside
    near = []
    try:  # the topic axis and the related papers only decorate the graph
        if features_exist():
            features = get_features()
            axis = topic_axis(features, root, tag_pids) if tag_pids is not None else topic_axis(features, root)
            add_topics(features, nodes, axis)
            if pid and pid == root and not rate_limited('rank'):  # reads every embedding once
                near = alike_nodes(features, pid, set(ids), axis)
    except Exception as e:
        print("graph topics of %s: %s" % (pid or tag, e))
    return {
        'tag': tag,
        'n_tag': n_tag,
        'pid': pid,
        'nodes': nodes,
        'ghosts': near,
        'edges': rdb.edges_among(ids),
        'n_refs': n_refs,
        'n_cited': len(cited),
        'n_citing': len(citing),
        'queue': rdb.requested(),
        'enrich_on': ENRICH_ON,
    }


@app.route('/ui/graph/alike')
def ui_graph_alike():
    """the papers closest to pid in content that it neither cites nor is cited by, for the graph's side panel"""
    pid = request.args.get('pid', '').strip()
    root = request.args.get('root', '').strip() or pid
    tag = request.args.get('tag', '').strip()
    if not is_paper_id(pid) or not tag and not is_paper_id(root):
        return {'error': 'Not a paper id.'}, 400
    if not features_exist():
        return {'pid': pid, 'ghosts': []}
    if rate_limited('rank'):
        return too_many('rank')
    cited, citing, _ = neighbours(pid)
    features = get_features()
    try:
        tag_pids = (tag_papers(tag) or [])[:TAG_GRAPH_PAPERS] if tag else None
        axis = topic_axis(features, root, tag_pids) if tag_pids else topic_axis(features, root)
        near = alike_nodes(features, pid, {pid, *cited, *citing}, axis)
    except Exception as e:
        print("graph alike of %s: %s" % (pid, e))
        near = []
    return {'pid': pid, 'ghosts': near}


@app.route('/ui/paper_id')
def ui_paper_id():
    """
    the paper id in a link or id someone typed (the graph's open box): every site's links are known here,
    never fetched. anything else is searched for by its words (title, authors), and the best few
    papers come back to pick from
    """
    q = request.args.get('q', '')[:500].strip()
    pid = find_paper_id(q)
    if pid is not None:
        return {'pid': pid}
    if len(q) < 3:
        return {'error': 'Type a paper id, a link, or words of its title.'}, 400
    if rate_limited('search'):
        return too_many('search')
    pids = get_papers().search(q, limit=GRAPH_PICK)[0]
    got = get_papers().get_many(pids)
    matches = []
    for p in pids:
        d = got.get(p)
        if d is None:
            continue
        names = [a['name'] for a in d['authors']]
        matches.append(
            {
                'pid': p,
                'title': d['title'],
                'authors': (names[0] + (' et al.' if len(names) > 1 else '')) if names else '',
                'year': time.gmtime(d['_time']).tm_year,
            }
        )
    if not matches:
        return {'error': 'No paper here matches that. Try other words, or its arXiv id or link.'}, 404
    return {'matches': matches}


@app.route('/graph/analyze', methods=['POST'])
def graph_analyze():
    """asks enrich_daemon.py to read a paper's references next; one not on this site is fetched first"""
    if g.user is None:
        return not_logged_in()
    if not ENRICH_ON:
        return {'error': "Reading papers' references is turned off on this server (ENRICH_ENABLED)."}, 400
    pid = request.form.get('pid', '').strip()
    if not is_paper_id(pid):
        return {'error': 'Not a paper id.'}, 400
    rdb = _refs_db()
    st = rdb.status_of([pid]).get(pid)
    if st and st[0] == 'ok' and not may_reread(st):
        return {'state': 'analyzed'}
    if pid in rdb.requested():
        return {'state': 'queued'}
    if len(rdb.requested()) >= ANALYZE_QUEUE_MAX:
        return {'error': 'Many papers are waiting to be read already. Try again in a few minutes.'}, 429
    if rate_limited('analyze'):
        return too_many('analyze')
    if pid not in get_papers():  # cited, but outside this site's categories: its metadata first
        _, fetched, over, failed, twins = fetch_missing([pid])
        if pid in twins:  # on arXiv too: its references are read there, under the arXiv id
            twin = twins[pid]
            if twin not in get_papers():
                return {
                    'error': f"It is on {source_of(twin).label} too ({twin}), which could not be fetched now. Try again later."
                }, 503
            st = rdb.status_of([twin]).get(twin)
            if not (st and st[0] == 'ok' and not may_reread(st)) and twin not in rdb.requested():
                rdb.request(twin)
            return {'state': 'elsewhere', 'same_as': twin}
        if pid not in fetched:
            where = source_of(pid).label
            if pid in over:
                return {'error': "Over today's limit of papers fetched from other sites. Try again tomorrow."}, 429
            if pid in failed:
                return {'error': not_reached(pid).capitalize() + '.'}, 503
            return {'error': f"{where[0].upper() + where[1:]} doesn't know this paper."}, 404
    rdb.request(pid)
    return {'state': 'queued'}


# operator details for the privacy policy and imprint, from the environment (see .env.example)
OPERATOR = {k: os.environ.get('OPERATOR_' + k.upper(), '') for k in ('name', 'address', 'email', 'hosting')}
TEXT_PAGES = ('about', 'privacy', 'imprint')


@app.route('/ui/page/<name>')
def ui_page(name):
    """the text pages, as html the app shows: they stay templates (templates/pages/), the legal ones checked in with the code"""
    if name not in TEXT_PAGES:
        return {'error': 'no such page'}, 404
    return {
        'html': render_template(
            f'pages/{name}.html', operator=OPERATOR, categories=categories_text(), sites=sources.sites_text()
        )
    }


# -----------------------------------------------------------------------------
# reading offline (static/app/offline.js, on a plane): the app keeps a pack of the user's papers
# on the device (/ui/offline: To read, the latest digest, the best of For you, with their AI
# summaries), and their PDFs, which enrich_daemon.py downloads (one request per paper, at its
# polite pace) and /offline/pdf hands to this user only, for db.OFFLINE_KEEP_DAYS. static/app/sw.js
# serves the site from the device when there is no network

OFFLINE_TO_READ = 40  # papers of To read in the pack, newest first
OFFLINE_FOR_YOU = 20  # papers of For you (all tags, FOR_YOU_DAYS) besides those
OFFLINE_SAVED_MAX = 1000  # the rest of the saved papers, read ones too, for searching offline (no thumbnails)
OFFLINE_REFS_MAX = 150  # references per paper in the pack, for saving cited papers offline
OFFLINE_PDF_MAX = 60  # PDFs on a user's device at once (the newest set replaces the last)
OFFLINE_QUEUE_MAX = 500  # PDFs waiting for the daemon, everyone's together
ENRICH_PAUSE = float(os.environ.get('ENRICH_PAUSE') or 20)  # the daemon's, for the time estimate


def pdf_offline_states(pids):
    """{pid: ready | waiting | failed | ''} of these papers' PDFs for the user ('': not asked for)"""
    asked = db.offline_pdfs(g.user)
    st = db.pdf_states(p for p in pids if p in asked)
    out = {}
    for p in pids:
        s = st.get(p)
        if p not in asked:
            out[p] = ''
        elif s is None or (s[0] == 'error' and s[2] < db.PDF_TRIES):
            out[p] = 'waiting'
        else:
            out[p] = 'ready' if s[0] == 'ok' else 'failed'
    return out


def _pdf_wait():
    """seconds until the last PDF waiting now is there, roughly"""
    return int(len(db.pdfs_wanted()) * (ENRICH_PAUSE + 2))


@app.route('/ui/offline')
def ui_offline():
    """the reading pack: sections of paper cards, as the app stores them on the device"""
    if not own_page() or g.token:
        return not_logged_in()
    sections, taken = [], set()
    papers = get_papers()

    def add(key, title, pids, tag='', extra=False, again=False):
        # again: the section shows its papers even if an earlier one has them (the digest, as it was sent)
        pids = [p for p in dict.fromkeys(pids) if again or p not in taken]
        found = papers.get_many(pids)
        ais = summaries_info(list(found))  # one lookup, not one per paper (up to OFFLINE_SAVED_MAX of them)
        prefetch_reviews(found)
        cards = [render_pid(p, found[p], thumb=not extra, ai=ais.get(p)) for p in pids if p in found]
        taken.update(c['id'] for c in cards)
        if cards:
            # extra: there to be searched, so the page shows it closed and gets no summaries or PDFs for it
            sections.append({'key': key, 'title': title, 'tag': tag, 'papers': cards, 'extra': extra})

    add('toread', 'To read', unread_rank('all')[0][:OFFLINE_TO_READ])
    d = db.get_digest(g.user)
    if d:
        for s in d['sections']:
            add('digest', 'Digest: ' + s['tag'], [p for p, _ in s['papers']], tag=s['tag'], again=True)
    if get_tags() and features_exist():
        try:
            # the For you page's own query: the ranking it left in the cache, if the user just saw it
            query = ('tags', '', 'all', '', str(FOR_YOU_DAYS), 'yes', None, 'auto', 'auto', 'one', False)
            key = _rank_key(query)
            res = _rank_cache_get(key)
            if res is None:
                res = _cache_part(_ranked(*query, limit=RANK_CACHE_RESULTS))
                _rank_cache_put(key, res)
            add('foryou', 'For you', [p for p in res['pids'] if p not in taken][:OFFLINE_FOR_YOU])
        except Exception as e:  # the pack still has the rest
            print("offline pack, for you: %s" % (e,))
    add('saved', 'All other saved papers', saved_rank('all')[0][:OFFLINE_SAVED_MAX], extra=True)
    states = pdf_offline_states(list(taken))
    add_cites([c for s in sections for c in s['papers']])
    refs = offline_refs([c['id'] for s in sections if not s['extra'] for c in s['papers']])
    for s in sections:
        for c in s['papers']:
            c['offline_pdf'] = states[c['id']]
            if c['id'] in refs:
                c['refs'] = refs[c['id']]
    return {
        'sections': sections,
        'digest_time': time.strftime('%b %d', time.localtime(d['time'])) if d else '',
        'tags': sorted(own_tags(get_tags())),
        'made': time.time(),
        'pdfs_on': ENRICH_ON,
        'pdf_max': OFFLINE_PDF_MAX,
        'keep_days': db.OFFLINE_KEEP_DAYS,
        'warm': offline_files(),
        'stopwords': sorted(ENGLISH_STOP_WORDS),  # for searching the pack as the site searches
    }


def offline_refs(pids):
    """
    {pid: [reference]} of the pack's papers, so cited papers can be saved to a tag offline: each
    {title, id (the paper's, if a site of ours knows it, else None), here (in papers.sqlite), url,
    saved (the user's tags it is in)}. decorates the pack: an error leaves the references out
    """
    out = {}
    try:
        rdb = _refs_db()
        rows = {p: rdb.references_of(p)[2][:OFFLINE_REFS_MAX] for p in dict.fromkeys(pids)}
        cited = {r[1] for rs in rows.values() for r in rs if r[1]}
        found = get_papers().get_many(cited)
        tags = get_tags()
        for pid, rs in rows.items():
            if not rs:
                continue
            refs = []
            for _, c, title, doi, raw in rs:
                here = c in found
                url = sources.links(c)['url'] if c else (f'https://doi.org/{doi}' if doi else '')
                refs.append(
                    {
                        'title': found[c]['title'] if here else (title or raw)[:300],
                        'id': c,
                        'here': here,
                        'url': url,
                        'saved': [t for t, ps in tags.items() if c in ps] if c else [],
                    }
                )
            out[pid] = refs
    except Exception as e:  # the pack still has the papers
        print("offline pack, references: %s" % (e,))
        return {}
    return out


def offline_files():
    """the static files a page loads only when needed (KaTeX for math, the PDF reader's), for the device to have them offline"""
    vendor = os.path.join(app.static_folder, 'vendor')
    out = []
    for d in sorted(os.listdir(vendor)):
        if d.startswith('katex-'):
            base = f'/static/vendor/{d}/'
            out += [base + 'katex.min.css', base + 'katex.min.js', base + 'contrib/auto-render.min.js']
            fonts = os.path.join(vendor, d, 'fonts')
            out += [base + 'fonts/' + f for f in sorted(os.listdir(fonts)) if f.endswith('.woff2')]
        if d.startswith('pdfjs-dist-'):  # the reader (static/app/reader.js): its worker and the standard 14 fonts
            base = f'/static/vendor/{d}/'
            out += [base + 'build/pdf.worker.min.mjs']
            fonts = os.path.join(vendor, d, 'standard_fonts')
            out += [base + 'standard_fonts/' + f for f in sorted(os.listdir(fonts)) if not f.startswith('LICENSE')]
    return out


@app.route('/offline/pdfs', methods=['POST'])
def offline_pdfs():
    """the papers whose PDFs the device wants now (form field pids, comma-separated, in order; it
    replaces the earlier ones, at most OFFLINE_PDF_MAX): enrich_daemon.py fetches them"""
    if g.user is None or g.token:
        return not_logged_in()
    if not ENRICH_ON:
        return {'error': 'Downloading PDFs is turned off on this server (ENRICH_ENABLED).'}, 400
    papers = get_papers()
    pids = [p for p in dict.fromkeys(request.form.get('pids', '').split(',')) if p and p in papers]
    keep, left_out = pids[:OFFLINE_PDF_MAX], len(pids[OFFLINE_PDF_MAX:])
    asked = db.offline_pdfs(g.user)
    new = [p for p in keep if p not in asked]
    if new and rate_limited('offline'):
        return too_many('offline')
    if len(db.pdfs_wanted()) + len(new) > OFFLINE_QUEUE_MAX:
        return {'error': 'Many PDFs are waiting to be fetched already. Try again in an hour.'}, 429
    # the whole set the device wants: papers read or gone from the pack make room (asking again keeps them longer)
    db.set_pdfs(g.user, keep)
    return {'pdfs': pdf_offline_states(pids), 'left_out': left_out, 'wait': _pdf_wait()}


@app.route('/ui/offline/pdfs')
def ui_offline_pdfs():
    """how far the PDFs of these papers are (pids, comma-separated)"""
    if g.user is None or g.token:
        return not_logged_in()
    pids = [p for p in request.args.get('pids', '').split(',')[: OFFLINE_PDF_MAX * 2] if p]
    states = pdf_offline_states(pids)
    ready = [p for p, st in states.items() if st == 'ready']
    sizes = {p: s[1] for p, s in db.pdf_states(ready).items() if s[1]}
    return {'pdfs': states, 'sizes': sizes, 'wait': _pdf_wait()}


@app.route('/offline/pdf/<path:pid>')
def offline_pdf(pid):
    """a downloaded PDF, only for the user who asked for it"""
    path = db.pdf_file(pid, g.user) if g.user and not g.token else None
    if path is None:
        return {'error': 'no such PDF here'}, 404
    resp = send_file(
        os.path.abspath(path), mimetype='application/pdf', download_name=pid.replace('/', '_') + '.pdf', max_age=0
    )
    resp.headers['Cache-Control'] = 'private, no-cache'
    # the site's CSP is for its own pages: browsers' PDF viewers may not work under it
    resp.headers['Content-Security-Policy'] = "frame-ancestors 'none'"
    return resp


# every list here is computed per request (similar papers train a model each, ~0.5 s), and crawlers
# opened tens of thousands of them a day: well-behaved ones get the front page and the text pages
# AI agents are welcome (user decision): the JSON API, MCP and llms.txt stay open to them
ROBOTS_TXT = """User-agent: *
Allow: /$
Allow: /api/
Allow: /api$
Allow: /mcp
Allow: /agents$
Allow: /about
Allow: /privacy
Allow: /imprint
Allow: /llms.txt
Allow: /p/
Allow: /static/
Allow: /ui/me$
Allow: /ui/list$
Allow: /ui/page/
Disallow: /
"""


PAPER_PAGE_LINKS = 50  # papers it cites / citing it, linked from a crawler's paper page


@app.route('/p/<path:pid>')
def paper_page(pid):
    """
    a paper as a plain page with no script, linked (hidden) from every card for crawlers: the same
    text as the app's pages for a few milliseconds, where the costly paths (similar, graph, citing)
    have no address in the app until a person reaches for them. no session (COOKIELESS), so a proxy may cache it
    """
    g.user, g.readonly, g.owner, g.viewing, g.not_shared = (
        None,
        False,
        None,
        False,
        None,
    )  # cookieless: base.html's header shows "log in"
    found = get_papers().get_many([pid])
    if pid not in found:
        return error_page('Not found', 'There is no paper with this id here.', 404)
    d = found[pid]
    p = dict(
        id=pid,
        title=d['title'],
        authors=', '.join(a['name'] for a in d['authors']),
        time=d['_time_str'],
        summary=d['summary'],
        venue=d.get('venue', ''),
        **sources.links(pid),
    )
    lists = []
    try:  # its references and citing papers known here: more cheap pages to go on to
        cited, citing, _ = neighbours(pid)
        for title, ids in (('It cites', cited[:PAPER_PAGE_LINKS]), ('Cited by', citing[:PAPER_PAGE_LINKS])):
            near = get_papers().get_many(ids)
            lists.append(
                (title, [dict(id=i, title=near[i]['title'], time=near[i]['_time_str']) for i in ids if i in near])
            )
    except Exception as e:
        print("paper page refs of %s: %s" % (pid, e))
    resp = app.response_class(render_template('paper.html', p=p, lists=lists, user=None))
    resp.headers['Cache-Control'] = 'public, max-age=86400'
    return resp


@app.route('/robots.txt')
def robots_txt():
    return app.response_class(ROBOTS_TXT, mimetype='text/plain')


@app.route('/sw.js')
def service_worker():
    """the service worker (static/app/sw.js): its address decides which pages it serves, so it lives at /"""
    resp = send_file(os.path.join(app.static_folder, 'app', 'sw.js'), mimetype='text/javascript', max_age=0)
    resp.headers['Cache-Control'] = 'no-cache'
    return resp


# every page of the site is the app (static/app): one html file that loads its modules, which
# then fetch the page's data from /ui/. the addresses stay what they were, so links and
# bookmarks keep working
APP_PAGES = (
    '/',
    '/digest',
    '/profile',
    '/import',
    '/inspect',
    '/stats',
    '/agents',
    '/history',
    '/graph',
    '/offline',
    '/read',
) + tuple('/' + p for p in TEXT_PAGES)
SHELL_FILE = os.path.join(app.static_folder, 'app', 'index.html')
STATIC_REF = re.compile(r'"/static/([^"?]+\.(?:js|css))"')
IMPORT_MAP = re.compile(r'<script type="importmap">(.*?)</script>', re.S)


_shell = [
    {}
]  # the built page, swapped in one piece: {'key': mtimes it was built from, 'refs': its static files, 'text', 'csp'}


def shell():
    """
    the app's html: every /static url in it gets its file's mtime (?v=), like url_for does, so
    the modules can be cached for good and an update still reaches everyone. the CSP allows
    the one inline script, the import map, by its hash. built once and kept until index.html or
    one of its files changes (checked by their mtimes: ~30 url_for calls were half the request)
    """
    built = _shell[0]
    try:
        key = (os.path.getmtime(SHELL_FILE), *(os.path.getmtime(f) for f in built.get('refs', ())))
    except OSError:
        key = None
    if key is None or built.get('key') != key:
        with open(SHELL_FILE) as f:
            text = f.read()
        refs = [os.path.join(app.static_folder, r) for r in STATIC_REF.findall(text)]
        text = STATIC_REF.sub(lambda m: '"' + url_for('static', filename=m.group(1)) + '"', text)
        m = IMPORT_MAP.search(text)
        digest_ = base64.b64encode(hashlib.sha256(m.group(1).encode()).digest()).decode() if m else ''
        csp = CSP.replace("script-src 'self'", f"script-src 'self' 'sha256-{digest_}'")
        try:
            key = (os.path.getmtime(SHELL_FILE), *(os.path.getmtime(f) for f in refs))
        except OSError:
            key = None  # a file missing: built again next time
        built = {'key': key, 'refs': refs, 'text': text, 'csp': csp}
        _shell[0] = built
    resp = app.response_class(built['text'], mimetype='text/html')
    resp.headers['Cache-Control'] = 'no-cache'
    resp.headers['Content-Security-Policy'] = built['csp']
    return resp


for _path in APP_PAGES:
    app.add_url_rule(_path, 'shell', shell, methods=['GET'])


# -----------------------------------------------------------------------------
# tag related endpoints: add, delete tags for any paper


def _check_tag(tag):
    if g.user is None:
        return "error, not logged in"
    if tag in ('all', 'null'):
        return "error, cannot use the protected tag '%s'" % (tag,)
    if not tag or len(tag) > 100:
        return "error, tags are 1-100 characters"
    if tag in ('.', '..'):
        return "error, a tag can't be named '.' or '..'"  # browsers rewrite them in /add/<pid>/<tag> urls
    if any(c in tag for c in '/,') or not tag.isprintable():
        # '/' can't go through the /add/<pid>/<tag> routes, ',' separates tags in ?tags=
        return "error, tags can't contain '/' or ','"
    return None


@app.route('/add/<pid>/<tag>', methods=['POST'])
def add(pid=None, tag=None):
    err = _check_tag(tag)
    if err:
        return err
    if pid not in get_papers():
        return "error, unknown paper %s" % (pid,)
    db.tag_paper(g.user, pid, tag)  # replaces a downvote: a paper can't be both liked and downvoted
    prefit_later(g.user, tag, 'all')
    print("added paper %s to tag %s for user %s" % (pid, tag, g.user))
    return "ok"


@app.route('/sub/<pid>/<tag>', methods=['POST'])
def sub(pid=None, tag=None):
    if g.user is None:
        return "error, not logged in"
    if not db.untag_paper(g.user, pid, tag):
        return "user doesn't have paper %s in tag %s" % (pid, tag)
    prefit_later(g.user, tag, 'all')
    return "ok removed pid %s from tag %s" % (pid, tag)


@app.route('/addneg/<pid>/<tag>', methods=['POST'])
def addneg(pid=None, tag=None):
    """downvote: this paper is NOT what the tag is about. used as an explicit negative"""
    err = _check_tag(tag)
    if err:
        return err
    if pid not in get_papers():
        return "error, unknown paper %s" % (pid,)
    db.tag_paper(g.user, pid, tag, neg=True)
    prefit_later(g.user, tag, 'all')
    print("downvoted paper %s for tag %s for user %s" % (pid, tag, g.user))
    return "ok"


@app.route('/subneg/<pid>/<tag>', methods=['POST'])
def subneg(pid=None, tag=None):
    if g.user is None:
        return "error, not logged in"
    if not db.untag_paper(g.user, pid, tag, neg=True):
        return "user hasn't downvoted paper %s for tag %s" % (pid, tag)
    prefit_later(g.user, tag, 'all')
    return "ok removed downvote of pid %s for tag %s" % (pid, tag)


@app.route('/read/<pid>', methods=['POST'])
def read(pid=None):
    """the user has read this paper: it leaves the To read tab"""
    if g.user is None:
        return "error, not logged in"
    if pid not in get_papers():
        return "error, unknown paper %s" % (pid,)
    db.set_read(g.user, pid)
    return "ok"


@app.route('/note/<pid>', methods=['POST'])
def note(pid=None):
    """the user's note on a paper (empty deletes it)"""
    if g.user is None:
        return "error, not logged in"
    if pid not in get_papers():
        return "error, unknown paper %s" % (pid,)
    db.set_note(g.user, pid, request.form.get('text', ''))
    return "ok"


@app.route('/unread/<pid>', methods=['POST'])
def unread(pid=None):
    if g.user is None:
        return "error, not logged in"
    db.set_read(g.user, pid, False)
    return "ok"


@app.route('/seen/<pid>/<tag>', methods=['POST'])
def seen(pid=None, tag=None):
    """unsure: seen it, no verdict. hidden from later digests, not used for training"""
    err = _check_tag(tag)
    if err:
        return err
    if pid not in get_papers():
        return "error, unknown paper %s" % (pid,)
    db.tag_paper(g.user, pid, tag, neg=db.SEEN)
    prefit_later(g.user, tag, 'all')  # it replaces a like or downvote of the tag, if there was one
    return "ok"


@app.route('/unseen/<pid>/<tag>', methods=['POST'])
def unseen(pid=None, tag=None):
    if g.user is None:
        return "error, not logged in"
    if not db.untag_paper(g.user, pid, tag, neg=db.SEEN):
        return "paper %s isn't rated unsure for tag %s" % (pid, tag)
    return "ok"


@app.route('/del/<tag>', methods=['POST'])
def delete_tag(tag=None):
    if g.user is None:
        return "error, not logged in"

    if not db.delete_tag(g.user, tag):
        return "user does not have this tag"
    prefit_later(g.user, 'all')

    print("deleted tag %s for user %s" % (tag, g.user))
    return "ok"


@app.route('/copy_tag', methods=['POST'])
def copy_tag():
    """takes over a tag someone shares: its papers and downvotes, into one of the user's own tags"""
    if g.user is None:
        return not_logged_in()
    owner, tag = request.form.get('owner', ''), request.form.get('tag', '')
    new = request.form.get('as', '').strip() or tag
    o = db.get_user(owner) if owner != g.user else None
    likes = db.get_tags(owner).get(tag) if o and o['public'] else None
    if not likes:
        return error_page('Not shared', "This tag isn't shared (anymore), or it doesn't exist.", 404)
    err = _check_tag(new)
    if err:
        return error_page("Can't use that name", err.removeprefix('error, ').capitalize() + '.', 400)
    if rate_limited('copy'):
        return too_many('copy')
    mine = db.get_tags(g.user).get(new, set())
    with db.action(g.user, 'copy tag', new):  # one entry in the history, undone at once
        for pid in likes:
            db.tag_paper(g.user, pid, new)
        for pid in db.get_tags(owner, neg=True).get(tag, set()) - likes - mine:
            db.tag_paper(g.user, pid, new, neg=True)  # downvotes too, unless the user likes the paper there
    prefit_later(g.user, new, 'all')
    print("user %s copied tag %s of %s as %s" % (g.user, tag, owner, new))
    return {'ok': True, 'url': '/?rank=tags&tags=%s&skip_have=yes' % quote(new, safe='')}


def fetch_missing(wanted):
    """
    fetches the papers of `wanted` (ids of any source) that aren't here from where they live,
    within the user's and everyone's daily limits (one request per `batch` ids of a source,
    through its slot, see aslite/sources.py). A paper from another site that is on arXiv too
    (same title) is stored as the arXiv one, so no paper is here twice: twins maps its id to
    the arXiv id, which stands in for it in the sets. returns (were here, fetched now, over the
    limit, their site not reached, twins); the rest weren't found
    """
    pdb = get_papers()
    have = set(pdb.get_many(wanted))
    missing = [p for p in wanted if p not in have]
    day_ago = time.time() - 86400
    budget = min(FETCH_LIMIT_USER - db.count_fetches(day_ago, g.user), FETCH_LIMIT_TOTAL - db.count_fetches(day_ago))
    to_fetch, over = missing[: max(0, budget)], set(missing[max(0, budget) :])
    fetched, failed, twins = set(), set(), {}

    def fetch(src, batch):
        try:
            with src.slot():
                found = src.fetch(batch)
        except Exception as e:  # the site is down or rate limiting us: report it, don't retry here
            print("%s fetch failed: %s" % (src.name, e))
            return None
        finally:
            for pid in batch:
                db.log_fetch(g.user, pid)  # misses count too: each one was a request
        return found

    # the other sites first, one paper per request: their twins on arXiv then join arXiv's batches
    arxiv_ids = [p for p in to_fetch if source_of(p) is sources.ARXIV]
    budget -= len(to_fetch) - len(arxiv_ids)  # what the other sites take; arXiv's (and the twins) below
    for src in sources.OTHERS:
        mine = [p for p in to_fetch if source_of(p) is src]
        if mine and src.unavailable():  # not set up on this server (OpenReview's account): no request
            failed |= set(mine)
            continue
        for batch in (mine[i : i + src.batch] for i in range(0, len(mine), src.batch)):
            found = fetch(src, batch)
            if found is None:
                failed |= set(batch)
                continue
            for pid, paper in found.items():
                twin, whole, searched = find_twin(pdb, paper, search=budget > 0)
                budget -= searched  # an arXiv search counts as a fetch
                if twin is None:
                    pdb.upsert([paper])
                    fetched.add(pid)
                    continue
                twins[pid] = twin
                if twin in have or twin in pdb:
                    have.add(twin)
                elif whole:  # the search answers with the whole paper
                    pdb.upsert([whole])
                    fetched.add(twin)
                elif twin not in arxiv_ids:
                    arxiv_ids.append(twin)
    for i in range(0, len(arxiv_ids), sources.ARXIV.batch):
        batch = arxiv_ids[i : i + sources.ARXIV.batch]
        if budget <= 0:
            over |= set(batch)
            continue
        batch, over_now = batch[:budget], batch[budget:]
        over |= set(over_now)
        budget -= len(batch)
        found = fetch(sources.ARXIV, batch)
        if found is None:
            failed |= set(batch)
            continue
        pdb.upsert(found.values())
        fetched |= set(found)
    if fetched:
        db.request_compute()
    return have, fetched, over, failed, twins


def not_reached(pid):
    """why a paper of `failed` (fetch_missing) wasn't fetched, for people"""
    src = source_of(pid)
    return src.unavailable() or getattr(src, 'waiting', '') or f'{src.label} could not be reached, try again later'


def find_twin(pdb, paper, search):
    """
    where a paper fetched from another site is already, so it is kept once: (id, whole paper or None,
    whether arXiv was searched). first the arXiv paper of the same title (titles table or ours), then a
    paper here from another site (checked against arXiv when it came), then, if search, one arXiv title
    search, which answers with the whole paper. (None, None, searched) if it is nowhere
    """
    rdb = _refs_db()
    twin = arxiv_twin(pdb, rdb, paper) or twin_here(pdb, rdb, paper)
    if twin or not search:
        return twin, None, False
    on_arxiv = search_arxiv(paper)
    return (on_arxiv['_id'] if on_arxiv else None), on_arxiv, True


def search_arxiv(paper):
    """paper's twin on arXiv (refs.same_paper), from one search of the arXiv API (counted as a fetch), or None"""
    try:
        with sources.ARXIV.slot():
            return sources.ARXIV.by_title(paper['title'], lambda p: same_paper(p, paper['title'], paper['authors']))
    except Exception as e:  # arXiv unreachable: keep the other site's paper, merge_twins can still join them later
        print("arxiv title search for %s failed: %s" % (paper['_id'], e))
        return None
    finally:
        db.log_fetch(g.user, 'title:' + paper['_id'])


@app.route('/ui/import')
def ui_import():
    """the add page: its limits, and the user's tags, suggested by the tag field (a new name creates a tag)"""
    user_tags = sorted(set(db.get_tags(g.user)) | set(db.get_tags(g.user, neg=True))) if g.user else []
    return {
        'limit': FETCH_LIMIT_USER,
        'max_lines': IMPORT_MAX_LINES,
        'user_tags': user_tags,
        'sites': sources.sites_text(venues=True),
    }


@app.route('/import', methods=['POST'])
def import_papers():
    """add papers by link or id (arXiv or another site, aslite/sources.py), one per line, fetching the ones we don't have"""
    if g.user is None:
        return not_logged_in()
    if rate_limited('import'):
        return too_many('import')

    text = request.form.get('text', '')
    tag = request.form.get('tag', '').strip()
    # a tag is required: untagged papers would only sit in the database, found by search alone
    err = _check_tag(tag) if tag else "Pick a tag for these papers, or type a new one."
    if err:
        return {'error': err}, 400
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > IMPORT_MAX_LINES:
        return {'error': f"At most {IMPORT_MAX_LINES} lines at a time."}, 400

    # one result per line: (input, pid or None, status)
    results, wanted = [], []
    for line in lines:
        pid = find_paper_id(line)
        if pid is None:
            old = OLD_ARXIV_ID_RE.search(line)
            results.append(
                [line, None, 'old-style arXiv ids are not supported' if old else 'no paper id or link found']
            )
        else:
            results.append([line, pid, None])
            wanted.append(pid)
    wanted = list(dict.fromkeys(wanted))

    pdb = get_papers()
    have, fetched, over, failed, twins = fetch_missing(wanted)

    with db.action(g.user, 'import', tag):  # one entry in the history, undone at once
        _import_results(results, have, fetched, over, failed, twins, tag)
    prefit_later(g.user, tag, 'all')
    found = pdb.get_many([r[1] for r in results if r[1]])
    indexed = load_features()['ptoi'] if features_exist() else {}
    return {
        'results': [
            {
                'line': line,
                'pid': pid,
                'status': status,
                'title': found[pid]['title'] if pid in found else '',
                'indexed': pid in indexed,  # else it counts for recommendations after the next update
            }
            for line, pid, status in results
        ],
        'n_new': len(fetched),
        'tag': tag,
    }


def _import_results(results, have, fetched, over, failed, twins, tag):
    """what became of each line of an import (in place), saving the papers that are here to the tag"""
    for r in results:
        if r[1] is None:
            continue
        asked = r[1]
        pid = r[1] = twins.get(asked, asked)  # on arXiv too: the arXiv paper is the one we keep
        twin = f'on {source_of(pid).label} too ({pid}), ' if pid != asked else ''
        if pid in have:
            r[2] = twin + 'already here'
        elif pid in fetched:
            r[2] = twin + f'added from {source_of(pid).label}'
        elif pid in over:
            r[2] = twin + 'over the daily fetch limit, try again tomorrow'
        elif pid in failed:
            r[2] = twin + not_reached(pid)
        else:
            r[2] = f'not found on {source_of(pid).label}'
            r[1] = None
        if r[1] in have or r[1] in fetched:  # not the ones over the limit or not reached: they'd have no paper
            db.tag_paper(g.user, pid, tag)


# results of /tag_check per (user, tag, its papers, features version); a tag's check only
# changes when the tag or the features do
_check_cache = {}
CHECK_FOLDS = 5
MISFIT = 0.10  # a held-out like outside the top 10% doesn't fit its tag (see README for the numbers)


@app.route('/tag_check')
def tag_check():
    """how well a tag hangs together: each liked paper's rank when held out (see holdout_ranks)"""
    tag = request.args.get('tag', '')
    tags = get_tags()
    if g.owner is None or tag not in tags:
        return {'error': 'no such tag'}, 404
    pos, neg = tags[tag], get_neg_tags().get(tag, set())
    if not features_exist():
        return {'error': 'no features yet'}, 400
    features = load_features()
    key = (g.owner, tag, hash(frozenset(pos)), hash(frozenset(neg)), db.features_version())
    ranks = _check_cache.get(key)  # one lookup: another thread may clear the cache in between two
    if ranks is None:
        if rate_limited('check'):
            return {'error': 'too many tag checks, try again later'}, 429
        ranks = holdout_ranks(features, pos, neg, folds=CHECK_FOLDS)
        if len(_check_cache) > 1000:
            _check_cache.clear()
        _check_cache[key] = ranks
    if not ranks:
        return {'tag': tag, 'n': len(pos), 'min_papers': CHECK_FOLDS, 'ranks': {}}
    v = sorted(ranks.values())
    misfits = sorted((p for p in ranks if ranks[p] > MISFIT), key=ranks.get, reverse=True)
    found = get_papers().get_many(misfits)
    return {
        'tag': tag,
        'n': len(ranks),
        'median': v[len(v) // 2],
        'p90': v[min(len(v) - 1, int(0.9 * len(v)))],
        'misfit_threshold': MISFIT,
        'misfits': [{'id': p, 'title': found[p]['title'], 'rank': ranks[p]} for p in misfits if p in found],
        'ranks': ranks,
    }


@app.route('/digest', methods=['POST'])
def make_digest():
    """a fresh digest, e.g. before the first email or after a lot of rating"""
    if g.user is None:
        return not_logged_in()
    if rate_limited('digest'):
        return too_many('digest')
    if not features_exist():
        return {'error': "No features yet, run compute.py first."}, 400
    days = db.get_digest_days(g.user)
    sections = digest.compute_for(g.user, load_features(), get_times()[0], days)
    db.save_digest(g.user, sections, days)
    return {'ok': True}


@app.route('/ui/digest')
def ui_digest():
    """
    the user's latest digest, with thumbs up/down per tag; at=<int time>: the one a mail linked to, with
    whether a newer one exists (the page says it is outdated) or it is gone (the latest is shown)
    """
    context = page_info()
    context.update(sections=[], digest_time='', digest_days=db.get_digest_days(g.owner) if g.owner else db.DIGEST_DAYS)
    context['tags'] = [{'name': t} for t in get_tags()]  # suggestions in the tag editor
    if g.owner is None:
        return context

    latest = db.get_digest(g.owner)
    at = request.args.get('at', type=int)
    d = db.get_digest(g.owner, at) if at is not None else latest
    if d is None and at is not None:
        d, context['digest_missing'] = latest, True
    if d:
        context.update(
            digest_at=int(d['time']),
            digest_made=d['time'],
            newer_digest=bool(latest and latest['time'] > d['time']),
        )
        found = get_papers().get_many(p for s in d['sections'] for p, _ in s['papers'])
        prefetch_reviews(found)
        ais = summaries_info(list(found))  # one lookup for the page, not one per card
        sections = []
        for s in d['sections']:
            papers = []
            for pid, score in s['papers']:
                if pid in found:
                    papers.append(dict(render_pid(pid, found[pid], ai=ais.get(pid)), weight=score))
            sections.append({'tag': s['tag'], 'papers': papers})
        add_cites([c for s in sections for c in s['papers']])
        context.update(
            sections=sections,
            digest_time=time.strftime('%b %d', time.localtime(d['time'])),
            digest_days=d['days'],
        )
    return context


DIGEST_MORE = 5  # papers per "load more" on the digest page


@app.route('/digest/more')
def digest_more():
    """
    the next best papers of one tag over the stored digest's window (the same days, ending when
    it was made), for "load more" on the digest page: not those the digest shows, not those in
    skip (loaded before), not rated ones. the tag's model is the Recommended page's, so usually cached
    """
    tag = request.args.get('tag', '')
    at = request.args.get('at', type=int)  # the digest the page shows, if not the latest
    d = (db.get_digest(g.owner, at) if at is not None else db.get_digest(g.owner)) if g.owner else None
    if d is None or tag not in get_tags():
        return {'error': 'no such tag in your digest'}, 404
    if not features_exist():
        return {'error': 'no features yet'}, 400
    if rate_limited('rank'):
        return {'error': 'too many requests, try again in a minute'}, 429
    m, _, _ = svm_rank(tags=tag)
    if m is None:
        return {'papers': [], 'more': False}
    end, start = d['time'], d['time'] - d['days'] * 86400
    shown = {p for s in d['sections'] for p, _ in s['papers']}
    shown |= set(request.args.get('skip', '').split(',')[:1000])
    days = int((time.time() - start) // 86400) + 1
    pids, scores, _ = _model_ranking(m, str(days), True, {tag})
    times = get_times()[0]
    picked = [(p, sc) for p, sc in zip(pids, scores, strict=True) if p not in shown and start < times.get(p, 0) <= end][
        : DIGEST_MORE + 1
    ]
    found = get_papers().get_many(p for p, _ in picked[:DIGEST_MORE])
    prefetch_reviews(found)
    ais = summaries_info(list(found))
    papers = [
        dict(render_pid(p, found[p], ai=ais.get(p)), weight=round(sc, 4))
        for p, sc in picked[:DIGEST_MORE]
        if p in found
    ]
    add_cites(papers)
    return {'papers': papers, 'more': len(picked) > DIGEST_MORE}


def _unsubscribe_user(token):
    """
    the user an unsubscribe link is for, while it is still current: the token names the
    user and when their address was confirmed (see send_emails.unsubscribe_url), so it stops
    working once they unsubscribe, change the address or the account is deleted
    """
    try:
        user, confirmed = URLSafeSerializer(app.secret_key, salt='unsubscribe').loads(token)
    except (BadSignature, ValueError, TypeError):
        return None, False
    u = db.get_user(user)
    return user, bool(u and u['email_confirmed'] is not None and u['email_confirmed'] == confirmed)


# tokens travel in the query string, not the path: the access log records paths only
@app.route('/unsubscribe', methods=['GET', 'POST'])
def unsubscribe():
    """the link in every digest email; POST is also the one-click unsubscribe of RFC 8058"""
    token = request.args.get('token', '')
    user, current = _unsubscribe_user(token)
    if user is None:
        return "This unsubscribe link is invalid.", 400
    if not current:  # already unsubscribed, or the address changed since that mail
        return render_template('unsubscribe.html', state='stale', **default_context())
    if request.method == 'POST':
        db.set_email(user, '')
        return render_template('unsubscribe.html', state='done', name=user, **default_context())
    return render_template('unsubscribe.html', state='ask', name=user, token=token, **default_context())


# -----------------------------------------------------------------------------
# endpoints to log in and out


def login_failed(message, code):
    """the app shows it on its login form; the oauth consent page (a plain form) gets an error page"""
    return error_page("Couldn't log in", message, code)


def logged_in(nxt):
    return {'ok': True, 'next': nxt} if wants_json() else redirect(nxt)


@app.route('/login', methods=['POST'])
def login():
    username = request.form.get('username', '').strip()
    password = request.form.get('password', '')
    # every attempt counts per ip; failures also per account and ip (below), so nobody can
    # lock a user out by failing logins under their name from somewhere else
    if rate_limited('login', 'ip:' + str(request.remote_addr)):
        return login_failed("Too many login attempts, please wait a few minutes.", 429)
    if not USERNAME_RE.match(username):
        return login_failed("Usernames are 1-40 letters, digits, '.', '_' or '-'.", 400)

    user = db.get_user(username)
    nxt = request.form.get('next', '')
    nxt = nxt if _local_url(nxt) else ''  # e.g. back to an app's request for access (/oauth/authorize)
    if password == '':
        # no password: a read-only view, if this user's profile is public
        if user and user['public']:
            _start_session(user, readonly=True)
            return logged_in('/')
        return login_failed("Enter the password. (Without one you can only view accounts that are shared.)", 403)
    legacy = user['pw_hash'] is None if user else bool(db.get_tags(username) or db.get_tags(username, neg=True))
    if legacy:
        # made before passwords existed (tags, but no password): claiming it by just picking a password would let
        # anyone take it over, so only the admin can give it one (`flask set-password`)
        return login_failed("This account has no password yet. Ask the admin of this site to set one.", 403)
    if user is None:
        # a new account. with signups closed, only `flask set-password` can create accounts
        if not ALLOW_SIGNUP:
            return login_failed("Signups are closed on this server.", 403)
        if len(password) < MIN_PASSWORD:
            return login_failed(f"Choose a password of at least {MIN_PASSWORD} characters.", 400)
        db.set_password(username, generate_password_hash(password))
        print("registered user %s" % (username,))
    elif not check_password_hash(user['pw_hash'], password):
        if rate_limited('login', f'fail:{username}:{request.remote_addr}'):
            return login_failed("Too many login attempts, please wait a few minutes.", 429)
        return login_failed("Wrong username or password.", 403)

    _start_session(db.get_user(username))
    if user is None:
        # a new account starts private; the first page asks whether to make it public, with
        # the box ticked (the operator's choice, see CLAUDE.md about Art. 25(2) GDPR)
        session['ask_public'] = True
    return logged_in(nxt or '/')


@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return {'ok': True}


@app.cli.command('set-password')
@click.argument('username')
@click.password_option()
def set_password(username, password):
    """create a user or reset their password, e.g. when signups are closed"""
    if not USERNAME_RE.match(username):
        raise click.BadParameter('invalid username')
    db.set_password(username, generate_password_hash(password))
    print(f"password set for {username}")


# -----------------------------------------------------------------------------
# user settings and configurations


EMAIL_RE = re.compile(r'^[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}$', re.IGNORECASE)
CONFIRM_MAX_AGE = 3 * 86400


def _confirm_serializer():
    return URLSafeTimedSerializer(app.secret_key, salt='confirm-email')


@app.route('/register_email', methods=['POST'])
def register_email():
    """
    double opt-in: a new address only gets a confirmation link, and digests start once its
    owner clicks it. removing the address (empty field) takes effect at once
    """
    email = request.form.get('email', '').strip()
    if g.user is None:
        return not_logged_in()
    if email == '':
        db.set_email(g.user, '')
        return {'ok': True}
    if not EMAIL_RE.match(email) or len(email) > 254:
        return {'error': "That doesn't look like an email address."}, 400
    # per user and per address, so nobody can make the server mail someone over and over
    if rate_limited('confirm') or rate_limited('confirm', 'to:' + email.lower()):
        return {'error': "Too many confirmation mails today, please try again tomorrow."}, 429
    db.request_email(g.user, email)
    token = _confirm_serializer().dumps([g.user, email])
    # PUBLIC_URL, not the request's Host header, which a client could set to their own domain
    link = (PUBLIC_URL or request.host_url.rstrip('/')) + url_for('confirm_email', token=token)
    text = (
        f"Hi {g.user},\n\nplease confirm that you want the weekly Arxiv Resanity digest at this address:\n\n"
        f"{link}\n\nThe link works for 3 days. If you didn't ask for this, ignore this mail: "
        "without a click nothing is ever sent to you, and the address is not used for anything else.\n"
    )
    try:
        mail.send(mail.message(email, 'Confirm your email for Arxiv Resanity', text))
    except Exception as e:  # no mail server configured or reachable
        print("confirmation mail to %s failed: %s" % (email, e))
        return {'error': "The confirmation mail couldn't be sent. Please try again later."}, 503
    return {'ok': True}


@app.route('/confirm_email', methods=['GET', 'POST'])
def confirm_email():
    """the link in the confirmation mail. GET only shows a button, so link scanners that
    open every link in a mail can't confirm on the owner's behalf"""
    token = request.args.get('token', '')
    try:
        user, email = _confirm_serializer().loads(token, max_age=CONFIRM_MAX_AGE)
    except (BadSignature, ValueError, TypeError):  # BadSignature also covers expired links
        return render_template('confirm_email.html', state='invalid', **default_context()), 400
    if request.method == 'POST':
        ok = db.confirm_email(user, email)
        return render_template('confirm_email.html', state='done' if ok else 'stale', email=email, **default_context())
    return render_template('confirm_email.html', state='ask', email=email, token=token, **default_context())


@app.route('/export')
def export_data():
    """everything stored about the logged-in user, as a json download"""
    if g.user is None or g.readonly:
        return redirect('/profile')
    resp = app.response_class(json.dumps(db.export_user(g.user), indent=2), mimetype='application/json')
    resp.headers['Content-Disposition'] = f'attachment; filename="arxiv-resanity-{g.user}.json"'
    return resp


@app.route('/delete_account', methods=['POST'])
def delete_account():
    """erases the account and everything stored about it, after the password is confirmed"""
    if g.user is None:
        return not_logged_in()
    user = db.get_user(g.user)
    if not user or not user['pw_hash'] or not check_password_hash(user['pw_hash'], request.form.get('password', '')):
        return {'error': "Wrong password, the account was not deleted."}, 403
    db.delete_user(g.user)
    print("deleted user %s" % (g.user,))
    session.clear()
    return {'ok': True}


# the tools for AI agents (/mcp, /api, /llms.txt, /agents): registers its routes on app
import agents  # noqa: E402

agents.register(sys.modules[__name__])
