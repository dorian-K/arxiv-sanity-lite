import os
import time

from aslite import db, digest
from conftest import run_script


def vision(corpus):
    return [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']


def test_digest_recommends_new_untagged_papers(features, corpus):
    v = vision(corpus)
    times = {p: corpus[p]['_time'] for p in corpus}
    sections = digest.compute(features, times, {'cv': set(v[:4])}, {'cv': {v[4]}}, days=7, per_tag=5)
    assert [s['tag'] for s in sections] == ['cv']
    got = [p for p, _ in sections[0]['papers']]
    assert len(got) == 5 and not set(got) & set(v[:5])  # nothing already tagged or downvoted
    assert sum(p in v for p in got) >= 4  # and on topic
    # nothing new in the window: no section
    assert digest.compute(features, times, {'cv': set(v[:4])}, {}, days=7, now=max(times.values()) + 30 * 86400) == []


def test_digest_shows_each_paper_once_under_its_best_tag(features, corpus):
    v = vision(corpus)
    times = {p: corpus[p]['_time'] for p in corpus}
    # two tags about the same topic recommend the same papers; the second is smaller
    tags = {'cv': set(v[:5]), 'cv2': set(v[5:7])}
    sections = digest.compute(features, times, tags, {}, days=7, per_tag=4)
    got = [p for s in sections for p, _ in s['papers']]
    assert len(got) == len(set(got)) == 8  # no duplicates, and each tag still gets its 4
    # a paper that would rank higher in the other tag only lands here if the other tag filled
    # up with papers that rank even higher there (the best fits are placed first)
    from aslite.rank import score

    scores = {t: score(features, tags[t])[0] for t in tags}

    def higher(t, p):
        sc = scores[t]
        return int((sc > sc[features['ptoi'][p]]).sum())

    picked = {s['tag']: [p for p, _ in s['papers']] for s in sections}
    for t, other in (('cv', 'cv2'), ('cv2', 'cv')):
        for p in picked[t]:
            if higher(other, p) < higher(t, p):
                assert all(higher(other, q) <= higher(other, p) for q in picked[other])


def test_digest_page_and_votes(client, corpus):
    from conftest import login

    v = vision(corpus)
    login(client)
    page = client.get('/ui/digest').get_json()
    assert page['sections'] == [] and page['digest_time'] == ''  # no digest yet
    for p in v[:4]:
        client.post(f'/add/{p}/cv')
    assert client.post('/digest').get_json() == {'ok': True}  # make one now
    d = db.get_digest('alice')
    assert d['days'] == 7 and d['sections'][0]['tag'] == 'cv'
    page = client.get('/ui/digest').get_json()
    first = d['sections'][0]['papers'][0][0]
    assert page['sections'][0]['papers'][0]['id'] == first


def test_emails_and_unsubscribe(features, corpus, monkeypatch, tmp_path):
    v = vision(corpus)
    for p in v[:4]:
        db.tag_paper('alice', p, 'cv')
    db.request_email('alice', 'alice@example.org')
    db.confirm_email('alice', 'alice@example.org')  # double opt-in done
    out = tmp_path / 'digest.html'
    monkeypatch.setattr(time, 'sleep', lambda s: None)  # its pause between mails
    code, stdout = run_script(
        'send_emails.py', '--dry-run', '1', '--save', str(out), env={'PUBLIC_URL': 'https://sanity.example.org'}
    )
    assert code == 0, stdout
    assert 'composed digest for alice' in stdout
    body = out.read_text()
    assert '/unsubscribe?token=' in body
    # the button opens this mail's digest, even once newer ones exist
    assert f"https://sanity.example.org/digest?at={int(db.get_digest('alice')['time'])}" in body
    assert 'https://sanity.example.org/profile#digest-sizes' in body  # where to change the papers per tag
    assert db.get_digest('alice')['sections'][0]['tag'] == 'cv'  # stored for the page

    # the unsubscribe link works without logging in, one-click POST included
    import importlib

    import serve

    importlib.reload(serve)
    c = serve.app.test_client()
    path = '/unsubscribe?token=' + body.split('/unsubscribe?token=')[1].split('"')[0]
    assert b'Stop the digest emails' in c.get(path).data
    assert b'Unsubscribed' in c.post(path).data
    assert db.get_user('alice')['email'] == ''
    assert c.post('/unsubscribe?token=forged').status_code == 400
    # an old link can't touch an address confirmed later
    db.request_email('alice', 'new@example.org')
    db.confirm_email('alice', 'new@example.org')
    assert b'Already unsubscribed' in c.post(path).data
    assert db.get_user('alice')['email'] == 'new@example.org'


def test_smtp_message(monkeypatch):
    import smtplib

    import send_emails

    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            sent.append((host, port))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def send_message(self, msg):
            sent.append(msg)

    monkeypatch.setattr(smtplib, 'SMTP', FakeSMTP)
    monkeypatch.setattr(send_emails, 'get_secret_key', lambda: 'k')
    send_emails.send('Alice <a@example.org>', 'subj', 'text', '<p>html</p>', 'alice', dry_run=False)
    (host, port), msg = sent
    assert (host, port) == ('localhost', 25)
    assert msg['To'] == 'Alice <a@example.org>' and msg['List-Unsubscribe-Post'] == 'List-Unsubscribe=One-Click'
    assert {p.get_content_type() for p in msg.iter_parts()} == {'text/plain', 'text/html'}


def test_schedule_is_sunday_8_berlin_time():
    import datetime
    import zoneinfo

    from send_emails import last_slot

    tz = zoneinfo.ZoneInfo('Europe/Berlin')
    at = lambda *a: datetime.datetime(*a, tzinfo=tz).timestamp()  # noqa: E731
    sched = 'sun 08:00 Europe/Berlin'
    # sunday 2026-11-01 (winter time, CET) and sunday 2026-03-29, the day summer time starts
    assert last_slot(at(2026, 11, 1, 8, 0), sched) == at(2026, 11, 1, 8, 0)
    assert last_slot(at(2026, 11, 1, 7, 59), sched) == at(2026, 10, 25, 8, 0)
    assert last_slot(at(2026, 11, 4, 12, 0), sched) == at(2026, 11, 1, 8, 0)  # a wednesday
    assert last_slot(at(2026, 3, 29, 9, 0), sched) == at(2026, 3, 29, 8, 0)  # 08:00 CEST, not 09:00
    assert datetime.datetime.fromtimestamp(last_slot(at(2026, 3, 30, 0, 0), sched), tz).hour == 8


def test_if_due_waits_for_the_next_slot(features, monkeypatch):
    import send_emails

    t0 = 1793000000.0  # a monday morning
    assert not send_emails.due(t0)  # first run: only starts the clock
    assert not send_emails.due(t0 + 3600)  # same week
    assert send_emails.due(t0 + 7 * 86400)  # a sunday slot has passed
    assert send_emails.due(t0 + 7 * 86400 + 600)  # still due until a run records that it went out
    db.set_last_digest(t0 + 7 * 86400 + 600)
    assert not send_emails.due(t0 + 7 * 86400 + 1200)  # then only once


def test_a_crashed_send_mails_nobody_twice(features, corpus, monkeypatch):
    import send_emails

    v = vision(corpus)
    for u in ('alice', 'bob', 'carol'):
        db.tag_paper(u, v[0], 'cv')
        db.request_email(u, f'{u}@example.org')
        db.confirm_email(u, f'{u}@example.org')
    monkeypatch.setenv('PUBLIC_URL', 'https://sanity.example.org')
    # carol's digest names a paper that is gone by now (merged into its arXiv twin)
    monkeypatch.setattr(
        send_emails.digest, 'compute_for', lambda user, *a, **k: [{'tag': 'cv', 'papers': [('gone', 1.0), (v[1], 0.5)]}]
    )
    t0 = 1793000000.0
    db.set_last_digest(t0)
    now = t0 + 7 * 86400
    mailed = []

    def crash_at_bob(to, subject, text, body, user, dry_run):
        if user == 'bob':
            raise KeyboardInterrupt  # the container restarted, the script was killed, ...
        mailed.append(user)
        assert 'gone' not in body

    monkeypatch.setattr(send_emails, 'send', crash_at_bob)
    monkeypatch.setattr(send_emails.time, 'sleep', lambda s: None)
    args = send_emails.parse_args(['--if-due'])
    try:
        send_emails.main(args, now)
    except KeyboardInterrupt:
        pass
    assert mailed == ['alice'] and db.get_last_digest() == t0  # still due

    monkeypatch.setattr(send_emails, 'send', lambda to, subject, text, body, user, dry_run: mailed.append(user))
    send_emails.main(args, now + 300)  # the updater's next try
    assert mailed == ['alice', 'bob', 'carol']  # alice only once
    assert db.get_last_digest() == now + 300
    assert db.export_user('alice')['latest_digest_mailed_at'] is not None


def test_a_mails_link_shows_that_digest(client, corpus, monkeypatch):
    import types

    from conftest import login

    v = vision(corpus)
    login(client)
    for p in v[:4]:
        client.post(f'/add/{p}/cv')
    # a digest made nine days ago (only its stored time is moved back), then today's
    monkeypatch.setattr(db, 'time', types.SimpleNamespace(time=lambda: time.time() - 9 * 86400))
    client.post('/digest')
    monkeypatch.setattr(db, 'time', time)
    old = db.get_digest('alice')
    at = int(old['time'])
    client.post(f"/seen/{old['sections'][0]['papers'][0][0]}/cv")
    client.post('/digest')
    assert db.get_digest('alice')['sections'] != old['sections']
    page = client.get(f'/ui/digest?at={at}').get_json()
    assert [p['id'] for p in page['sections'][0]['papers']] == [p for p, _ in old['sections'][0]['papers']]
    assert page['newer_digest'] and page['digest_at'] == at  # the page says it is outdated
    latest = client.get('/ui/digest').get_json()
    assert not latest['newer_digest'] and latest['digest_at'] > at
    gone = client.get('/ui/digest?at=12345').get_json()
    assert gone['digest_missing'] and gone['digest_at'] == latest['digest_at']  # the latest instead
    assert client.get(f'/digest/more?tag=cv&at={at}').status_code == 200


def test_old_digests_table_keeps_the_latest(tmp_path, monkeypatch):
    import json
    import sqlite3

    path = str(tmp_path / 'old_users.sqlite')
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (name TEXT PRIMARY KEY, pw_hash TEXT, email TEXT NOT NULL DEFAULT '')")
    con.execute(
        'CREATE TABLE digests (user TEXT PRIMARY KEY, time REAL NOT NULL, days INTEGER NOT NULL, '
        'sections TEXT NOT NULL) WITHOUT ROWID'
    )
    con.execute('INSERT INTO digests VALUES (?, ?, ?, ?)', ('old', 1000.5, 7, json.dumps([{'tag': 't', 'papers': []}])))
    con.commit()
    con.close()
    monkeypatch.setattr(db, 'USERS_DB_FILE', path)
    assert db.get_digest('old', 1000)['days'] == 7  # an old mail's digest is found by its time too
    db.delete_user('old')
    assert db.get_digest('old', 1000) is None


def test_old_users_table_gets_digest_sent(tmp_path, monkeypatch):
    import sqlite3

    path = str(tmp_path / 'old_users.sqlite')
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (name TEXT PRIMARY KEY, pw_hash TEXT, email TEXT NOT NULL DEFAULT '')")
    con.execute("INSERT INTO users (name) VALUES ('old')")
    con.commit()
    con.close()
    monkeypatch.setattr(db, 'USERS_DB_FILE', path)
    assert db.get_digest_sent('old') == 0
    db.set_digest_sent('old', 5.0)
    assert db.get_digest_sent('old') == 5.0


def test_neutral_hides_without_training(client, corpus):
    from conftest import login

    v = vision(corpus)
    login(client)
    for p in v[:4]:
        client.post(f'/add/{p}/cv')
    client.post('/digest')
    first = db.get_digest('alice')['sections'][0]['papers'][0][0]
    assert client.post(f'/seen/{first}/cv').data == b'ok'
    assert db.get_tags('alice', neg=db.SEEN) == {'cv': {first}}
    assert first not in db.get_tags('alice')['cv'] and db.get_tags('alice', neg=True) == {}  # not a like or downvote
    client.post('/digest')  # the next digest leaves it out
    assert first not in [p for s in db.get_digest('alice')['sections'] for p, _ in s['papers']]
    client.post(f'/add/{first}/cv')  # liking replaces neutral
    assert db.get_tags('alice', neg=db.SEEN) == {}
    assert client.post(f'/unseen/{first}/cv').data.startswith(b"paper")
    client.post(f'/addneg/{first}/cv')
    client.post(f'/seen/{first}/cv')  # neutral replaces "not for" too (the card's "Neutral…" on any paper)
    assert db.get_tags('alice', neg=True) == {} and db.get_tags('alice', neg=db.SEEN) == {'cv': {first}}
    card = client.get(f'/ui/list?q={first}').get_json()['papers']
    assert any(p['id'] == first and p['stags'] == ['cv'] for p in card)


def test_double_opt_in(client, corpus, monkeypatch):
    from conftest import login

    from aslite import mail

    sent = []
    monkeypatch.setattr(mail, 'send', sent.append)
    login(client)
    assert client.post('/register_email', data={'email': 'alice@example.org'}).status_code == 200
    assert db.get_emails() == {}  # nothing goes out before the owner confirms
    assert db.get_user('alice')['pending_email'] == 'alice@example.org'
    (msg,) = sent
    assert msg['To'] == 'alice@example.org'
    link = next(w for w in msg.get_content().split() if '/confirm_email?token=' in w)
    path = link[link.index('/confirm_email') :]
    # opening the link (or a mail scanner prefetching it) only shows a button
    assert b'Yes, send me the digest' in client.get(path).data and db.get_emails() == {}
    assert b'Confirmed' in client.post(path).data
    assert db.get_emails() == {'alice': 'alice@example.org'} and db.get_user('alice')['email_confirmed']
    assert b'Nothing to confirm' in client.post(path).data  # a link works once
    assert client.post('/confirm_email?token=forged').status_code == 400
    # removing the address works at once and needs no confirmation
    client.post('/register_email', data={'email': ''})
    assert db.get_emails() == {} and db.get_user('alice')['email'] == ''
    # the form can't be used to flood someone with confirmation mails
    codes = [client.post('/register_email', data={'email': 'victim@example.org'}).status_code for _ in range(7)]
    assert codes.count(429) >= 1 and len(sent) <= 6


def test_export_and_delete_account(client, corpus):
    import json

    from conftest import login

    pid = next(iter(corpus))
    login(client)
    client.post(f'/add/{pid}/cv')
    r = client.get('/export')
    data = json.loads(r.data)
    assert 'attachment' in r.headers['Content-Disposition']
    assert data['username'] == 'alice' and data['tags'] == {'cv': {'liked': [pid]}}
    pw_hash = db.get_user('alice')['pw_hash']  # pbkdf2 here (conftest), scrypt on the site
    assert 'pw_hash' not in r.data.decode() and pw_hash.split('$')[-1] not in r.data.decode()
    assert client.post('/delete_account', data={'password': 'wrong one'}).status_code == 403
    assert db.get_user('alice') is not None
    assert client.post('/delete_account', data={'password': 'correct horse'}).get_json() == {'ok': True}
    assert db.get_user('alice') is None and db.get_tags('alice') == {} and db.get_digest('alice') is None
    assert client.post(f'/add/{pid}/cv').data.startswith(b'error, not logged in')  # logged out too


def test_legal_pages_and_no_third_parties(client):
    import glob

    for name in ['privacy', 'imprint']:
        assert client.get('/' + name).status_code == 200 and client.get('/ui/page/' + name).status_code == 200
    page = client.get('/').data.decode()
    assert 'cdn' not in page and 'jsdelivr' not in page and '/static/vendor/' in page
    csp = client.get('/').headers['Content-Security-Policy']
    assert "default-src 'self'" in csp and 'http' not in csp
    # the app loads nothing from elsewhere either, and links the legal pages from every page
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'static', 'app')
    app = ''.join(open(f).read() for f in glob.glob(os.path.join(here, '*.js')))
    assert 'https://cdn' not in app and 'jsdelivr' not in app and 'unpkg' not in app
    assert 'href="/privacy"' in app and 'href="/imprint"' in app


def test_papers_per_tag_in_the_digest(client, corpus):
    from conftest import login

    v = vision(corpus)
    lang = [p for p in corpus if p not in v]
    login(client)
    for p in v[:4]:
        client.post(f'/add/{p}/cv')
    for p in lang[:4]:
        client.post(f'/add/{p}/nlp')
    assert [t['name'] for t in client.get('/ui/profile').get_json()['digest_tags']] == ['cv', 'nlp']
    r = client.post('/digest_sizes', data={'tag': ['cv', 'nlp', 'nope'], 'n': ['5', '0', '5']})
    assert r.status_code == 200 and db.get_digest_sizes('alice') == {'cv': 5, 'nlp': 0}  # unknown tags ignored
    client.post('/digest')
    d = db.get_digest('alice')
    assert [(s['tag'], len(s['papers'])) for s in d['sections']] == [('cv', 5)]  # 0 leaves nlp out
    # back to the default number stores nothing; bounds are enforced
    client.post('/digest_sizes', data={'tag': ['cv', 'nlp'], 'n': [str(digest.PER_TAG), '999']})
    assert db.get_digest_sizes('alice') == {'nlp': digest.MAX_PER_TAG}
    assert db.export_user('alice')['digest_papers_per_tag'] == {'nlp': digest.MAX_PER_TAG}
    client.post('/del/nlp')
    assert db.get_digest_sizes('alice') == {}


def test_digest_window_is_the_users_pick(client, corpus, tmp_path, monkeypatch):
    import sqlite3

    from conftest import login

    v = vision(corpus)
    login(client)
    for p in v[:4]:
        client.post(f'/add/{p}/cv')
    assert db.get_digest_days('alice') == db.DIGEST_DAYS
    client.post('/digest_sizes', data={'days': '14', 'tag': ['cv'], 'n': ['3']})
    assert db.get_digest_days('alice') == 14 and client.get('/ui/profile').get_json()['digest_days'] == 14
    client.post('/digest')
    assert db.get_digest('alice')['days'] == 14
    assert client.get('/ui/digest').get_json()['digest_days'] == 14
    assert db.export_user('alice')['digest_days'] == 14
    client.post('/digest_sizes', data={'days': '9999'})
    assert db.get_digest_days('alice') == db.DIGEST_DAYS_MAX
    # an old users db without the column
    path = tmp_path / 'old.sqlite'
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE users (name TEXT PRIMARY KEY, pw_hash TEXT, email TEXT NOT NULL DEFAULT '',"
        " last_active INTEGER NOT NULL DEFAULT 0)"
    )
    con.execute("INSERT INTO users (name) VALUES ('bob')")
    con.commit()
    con.close()
    monkeypatch.setattr(db, 'USERS_DB_FILE', str(path))
    assert db.get_digest_days('bob') == db.DIGEST_DAYS
    assert db.get_user('bob')['digest_days'] == 0
    assert db.get_user('bob')['card_tab'] == ''


def test_load_more_digest_papers(client, corpus, monkeypatch):
    import serve
    from conftest import login

    monkeypatch.setattr(serve, 'DIGEST_MORE', 2)
    v = vision(corpus)
    login(client)
    for p in v[:4]:
        client.post(f'/add/{p}/cv')
    client.post('/digest')
    d = db.get_digest('alice')
    shown = {p for p, _ in d['sections'][0]['papers']}
    r = client.get('/digest/more?tag=cv').get_json()
    first = [p['id'] for p in r['papers']]
    assert len(first) == 2 and r['more'] and not shown & set(first) and not set(v[:4]) & set(first)
    times = {p: corpus[p]['_time'] for p in corpus}
    assert all(d['time'] - d['days'] * 86400 < times[p] <= d['time'] for p in first)
    r = client.get('/digest/more?tag=cv&skip=' + ','.join(first)).get_json()
    assert not set(first) & {p['id'] for p in r['papers']}
    assert client.get('/digest/more?tag=nope').status_code == 404


def test_agent_tags_stay_out_of_the_digest_unless_given_a_number(client, corpus):
    from conftest import login

    v = vision(corpus)
    login(client)
    for p in v[:4]:
        client.post(f'/add/{p}/agent:cv')
    assert client.get('/ui/profile').get_json()['digest_tags'] == [{'name': 'agent:cv', 'n': 0}]
    client.post('/digest')
    assert db.get_digest('alice')['sections'] == []
    client.post('/digest_sizes', data={'tag': ['agent:cv'], 'n': ['2']})
    assert db.get_digest_sizes('alice') == {'agent:cv': 2}
    client.post('/digest')
    assert [(s['tag'], len(s['papers'])) for s in db.get_digest('alice')['sections']] == [('agent:cv', 2)]
    client.post('/digest_sizes', data={'tag': ['agent:cv'], 'n': ['0']})
    assert db.get_digest_sizes('alice') == {}  # 0 is the default for an agent's tag


def test_digest_hides_a_downvote_only_for_its_tag(features, corpus):
    v = vision(corpus)
    times = {p: corpus[p]['_time'] for p in corpus}
    tags = {'cv': set(v[:4]), 'images': set(v[:4])}
    first = digest.compute(features, times, tags, {}, per_tag=3)[0]['papers'][0][0]
    sections = {s['tag']: [p for p, _ in s['papers']] for s in digest.compute(features, times, tags, {'cv': {first}})}
    assert first not in sections['cv'] and first in sections['images']
