import os
import time

from conftest import login


def test_pages_render(client, corpus):
    # every page is the app's html; its data comes from /ui/
    for url in ['/', '/?rank=random', '/about', '/stats', '/profile', '/digest', '/import', '/agents', '/inspect']:
        r = client.get(url)
        assert r.status_code == 200 and b'type="importmap"' in r.data, url
    for url in ['/ui/me', '/ui/list', '/ui/list?rank=random', '/ui/list?q=convolution', '/ui/stats', '/ui/profile']:
        assert client.get(url).status_code == 200, url
    for name in ('about', 'privacy', 'imprint'):
        assert '<h1>' in client.get(f'/ui/page/{name}').get_json()['html']
    pid = next(iter(corpus))
    assert client.get(f'/ui/inspect?pid={pid}').get_json()['paper']['id'] == pid


def test_the_app_shell(client):
    import re

    r = client.get('/?rank=time')
    page = r.data.decode()
    # every module in the import map carries its mtime, so browsers can keep them for good
    for url in re.findall(r'"(/static/app/[^"]+)"', page):
        assert '?v=' in url, url
    assert r.headers['Cache-Control'] == 'no-cache'
    # the one inline script, the import map, is allowed by its hash and nothing else inline is
    csp = r.headers['Content-Security-Policy']
    assert "script-src 'self' 'sha256-" in csp and 'unsafe-inline' not in csp.split('style-src')[0]
    assert client.get('/ui/nothing').status_code == 404


def test_tag_rank_and_downvote(client, corpus):
    login(client)
    vision = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']
    for p in vision[:4]:
        assert client.post(f'/add/{p}/cv').data.startswith(b'ok')
    assert client.post(f'/addneg/{vision[4]}/cv').data.startswith(b'ok')

    for model in ['svm', 'logreg', 'lda']:
        res = client.get(f'/ui/list?rank=tags&tags=cv&model={model}').get_json()
        assert res['papers'] and res['papers'][0]['id'].startswith('2601.')

    # liking a downvoted paper moves it from neg_tags to tags
    client.post(f'/add/{vision[4]}/cv')
    from aslite.db import get_tags

    assert vision[4] in get_tags('alice')['cv']
    assert vision[4] not in get_tags('alice', neg=True).get('cv', set())


def test_passwords(client):
    assert login(client, password='short').status_code == 400  # too short to sign up
    assert login(client).status_code == 302  # signs up
    client.post('/logout')
    assert login(client, password='wrong password').status_code == 403
    assert client.post('/add/2601.00001/x').data.startswith(b'error, not logged in')
    assert login(client).status_code == 302
    assert client.post('/add/2601.00001/x').data.startswith(b'ok')
    assert login(client, user='bad name!').status_code == 400


def test_sessions_end_when_the_password_changes(client):
    from werkzeug.security import generate_password_hash

    from aslite import db

    login(client)
    assert client.post('/add/2601.00001/x').data.startswith(b'ok')
    db.set_password('alice', generate_password_hash('another password'))  # e.g. flask set-password
    assert client.post('/add/2601.00001/x').data.startswith(b'error, not logged in')


def test_accounts_without_password_cant_be_claimed(client):
    from aslite import db

    db.tag_paper('legacy', '2601.00001', 'x')  # from before passwords existed
    assert login(client, user='legacy').status_code == 403
    assert client.post('/add/2601.00001/x').data.startswith(b'error, not logged in')


def test_tag_names_and_query_params_are_checked(client, corpus):
    login(client)
    for bad in ('a,b', 'tab%09here'):
        assert client.post(f'/add/2601.00001/{bad}').data.startswith(b'error')
    for q in ('svm_c=1e300', 'svm_c=nan', 'rank=evil', 'time_filter=-5', 'time_filter=1e9'):
        assert client.get('/ui/list?' + q).status_code == 200


def test_import_suggests_existing_tags(client, corpus):
    login(client)
    a, b = list(corpus)[:2]
    client.post(f'/add/{a}/cv')
    client.post(f'/addneg/{b}/nlp')
    assert client.get('/ui/import').get_json()['user_tags'] == ['cv', 'nlp']


def test_state_changes_need_same_site_posts(client):
    login(client)
    assert client.get('/add/2601.00001/x').status_code == 405  # no more GET <img src=...> tricks
    r = client.post('/add/2601.00001/x', headers={'Sec-Fetch-Site': 'cross-site'})
    assert r.status_code == 403
    assert client.post('/add/2601.00001/x', headers={'Sec-Fetch-Site': 'same-origin'}).data.startswith(b'ok')


def test_closed_signups(client, monkeypatch):
    import serve

    login(client)  # alice signs up while signups are open
    client.post('/logout')
    monkeypatch.setattr(serve, 'ALLOW_SIGNUP', False)
    assert login(client, user='bob').status_code == 403
    assert login(client).status_code == 302  # existing accounts still work


def test_search_uses_the_index(client, corpus):
    import serve
    from aslite.db import get_papers_db

    search_papers = get_papers_db().search
    pids, scores = search_papers('vision convol')  # prefix match
    assert pids and scores == sorted(scores, reverse=True)
    assert all(corpus[p]['tags'][0]['term'] == 'cs.CV' for p in pids)
    assert search_papers('"; DROP TABLE papers; --') == ([], [])  # user input never reaches FTS syntax
    assert b'2601.' in client.get('/ui/list?q=vision').data

    # the graph's open box: words that aren't a link or id are searched, the best few offered to pick from
    got = client.get('/ui/paper_id?q=vision+paper').get_json()['matches']
    assert 0 < len(got) <= serve.GRAPH_PICK and all(corpus[m['pid']]['tags'][0]['term'] == 'cs.CV' for m in got)
    assert {'pid', 'title', 'authors', 'year'} <= set(got[0])
    assert client.get('/ui/paper_id?q=ab').status_code == 400  # too short to search


def test_import_papers(client, corpus, monkeypatch):
    import random

    import serve
    from aslite import db
    from conftest import make_paper

    old = make_paper(1, 'vision', random.Random(1))
    old.update(_id='1706.03762', _idv='1706.03762v7', title='an old paper about attention')
    calls = []

    def fake_fetch(ids):
        calls.append(list(ids))
        return {i: old for i in ids if i == '1706.03762'}

    from aslite import sources

    monkeypatch.setattr(sources.ARXIV, 'fetch', fake_fetch)
    monkeypatch.setattr(db, 'arxiv_slot', lambda: __import__('contextlib').nullcontext())
    have = next(iter(corpus))
    text = '\n'.join(
        [
            f'https://arxiv.org/abs/{have}v1',  # already here
            'https://arxiv.org/pdf/1706.03762v7.pdf',  # fetched, outside any date window
            '2501.99999',  # arXiv doesn't know it
            'hep-th/0408218',
            'just some words',
            '',
        ]
    )
    assert client.post('/import', data={'text': text}).status_code == 403  # logged out: nothing happens
    assert calls == []

    login(client)
    r = client.post('/import', data={'text': text, 'tag': 'reading'})
    assert r.status_code == 200
    page = r.data.decode()
    for s in ['already here', 'added from arXiv', 'not found on arXiv', 'old-style', 'no paper id or link found']:
        assert s in page, s
    assert calls == [['1706.03762', '2501.99999']]  # one api call for everything missing
    assert db.get_tags('alice')['reading'] == {have, '1706.03762'}
    assert os.path.exists(db.COMPUTE_FLAG_FILE)
    assert db.get_papers_db()['1706.03762']['title'] == 'an old paper about attention'
    assert b'1706.03762' in client.get('/ui/list?q=arxiv.org/abs/1706.03762').data

    # fetches count against the daily limit; papers we already have don't
    monkeypatch.setattr(serve, 'FETCH_LIMIT_USER', 3)
    r = client.post('/import', data={'text': '2502.00001\n2502.00002\n1706.03762', 'tag': 'reading'})
    assert 'over the daily fetch limit' in r.data.decode()
    assert calls[-1] == ['2502.00001']
    assert '2502.00002' not in db.get_tags('alice')['reading']  # not fetched: not tagged either


ACL_PAGE = """<html><head>
<meta content="A Benchmark of Spoken &amp; Written Errors" name=citation_title>
<meta content="Ada Lovelace" name=citation_author><meta content="Alan Turing" name=citation_author>
<meta content="Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing" name=citation_conference_title>
<meta content="2026/10" name=citation_publication_date></head><body>
<div class="card-body acl-abstract"><h5 class=card-title>Abstract</h5><span>We study <i>errors</i> in speech.</span></div>
<dl><dt>Cite (Informal):</dt><dd><span id=citeRichText><a href=x>A Benchmark</a> (Lovelace &amp; Turing, EMNLP 2026)</span></dd></dl>
</body></html>"""


def test_papers_from_the_acl_anthology(client, corpus, monkeypatch):
    """a paper that isn't on arXiv: added by its Anthology link, then shown with its own links everywhere"""
    import contextlib

    from aslite import db, sources

    pid = '2026.emnlp-main.2349'
    assert sources.find_paper_id(f'https://aclanthology.org/{pid}/') == pid
    assert sources.find_paper_id(f'https://aclanthology.org/{pid}.pdf') == pid
    assert sources.find_paper_id('https://doi.org/10.18653/v1/2020.acl-main.1') == '2020.acl-main.1'
    assert sources.find_paper_id('https://www.aclweb.org/anthology/p19-1001.pdf') == 'P19-1001'
    assert sources.find_paper_id('https://arxiv.org/abs/1706.03762v7') == '1706.03762'
    assert sources.find_paper_id('see 2401.12345') == '2401.12345'
    assert sources.source_of(pid) is sources.ACL and sources.source_of('2401.12345') is sources.ARXIV
    assert (sources.year(pid), sources.year('P15-1001'), sources.year('2401.12345')) == (2026, 2015, 2024)
    assert sources.ACL.license('P15-1001') == 'by-nc-sa/3.0' and sources.ACL.license(pid) == 'by/4.0'

    paper = sources.ACL.parse(pid, ACL_PAGE)
    assert paper['title'] == 'A Benchmark of Spoken & Written Errors'
    assert [a['name'] for a in paper['authors']] == ['Ada Lovelace', 'Alan Turing']
    assert paper['summary'] == 'We study errors in speech.'
    assert paper['arxiv_journal_ref'] == 'EMNLP 2026' and paper['_time_str'] == 'Oct 01 2026'
    assert sources.ACL.parse(pid, '<html>404</html>') is None

    calls = []
    monkeypatch.setattr(sources.ACL, 'fetch', lambda ids: calls.append(ids) or {i: paper for i in ids if i == pid})
    monkeypatch.setattr(sources.ACL, 'slot', lambda: contextlib.nullcontext())
    login(client)
    r = client.post('/import', data={'text': f'https://aclanthology.org/{pid}/\n2026.acl-long.9999', 'tag': 'speech'})
    got = {x['line']: x['status'] for x in r.get_json()['results']}
    assert got == {
        f'https://aclanthology.org/{pid}/': 'added from the ACL Anthology',
        '2026.acl-long.9999': 'not found on the ACL Anthology',
    }
    assert calls == [[pid], ['2026.acl-long.9999']]  # one request per paper, each in the Anthology's slot
    assert db.get_tags('alice')['speech'] == {pid}
    card = next(p for p in client.get('/ui/list?rank=saved&tags=speech').get_json()['papers'] if p['id'] == pid)
    assert card['url'] == f'https://aclanthology.org/{pid}/' and card['pdf'] == f'https://aclanthology.org/{pid}.pdf'
    assert card['venue'] == 'EMNLP 2026' and card['venue_note'] == 'from the ACL Anthology'
    node = client.get(f'/ui/graph?pid={pid}').get_json()['nodes'][0]
    assert (node['year'], node['url'], node['here']) == ('2026', card['url'], True)
    assert client.get(f'/ui/list?q=aclanthology.org/{pid}').get_json()['papers'][0]['id'] == pid


CVF_PAGE = """<html><head>
<meta name="citation_title" content="Segment Everything Twice">
<meta name="citation_author" content="Kirillov, Alexander"><meta name="citation_author" content="Mintun, Eric">
<meta name="citation_publication_date" content="2023">
<meta name="citation_conference_title" content="Proceedings of the IEEE/CVF International Conference on Computer Vision">
</head><body><font size="5"><br><b>Abstract</b></font><br><br>
<div id="abstract">We segment <b>everything</b>, twice.</div><div>Related Material</div></body></html>"""

ISCA_PAGE = """<html><head>
<meta name="citation_title" content="Speech-IFEval">
<meta name="citation_conference_title" content="Proc. Interspeech 2025">
<meta name="citation_publication_date" content="2025">
<meta name="citation_author" content="Lu, Ke-Han"><meta name="citation_author" content="Lee, Hung-yi">
</head><body><div id="abstract">
    <p>We introduce Speech-IFEval.</p>
</div></body></html>"""


def test_papers_from_proceedings_sites(client, corpus, monkeypatch):
    """PMLR, JMLR, CVF, NeurIPS and ISCA papers by their links; one that is on arXiv too is kept as the arXiv paper"""
    import contextlib

    from aslite import db, sources

    links = {
        'https://proceedings.mlr.press/v202/aamand23a.html': 'pmlr:v202.aamand23a',
        'http://proceedings.mlr.press/v37/ioffe15.pdf': 'pmlr:v37.ioffe15',
        'https://jmlr.org/papers/v24/18-080.html': 'jmlr:v24.18-080',
        'https://jmlr.org/papers/volume24/18-080/18-080.pdf': 'jmlr:v24.18-080',
        'https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html': (
            'cvf:ICCV2023.Kirillov_Segment_Anything_ICCV_2023_paper'
        ),
        'https://openaccess.thecvf.com/content_cvpr_2018/papers/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.pdf': (
            'cvf:content_cvpr_2018.Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper'
        ),
        'https://openaccess.thecvf.com/content/CVPR2023W/ABAW/html/Foo_Bar_CVPRW_2023_paper.html': (
            'cvf:CVPR2023W~ABAW.Foo_Bar_CVPRW_2023_paper'
        ),
        'https://papers.nips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf': (
            'neurips:2017.3f5ee243547dee91fbd053c1c4a845aa'
        ),
        'https://proceedings.neurips.cc/paper_files/paper/2023/hash/0123456789abcdef0123456789abcdef-Abstract-Conference.html': (
            'neurips:2023.0123456789abcdef0123456789abcdef-Conference'
        ),
        'https://www.isca-archive.org/interspeech_2025/lu25c_interspeech.pdf': 'isca:interspeech_2025.lu25c_interspeech',
        'https://www.isca-speech.org/archive/interspeech_2023/foo23_interspeech.html': 'isca:interspeech_2023.foo23_interspeech',
    }
    for link, pid in links.items():
        assert sources.find_paper_id(link) == pid, link
        src = sources.source_of(pid)
        assert src is not sources.ARXIV and '/' not in pid and sources.find_paper_id(pid) == pid
        # the links built from the id lead back to the same id: nothing about the paper is lost in it
        assert sources.find_paper_id(src.abs_url(pid)) == pid and sources.find_paper_id(src.pdf_url(pid)) == pid
        assert src.license(pid) == ''  # none of these publish under an open license: no thumbnails
    assert [sources.year(p) for p in list(links.values())[::2]] == [2023] * 6
    assert (
        sources.year('pmlr:v37.ioffe15') == 2015
        and sources.year('neurips:2017.3f5ee243547dee91fbd053c1c4a845aa') == 2017
    )

    paper = sources.CVF.parse('cvf:ICCV2023.Kirillov_Segment_Anything_ICCV_2023_paper', CVF_PAGE)
    assert [a['name'] for a in paper['authors']] == ['Alexander Kirillov', 'Eric Mintun']
    assert paper['summary'] == 'We segment everything, twice.'
    assert (paper['arxiv_journal_ref'], paper['tags'], paper['_time_str']) == (
        'ICCV 2023',
        [{'term': 'cs.CV'}],
        'Jan 01 2023',
    )
    assert (
        sources.short_venue('Proceedings of the 40th International Conference on Machine Learning', 2023) == 'ICML 2023'
    )
    assert sources.short_venue('ICML 2023 Workshop on Things', 2023) == 'ICML 2023 Workshop on Things'

    paper = sources.ISCA.parse('isca:interspeech_2025.lu25c_interspeech', ISCA_PAGE)
    assert [a['name'] for a in paper['authors']] == ['Ke-Han Lu', 'Hung-yi Lee']
    assert paper['summary'] == 'We introduce Speech-IFEval.'
    assert (paper['arxiv_journal_ref'], paper['tags']) == ('Interspeech 2025', [{'term': 'eess.AS'}])

    # a page the site's robots.txt disallows is never fetched: it is left out like an unknown id
    import io
    import urllib.request

    def fake_urlopen(req, timeout=None):
        fetched.append(req.full_url)
        if req.full_url.endswith('/robots.txt'):
            return io.BytesIO(b'User-agent: *\nDisallow: /interspeech_2026/\n')
        return io.BytesIO(ISCA_PAGE.encode())

    fetched = []
    with monkeypatch.context() as mp:
        mp.setattr(urllib.request, 'urlopen', fake_urlopen)
        mp.setattr(sources.ISCA, '_robots', None, raising=False)
        new, old = 'isca:interspeech_2026.foo26_interspeech', 'isca:interspeech_2025.lu25c_interspeech'
        assert list(sources.ISCA.fetch([new, old])) == [old]
        assert list(sources.ISCA.fetch([new])) == []  # robots.txt is read once
    assert fetched == [
        'https://www.isca-archive.org/robots.txt',
        'https://www.isca-archive.org/interspeech_2025/lu25c_interspeech.html',
    ]

    # the graph's box reads links on the server
    assert client.get('/ui/paper_id?q=https://jmlr.org/papers/v24/18-080.html').get_json() == {'pid': 'jmlr:v24.18-080'}
    assert client.get('/ui/paper_id?q=no+such+thing').status_code == 404

    # a NeurIPS paper that is on arXiv too (here: one of ours, by title) is saved as that one;
    # one only the titles table knows is fetched from arXiv
    ours = next(iter(corpus))
    other = dict(corpus[ours], _id='2101.00001', _idv='2101.00001v1', title='A quantum paper in another category')
    with db.get_refs_db() as rdb:
        rdb.put_titles([(__import__('aslite.refs', fromlist=['x']).title_hash(other['title']), '2101.00001')])
    nips = 'neurips:2017.3f5ee243547dee91fbd053c1c4a845aa'
    pmlr = 'pmlr:v202.aamand23a'
    found = {
        nips: dict(paper, _id=nips, title=corpus[ours]['title']),
        pmlr: dict(paper, _id=pmlr, title=other['title']),
    }
    asked = []
    for src in (sources.NEURIPS, sources.PMLR, sources.ARXIV):
        monkeypatch.setattr(src, 'slot', lambda: contextlib.nullcontext())
    monkeypatch.setattr(db, 'arxiv_slot', lambda: contextlib.nullcontext())
    monkeypatch.setattr(sources.NEURIPS, 'fetch', lambda ids: asked.append(ids) or {i: found[i] for i in ids})
    monkeypatch.setattr(sources.PMLR, 'fetch', lambda ids: asked.append(ids) or {i: found[i] for i in ids})
    monkeypatch.setattr(sources.ARXIV, 'fetch', lambda ids: asked.append(ids) or {'2101.00001': other})
    login(client)
    text = 'https://papers.nips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf\npmlr:v202.aamand23a'
    got = client.post('/import', data={'text': text, 'tag': 'twins'}).get_json()['results']
    assert [(r['pid'], r['status']) for r in got] == [
        (ours, f'on arXiv too ({ours}), already here'),
        ('2101.00001', 'on arXiv too (2101.00001), added from arXiv'),
    ]
    assert asked == [[pmlr], [nips], ['2101.00001']] or asked == [[nips], [pmlr], ['2101.00001']]
    assert db.get_tags('alice')['twins'] == {ours, '2101.00001'}
    assert nips not in db.get_papers_db() and pmlr not in db.get_papers_db()

    # without a titles table hit, arXiv's search finds it (one API call, counted as a fetch)
    jmlr = 'jmlr:v24.18-080'
    on_arxiv = dict(other, _id='2302.00002', _idv='2302.00002v1', title='Approximation Bounds for Clustering')
    found[jmlr] = dict(paper, _id=jmlr, title='Approximation bounds for clustering')
    monkeypatch.setattr(sources.JMLR, 'slot', lambda: contextlib.nullcontext())
    monkeypatch.setattr(sources.JMLR, 'fetch', lambda ids: {i: found[i] for i in ids})
    monkeypatch.setattr(sources.ARXIV, 'by_title', lambda t, same: on_arxiv if same(on_arxiv) else None)
    got = client.post('/import', data={'text': 'https://jmlr.org/papers/v24/18-080.html', 'tag': 'twins'}).get_json()
    assert got['results'][0]['status'] == 'on arXiv too (2302.00002), added from arXiv'
    assert '2302.00002' in db.get_papers_db() and jmlr not in db.get_papers_db()

    # a title of a few words is only the same paper with an author in common
    from aslite.refs import same_paper

    sam = {'title': 'Segment anything', 'authors': [{'name': 'A. Kirillov'}, {'name': 'Someone Else'}]}
    assert same_paper(sam, 'Segment Anything', [{'name': 'Alexander Kirillov'}])
    assert not same_paper(sam, 'Segment Anything', [{'name': 'Jane Doe'}])
    assert not same_paper(sam, 'Segment Anything Again', [{'name': 'Alexander Kirillov'}])
    long_title = dict(sam, title=on_arxiv['title'])
    assert same_paper(long_title, on_arxiv['title'].upper(), [{'name': 'Jane Doe'}])  # long titles are enough


def test_papers_that_reach_arxiv_later_are_merged_into_it(client, corpus):
    """a paper added from another site, then its arXiv version: users' marks and citations move to arXiv's"""
    from aslite import db, refs

    ours = sorted(corpus)[0]
    acl, citing = '2024.acl-long.12', sorted(corpus)[1]
    with db.get_papers_db() as pdb:
        pdb.upsert([dict(corpus[ours], _id=acl, _idv=acl + 'v1', title=corpus[ours]['title'].upper())])
    login(client)
    client.post(f'/add/{acl}/nlp')
    client.post(f'/addneg/{ours}/other')
    client.post(f'/read/{acl}')
    client.post(f'/note/{acl}', data={'text': 'read this'})
    with db.get_refs_db() as rdb:
        rdb.put_refs(citing, 'ok', [(1, acl, 'T', None, 'T')], 'pdf')
    with db.get_papers_db() as pdb, db.get_refs_db() as rdb:
        assert refs.merge_twins(pdb, rdb) == [(acl, ours)]
        assert acl not in pdb and ours in pdb
        assert rdb.references_of(citing)[2][0][1] == ours
        assert refs.merge_twins(pdb, rdb) == []
    assert db.get_tags('alice')['nlp'] == {ours} and db.get_tags('alice', neg=True)['other'] == {ours}
    assert ours in db.get_reads('alice') and db.get_notes('alice', [ours]) == {ours: 'read this'}


def test_arxiv_version_arriving_after_the_other_copy_is_found(client, corpus):
    """the other site's copy has the same title and came first: the twin search must not find it instead"""
    from aslite import db, refs

    p = corpus[sorted(corpus)[0]]
    title = 'A brand new title about merging twin papers'
    acl, arx = '2024.acl-long.77', '2699.00001'
    with db.get_papers_db() as pdb, db.get_refs_db() as rdb:
        pdb.upsert([dict(p, _id=acl, _idv=acl + 'v1', title=title)])
        pdb.upsert([dict(p, _id=arx, _idv=arx + 'v1', title=title)])
        assert refs.merge_twins(pdb, rdb) == [(acl, arx)]


def test_rate_limits(client, corpus, monkeypatch):
    import serve

    monkeypatch.setattr(
        serve,
        'RATE_LIMITS',
        {'rank': (2, 60), 'search': (3, 60), 'login': (2, 300), 'import': (1, 3600), 'visitors': (1000, 60)},
    )
    pids = list(corpus)
    # distinct queries: a repeated one comes from the cache and costs nothing
    assert [client.get(f'/ui/list?rank=pid&pid={p}').status_code for p in pids[:3]] == [200, 200, 429]
    assert client.get(f'/ui/list?rank=pid&pid={pids[0]}').status_code == 200  # cached
    assert [client.get(f'/ui/list?q=vision{i}').status_code for i in range(4)] == [200, 200, 200, 429]
    assert client.get('/ui/list').status_code == 200  # cheap pages are never limited
    login(client)  # signs up; the login limit counts this attempt too
    assert login(client, password='wrong password').status_code == 403
    assert login(client, password='wrong password').status_code == 429
    # logged in, a client is the user rather than the ip: a fresh budget, then the limit again
    codes = [client.get(f'/ui/list?rank=pid&pid={p}').status_code for p in pids[3:6]]
    assert codes == [200, 200, 429]
    r = client.get(f'/ui/list?rank=pid&pid={pids[6]}')
    assert r.status_code == 429 and int(r.headers['Retry-After']) >= 1


def test_read_only_view_of_shared_accounts(client, corpus):
    from aslite import db

    pid = next(iter(corpus))
    login(client)
    client.post(f'/add/{pid}/cv')
    client.post('/register_email', data={'email': 'alice@example.org'})
    client.post('/logout')

    # off by default: an empty password gets nowhere
    assert login(client, password='').status_code == 403
    login(client)
    client.post('/sharing', data={'public': '1'})
    assert db.get_user('alice')['public'] == 1
    client.post('/logout')

    r = login(client, password='')
    assert r.status_code == 302
    assert client.get('/ui/me').get_json()['readonly'] is True
    assert client.get('/ui/list?rank=tags&tags=cv').status_code == 200
    assert b'alice@example.org' not in client.get('/ui/profile').data  # the email stays private
    for url in [f'/add/{pid}/x', f'/sub/{pid}/cv', f'/addneg/{pid}/cv', '/del/cv', '/import', '/digest', '/sharing']:
        assert client.post(url, data={'text': '2501.00001', 'public': '0', 'email': ''}).status_code == 403, url
    assert db.get_tags('alice') == {'cv': {pid}} and db.get_user('alice')['public'] == 1

    # the owner turns sharing off: the read-only session ends on its next request
    db.set_public('alice', False)
    assert client.get('/ui/me').get_json()['user'] == ''
    assert client.post(f'/add/{pid}/x').data.startswith(b'error, not logged in')
    # and a wrong password is still wrong, sharing or not
    db.set_public('alice', True)
    assert login(client, password='wrong password').status_code == 403


def test_tag_check_and_rank_percentiles(client, corpus):
    vision = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']
    language = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CL']
    login(client)
    for p in vision[:8] + language[:1]:  # one paper in the wrong tag
        client.post(f'/add/{p}/cv')
    r = client.get('/tag_check?tag=cv').get_json()
    assert r['n'] == 9 and set(r['ranks']) == set(vision[:8] + language[:1])
    assert r['median'] < 0.2  # the vision papers predict each other (1/6 of this corpus is vision; random would be 0.5)
    assert [m['id'] for m in r['misfits']][:1] == [language[0]]  # and the odd one out is flagged first
    assert client.get('/tag_check?tag=nope').status_code == 404
    # rankings carry each paper's rank among all papers
    res = client.get('/ui/list?rank=tags&tags=cv').get_json()
    assert all(0 < p['pct'] <= 1 for p in res['papers'])


def test_search_results_show_how_well_they_fit_the_tags(client, corpus):
    vision = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']
    language = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CL']
    assert client.get('/ui/fit?pids=' + vision[0]).get_json() == {'fit': {}}  # no tags: nothing to fit
    login(client)
    for p in vision[:6]:
        client.post(f'/add/{p}/cv')
    for p in language[:6]:
        client.post(f'/add/{p}/nlp')
    # each paper gets its best tag only, and where it would rank there among all papers
    pids = [vision[10], language[20], 'no.such']
    fit = client.get('/ui/fit?pids=' + ','.join(pids)).get_json()['fit']
    assert set(fit) == {vision[10], language[20]}
    # (language is 5/6 of this corpus, so a top language paper is only "top 80%" for nlp: real
    # tags are small, here only the vision side says something)
    assert fit[vision[10]]['tag'] == 'cv'
    assert all(0 < f['pct'] <= 1 for f in fit.values())
    assert fit[vision[10]]['pct'] < 0.3  # vision is 1/6 of the corpus: its papers top the cv ranking


def test_tag_pages_and_landing(client, corpus):
    from aslite import db

    login(client)
    assert client.get('/ui/list').get_json()['gvars']['rank'] == 'time'  # nothing saved yet: the newest papers
    vision = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']
    for p in vision[:3]:
        client.post(f'/add/{p}/cv')
    # with tags, the main page is the best recent papers for them
    res = client.get('/ui/list').get_json()
    g = res['gvars']
    assert (g['rank'], g['tags'], g['time_filter']) == ('tags', 'all', '30')
    assert all(p.get('pct') for p in res['papers']) and res['papers']
    # page 2 is /?page_number=2: still "For you" (it once fell back to the newest papers, which
    # looked like random recommendations)
    import serve

    assert client.get('/ui/list?page_number=2').get_json()['gvars']['rank'] == 'tags'
    assert serve.FOR_YOU_DAYS == 30
    # every tag has a page with its saved papers, newest first
    res = client.get('/ui/list?rank=saved&tags=cv').get_json()
    assert res['tag_view'] and res['n_saved'] == 3
    times = db.get_papers_db().times()
    ids = [p['id'] for p in res['papers']]
    assert ids == sorted(vision[:3], key=times.get, reverse=True)


def test_unindexed_papers_are_explained(client, corpus):
    import random

    from aslite import db
    from conftest import make_paper

    login(client)
    new = make_paper(999, 'vision', random.Random(5))
    new.update(_id='2602.99999', _idv='2602.99999v1')
    db.get_papers_db().upsert([new])  # added after compute.py ran: not in the features yet
    client.post('/add/2602.99999/fresh')
    res = client.get('/ui/list?rank=tags&tags=fresh').get_json()
    assert res['papers'] == [] and 'added recently' in res['notice']
    res = client.get('/ui/list?rank=pid&pid=2602.99999').get_json()
    assert 'added recently' in res['notice']


def test_import_needs_a_tag(client, corpus):
    login(client)
    r = client.post('/import', data={'text': next(iter(corpus))})
    assert r.status_code == 400 and b'Pick a tag' in r.data


def test_for_you_can_let_each_tag_pick_in_turns(client, corpus):
    login(client)
    vision = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']
    language = [p for p in corpus if corpus[p]['tags'][0]['term'] != 'cs.CV']
    for p in vision[:4]:
        client.post(f'/add/{p}/cv')
    for p in language[:4]:
        client.post(f'/add/{p}/nlp')
    # the default: one model on all tags together, no per-tag labels
    papers = client.get('/ui/list?rank=tags&tags=all&skip_have=yes').get_json()['papers']
    assert papers and not any(p.get('for_tag') for p in papers)
    papers = client.get('/ui/list?rank=tags&tags=all&skip_have=yes&mix=turns').get_json()['papers']
    # one model per tag, taking turns: every paper says which tag picked it, and both get a say
    assert [p['for_tag'] for p in papers[:4]] == ['cv', 'nlp', 'cv', 'nlp']
    assert all(corpus[p['id']]['tags'][0]['term'] == 'cs.CV' for p in papers[:6] if p['for_tag'] == 'cv')
    assert len({p['id'] for p in papers}) == len(papers)
    # the C used by default is shown
    from aslite.rank import DEFAULT_C

    g = client.get('/ui/list?rank=tags&tags=cv&model=logreg&feats=tfidf').get_json()['gvars']
    assert g['default_c'] == f'{DEFAULT_C[("logreg", "tfidf")]:g}'


def test_downvotes_are_visible_and_only_hide_for_their_tag(client, corpus):
    login(client)
    vision = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']
    for p in vision[:4]:
        client.post(f'/add/{p}/cv')
        client.post(f'/add/{p}/images')
    bad = vision[5]
    client.post(f'/addneg/{bad}/cv')
    # the tag page lists its downvotes in their own tab
    res = client.get('/ui/list?rank=down&tags=cv').get_json()
    assert res['n_down'] == 1 and [p['id'] for p in res['papers']] == [bad]
    assert client.get('/ui/list?rank=down&tags=images').get_json()['papers'] == []
    # hidden from the tag it was marked for, but still recommended for the other one
    ids = lambda tag: [p['id'] for p in client.get(f'/ui/list?rank=tags&tags={tag}&skip_have=yes').get_json()['papers']]
    assert bad not in ids('cv') and bad in ids('images')
    assert not set(vision[:4]) & set(ids('images'))  # saved papers stay hidden everywhere


def test_shared_links(client, corpus):
    from aslite import db

    vision = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']
    login(client, user='bob')
    for p in vision[:4]:
        client.post(f'/add/{p}/cv')
    client.post(f'/addneg/{vision[6]}/cv')
    client.post('/logout')
    # not shared: a link shows nothing of bob's
    res = client.get('/ui/list?u=bob&rank=saved&tags=cv').get_json()
    assert res['not_shared'] == 'bob' and res['papers'] == []
    db.set_public('bob', True)
    # shared: anyone with the link sees bob's tag, read-only, no login needed
    res = client.get('/ui/list?u=bob&rank=saved&tags=cv').get_json()
    assert res['viewing'] and res['owner'] == 'bob' and vision[0] in [p['id'] for p in res['papers']]
    assert client.get('/ui/list?u=bob&rank=tags&tags=cv').get_json()['papers']
    assert client.get('/tag_check?tag=cv&u=bob').status_code == 200
    assert client.get('/ui/digest?u=bob').get_json()['owner'] == 'bob'
    # a logged-in visitor can't vote on it, but can copy it into their own tags
    login(client)  # alice
    assert client.get('/ui/list?u=bob').get_json()['gvars']['tags'] == 'all'  # bob's "For you"
    r = client.post('/copy_tag', data={'owner': 'bob', 'tag': 'cv', 'as': 'bobs-cv'})
    assert r.status_code == 200 and 'bobs-cv' in r.get_json()['url']
    assert db.get_tags('alice')['bobs-cv'] == set(vision[:4])
    assert db.get_tags('alice', neg=True)['bobs-cv'] == {vision[6]}
    assert db.get_tags('bob')['cv'] == set(vision[:4])  # bob's own tag is untouched
    # writes never go to the owner, whatever the url says
    client.post(f'/add/{vision[5]}/cv?u=bob')
    assert vision[5] not in db.get_tags('bob')['cv']
    # sharing off again: links and copying stop at once
    db.set_public('bob', False)
    assert vision[0] not in client.get('/ui/list?u=bob&rank=saved&tags=cv').data.decode()
    assert client.post('/copy_tag', data={'owner': 'bob', 'tag': 'cv'}).status_code == 404


def test_search_ignores_the_pages_filters(client, corpus):
    login(client)
    pid = next(iter(corpus))
    client.post(f'/add/{pid}/cv')
    title = corpus[pid]['title']
    # the search box sends the page's filters along (here: those of "For you"); they don't apply
    r = client.get('/ui/list?' + 'q=' + title.split()[0] + '&rank=tags&time_filter=1&skip_have=yes')
    assert pid in r.data.decode()
    # unless search is picked explicitly
    r = client.get('/ui/list?q=' + title.split()[0] + '&rank=search&skip_have=yes')
    assert pid not in [p['id'] for p in r.get_json()['papers']]


def test_unknown_paper_and_odd_tag_names(client, corpus):
    login(client)
    assert 'no paper with this id' in client.get('/ui/list?rank=pid&pid=2999.99999').get_json()['notice']
    for bad in ('.', '..'):
        assert client.post('/import', data={'text': next(iter(corpus)), 'tag': bad}).status_code == 400


def test_errors_are_shown_by_the_app_or_as_pages(client, corpus):
    r = client.get('/ui/inspect?pid=2999.99999')
    assert r.status_code == 404 and r.get_json()['title'] == 'Unknown paper'
    # a plain form post (the oauth consent page's login) gets a page of the site
    r = client.post('/login', data={'username': 'bad name!', 'password': 'x'})
    assert r.status_code == 400 and b'<header' in r.data and b'Usernames are' in r.data
    r = client.post('/login', data={'username': 'bad name!', 'password': 'x'}, headers={'Accept': 'application/json'})
    assert r.status_code == 400 and 'Usernames are' in r.get_json()['error']


def test_newest_and_random_keep_to_the_time_window(client, corpus):
    # paper i came out i hours ago (conftest)
    for rank in ('time', 'random'):
        ids = [p['id'] for p in client.get(f'/ui/list?rank={rank}&time_filter=1').get_json()['papers']]
        assert ids and all(int(p.split('.')[1]) < 24 for p in ids), rank
    ids = [p['id'] for p in client.get('/ui/list?rank=time').get_json()['papers']]
    assert ids == sorted(ids)[:25]  # newest first


def test_static_files_are_versioned_and_cached(client):
    page = client.get('/about').get_data(as_text=True)
    assert '/static/app/lib.js?v=' in page and '/static/style.css?v=' in page
    assert 'immutable' in client.get('/static/app/lib.js?v=1').headers['Cache-Control']
    assert 'immutable' not in client.get('/static/app/lib.js').headers.get('Cache-Control', '')


def test_static_files_leave_the_session_alone(client):
    # a fresh session cookie plus Vary: Cookie on every script made browsers fetch them all again
    login(client)
    for path in ('/static/app/lib.js?v=1', '/thumb/figure/0000.00001'):
        r = client.get(path)
        assert 'Set-Cookie' not in r.headers and 'Cookie' not in r.headers.get('Vary', ''), path
    me = client.get('/ui/me')
    assert me.get_json()['user'] == 'alice'  # the session itself is untouched


def test_published_filter_and_venues(client, corpus):
    from aslite import db

    pids = sorted(corpus)
    with db.get_papers_db() as pdb:
        p = pdb[pids[3]]
        p['arxiv_comment'], p['_version'] = '8 pages. Accepted at NeurIPS 2026', 2
        pdb.upsert([p])
    for url in ('/?rank=time&published=yes', '/?rank=search&q=paper&published=yes'):
        ids = [x['id'] for x in client.get('/ui/list' + url[1:]).get_json()['papers']]
        assert ids == [pids[3]], url
    page = client.get('/ui/list?rank=time').get_json()['papers']
    assert next(x for x in page if x['id'] == pids[3])['venue'] == 'Accepted at NeurIPS 2026'
    # recommendations too
    login(client)
    for x in pids[:6]:
        client.post(f'/add/{x}/t')
    res = client.get('/ui/list?rank=tags&tags=t&published=yes').get_json()['papers']
    assert all(x['venue'] for x in res)


def test_old_papers_db_gets_the_new_columns(tmp_path, monkeypatch):
    """a papers.sqlite from before journal_ref/venue: both columns added, venues filled in once"""
    import sqlite3

    from aslite import db

    path = str(tmp_path / 'old.sqlite')
    con = sqlite3.connect(path)
    schema = db.PAPERS_SCHEMA.replace(
        ",\n    journal_ref TEXT NOT NULL DEFAULT '',  -- where it was published, if the authors said so\n    venue TEXT NOT NULL DEFAULT ''         -- aslite.arxiv.venue() of comment and journal_ref",
        '',
    )
    assert 'venue' not in schema.split('CREATE INDEX')[0]
    con.executescript(schema)
    con.execute(
        "INSERT INTO papers (id, version, time, time_str, published, title, summary, authors, categories, comment) "
        "VALUES ('2601.00001', 1, 0, '', '', 't', 's', '[]', '[]', 'Accepted to ACL 2026')"
    )
    con.commit()
    con.close()
    with db.get_papers_db(path) as pdb:
        assert pdb.venues() == {'2601.00001': 'Accepted to ACL 2026'}
        assert pdb.search('t')[0] == ['2601.00001']


def test_signup_asks_about_a_public_profile(client):
    from aslite import db

    asks = lambda: client.get('/ui/me').get_json()['ask_public']
    assert not asks()
    client.post('/login', data={'username': 'pub', 'password': 'correct horse'})
    assert db.get_user('pub')['public'] == 0 and asks()  # private until answered
    client.post('/sharing', data={'public': '1'})
    assert db.get_user('pub')['public'] == 1 and not asks()  # asked once
    client.post('/logout')
    client.post('/login', data={'username': 'priv', 'password': 'correct horse'})
    client.post('/sharing', data={})  # unticked
    assert db.get_user('priv')['public'] == 0
    client.post('/logout')
    client.post('/login', data={'username': 'priv', 'password': 'correct horse'})  # a login doesn't ask again
    assert not asks()


def test_search_fixes_typos_unless_asked_not_to(client, corpus, monkeypatch):
    import serve
    from aslite.spell import Speller

    assert serve.get_speller() is not None  # compute.py wrote the words
    pid, p = next(iter(corpus.items()))
    word = max(p['title'].lower().split(), key=len)
    monkeypatch.setattr(serve, 'get_speller', lambda: Speller({word: 100}))
    r = client.get('/ui/list?rank=search&q=' + word[0] + word[2:]).get_json()  # one letter missing
    assert r['gvars']['corrected'] == word and pid in [p['id'] for p in r['papers']]
    r = client.get('/ui/list?rank=search&exact=yes&q=' + word[0] + word[2:]).get_json()
    assert r['gvars']['corrected'] == ''


def test_stats_show_page_speed_and_background_work(client, corpus):
    from aslite import db

    login(client)
    vision = [p for p in corpus if corpus[p]['tags'][0]['term'] == 'cs.CV']
    for p in vision[:3]:
        client.post(f'/add/{p}/cv')
    client.get('/ui/list?rank=search&q=vision')
    client.get('/ui/list?rank=tags&tags=cv')
    db.put_job('embed', 12.0, papers=8, left=400)
    stats = client.get('/ui/stats').get_json()
    assert (stats['users'], stats['active_users']) == (1, 1)
    client.post('/logout')
    assert 'users' not in client.get('/ui/stats').get_json()
    login(client)
    labels = [p['label'] for p in stats['pages']['user']]
    for label in ('Search', 'Vote: save', 'Recommendations', 'Training a model (after a vote, or while a page waits)'):
        assert label in labels
    assert stats['computes'] and stats['computes'][0]['peak']  # conftest's compute.py run
    assert stats['embed']['left'] == 400 and stats['embed']['eta'] == '50.0 days'


def test_read_marks_and_the_to_read_tab(client, corpus):
    pids = sorted(corpus)[:3]
    login(client)
    for p in pids:
        client.post(f'/add/{p}/cv')
    client.post(f'/add/{pids[2]}/nlp')
    assert client.post(f'/read/{pids[0]}').data == b'ok'

    def to_read(tags):
        return {p['id'] for p in client.get(f'/ui/list?rank=unread&tags={tags}').get_json()['papers']}

    assert to_read('cv') == set(pids[1:]) and to_read('nlp') == {pids[2]} and to_read('all') == set(pids[1:])
    res = client.get('/ui/list?rank=saved&tags=cv').get_json()
    assert res['n_unread'] == 2 and res['n_saved'] == 3
    marks = {p['id']: p['read'] for p in client.get('/ui/list?rank=saved&tags=cv').get_json()['papers']}
    assert marks == {pids[0]: True, pids[1]: False, pids[2]: False}
    client.post(f'/read/{pids[2]}')
    assert to_read('all') == {pids[1]}
    client.post(f'/unread/{pids[0]}')
    assert to_read('cv') == {pids[0], pids[1]}
    assert client.post('/read/9999.99999').data.startswith(b'error')
    assert [r['pid'] for r in client.get('/export').get_json()['read']] == [pids[2]]
    client.post('/logout')
    assert client.post(f'/read/{pids[1]}').data.startswith(b'error, not logged in')


def test_old_users_db_gets_the_reads_table(tmp_path, monkeypatch):
    """a users.sqlite from before read marks: the table appears, the old tags stay"""
    import sqlite3

    from aslite import db

    path = str(tmp_path / 'users.sqlite')
    con = sqlite3.connect(path)
    con.executescript(db.USERS_SCHEMA + 'DROP TABLE reads;')
    assert 'reads' not in {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
    con.execute("INSERT INTO tags (user, tag, pid, neg) VALUES ('alice', 'cv', '2601.00001', 0)")
    con.commit()
    con.close()
    monkeypatch.setattr(db, 'USERS_DB_FILE', path)
    assert db.get_reads('alice') == set()
    db.set_read('alice', '2601.00001')
    assert db.get_reads('alice') == {'2601.00001'} and db.get_tags('alice') == {'cv': {'2601.00001'}}


def test_removing_a_tags_last_saved_paper_deletes_the_tag(client, corpus):
    from aslite import db

    pids = sorted(corpus)
    login(client)
    client.post(f'/add/{pids[0]}/foo')
    client.post(f'/add/{pids[1]}/foo')
    client.post(f'/addneg/{pids[2]}/foo')
    db.set_digest_size('alice', 'foo', 3)
    client.post(f'/sub/{pids[0]}/foo')
    assert db.get_tags('alice') == {'foo': {pids[1]}}  # one left: still there
    client.post(f'/sub/{pids[1]}/foo')
    assert db.get_tags('alice') == {} and db.get_tags('alice', neg=True) == {} and db.get_digest_sizes('alice') == {}
    assert 'foo' not in client.get('/ui/import').get_json()['user_tags']


def test_health_not_counted(client, monkeypatch):
    import serve

    seen = []
    monkeypatch.setattr(serve.metrics, 'record', lambda name, sec, who='': seen.append((name, who)))
    assert client.get('/health').data == b'ok'
    client.get('/about')
    assert seen == [('shell', 'visitor')]


def test_logged_in_users_go_first(client, corpus, monkeypatch):
    """visitors' slow requests share VISITOR_SLOTS per worker; with them busy a visitor is turned away, a user isn't"""
    import serve

    pids = sorted(corpus)
    assert client.get(f'/ui/list?rank=pid&pid={pids[0]}').status_code == 200
    assert client.get(f'/ui/list?rank=pid&pid={pids[1]}').status_code == 200  # the slot was given back
    assert serve._visitor_slots['visitors'].acquire(blocking=False)  # a crawler holds the visitors' slot
    try:
        r = client.get(f'/ui/list?rank=pid&pid={pids[2]}')
        assert r.status_code == 503 and r.headers['Retry-After'] and 'logged-in users go first' in r.get_json()['error']
        assert client.get('/ui/list?rank=time').status_code == 200  # cheap lists aren't held back
        login(client)
        assert client.get(f'/ui/list?rank=pid&pid={pids[2]}').status_code == 200
        client.post('/logout')
        # agents without a token have their own pool: the crawlers' busy slot doesn't stop them
        r = client.get('/api/search?query=vision')
        assert r.status_code == 200, r.get_json()
    finally:
        serve._visitor_slots['visitors'].release()
    monkeypatch.setitem(serve.RATE_LIMITS, 'visitors', (1, 3600))  # all visitors together, from any ip
    serve._buckets.pop(('visitors', 'all visitors'), None)
    assert client.get(f'/ui/list?rank=pid&pid={pids[3]}').status_code == 200
    assert client.get(f'/ui/list?rank=pid&pid={pids[4]}', environ_base={'REMOTE_ADDR': '10.9.9.9'}).status_code == 503
    stats = client.get('/ui/stats').get_json()['pages']
    assert 'Turned away: busy, logged-in users first' in [p['label'] for p in stats['visitor']]
    assert 'Similar papers' in [p['label'] for p in stats['user']]


def test_robots_txt_keeps_crawlers_off_the_computed_lists(client):
    import urllib.robotparser

    r = client.get('/robots.txt')
    assert r.status_code == 200 and r.mimetype == 'text/plain'
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(r.get_data(as_text=True).splitlines())
    assert rp.can_fetch('bot', '/about') and rp.can_fetch('bot', '/llms.txt')
    assert rp.can_fetch('bot', '/api/search?q=x') and rp.can_fetch('bot', '/mcp')  # agents are welcome
    for path in ('/?rank=pid&pid=2401.00001', '/graph?pid=2401.00001', '/ui/graph?pid=x', '/read?pid=x'):
        assert not rp.can_fetch('bot', path), path


def test_searching_a_link_to_a_missing_paper_offers_to_add_it(client, corpus, monkeypatch):
    """a paper link in the search box that isn't here: no junk results, the page says what it is (and offers to add it)"""
    import contextlib

    from aslite import db, sources

    r = client.get('/ui/list?q=https://arxiv.org/abs/2501.99999').get_json()
    assert r['missing'] == {'pid': '2501.99999', 'source': 'arXiv', 'url': sources.abs_url('2501.99999')}
    assert r['papers'] == [] and not r['gvars'].get('corrected')
    # nothing was fetched by looking (never from a GET)
    assert '2501.99999' not in db.get_papers_db()
    # a paper that is here: no offer, it comes first
    pid = next(iter(corpus))
    r = client.get('/ui/list?q=arxiv.org/abs/' + pid).get_json()
    assert r['missing'] is None and r['papers'][0]['id'] == pid
    assert client.get('/ui/list?q=vision').get_json()['missing'] is None
    # adding it is the import endpoint, as the box does it
    paper = dict(corpus[pid], _id='2501.99999', _idv='2501.99999v1', title='A paper from outside')
    monkeypatch.setattr(db, 'arxiv_slot', lambda: contextlib.nullcontext())
    monkeypatch.setattr(sources.ARXIV, 'fetch', lambda ids: {'2501.99999': paper})
    login(client)
    got = client.post('/import', data={'text': '2501.99999', 'tag': 'new'}).get_json()['results'][0]
    assert got['pid'] == '2501.99999'
    r = client.get('/ui/list?q=2501.99999').get_json()
    assert r['missing'] is None and r['papers'][0]['id'] == '2501.99999'


def test_reading_offline_pack_and_pdfs(client, corpus, monkeypatch):
    import serve
    import enrich_daemon
    from aslite import db

    pids = sorted(corpus)[:3]
    assert client.get('/ui/offline').status_code == 403
    login(client)
    for p in pids:
        client.post(f'/add/{p}/cv')
    client.post(f'/read/{pids[0]}')
    client.post(f'/note/{pids[1]}', data={'text': 'for the flight'})
    with db.get_refs_db() as rdb:  # what pids[1] cites: one paper here, one elsewhere, one without an id
        rows = [
            (1, pids[2], 'T', None, 'T'),
            (2, '2401.00001', 'Elsewhere', None, 'E'),
            (3, None, '', '10.1/x', 'A raw one'),
        ]
        rdb.put_refs(pids[1], 'ok', rows, 'html')
        # someone else's paper cites pids[2] twice and itself: one citation
        other = sorted(corpus)[10]
        rdb.put_refs(
            other,
            'ok',
            [(1, pids[2], 'T', None, 'T'), (2, pids[2], 'T', None, 'T'), (3, other, 'O', None, 'O')],
            'html',
        )
    db.save_digest('alice', [{'tag': 'cv', 'papers': [(pids[1], 1.0)]}], 7)
    pack = client.get('/ui/offline').get_json()
    digest = next(s for s in pack['sections'] if s['key'] == 'digest')
    assert [p['id'] for p in digest['papers']] == [pids[1]] and pack['digest_time']  # as sent, though in To read too
    toread = next(s for s in pack['sections'] if s['key'] == 'toread')
    assert {p['id'] for p in toread['papers']} == set(pids[1:])
    assert {p['offline_pdf'] for p in toread['papers']} == {''}
    assert next(p for p in toread['papers'] if p['id'] == pids[1])['note'] == 'for the flight'
    assert {p['id']: p['cites'] for p in toread['papers']} == {pids[1]: 0, pids[2]: 2}  # every bibliography we have
    # every card shows the count, and links it to the papers citing it, newest first
    cards = client.get('/ui/list?rank=saved&tags=cv').get_json()['papers']
    assert {p['id']: p['cites'] for p in cards}[pids[2]] == 2
    times = {p: corpus[p]['_time'] for p in (pids[1], other)}
    d = client.get(f'/ui/list?rank=citing&pid={pids[2]}').get_json()
    assert [p['id'] for p in d['papers']] == sorted(times, key=lambda p: -times[p])
    assert d['heading'] == 'Citing: ' + corpus[pids[2]]['title'] and 'likely cited more' in d['notice']
    digest_cards = client.get('/ui/digest').get_json()['sections'][0]['papers']
    assert digest_cards[0]['cites'] == 0
    ids = [p['id'] for s in pack['sections'] if s['key'] != 'digest' for p in s['papers']]
    assert len(ids) == len(set(ids))  # a paper is in one section only (the digest shows them as sent)
    refs = next(p for p in toread['papers'] if p['id'] == pids[1])['refs']
    assert [(r['id'], r['here'], r['saved']) for r in refs] == [
        (pids[2], True, ['cv']),
        ('2401.00001', False, []),
        (None, False, []),
    ]
    assert (
        refs[0]['title'] == corpus[pids[2]]['title']
        and refs[2]['title'] == 'A raw one'
        and refs[2]['url'] == 'https://doi.org/10.1/x'
    )
    # the other saved papers (read ones too) come along for searching offline, without thumbnails
    rest = next(s for s in pack['sections'] if s['key'] == 'saved')
    assert rest['extra'] and [p['id'] for p in rest['papers']] == [pids[0]] and not rest['papers'][0]['thumb_url']
    assert not toread['extra'] and 'the' in pack['stopwords']
    assert any(u.endswith('katex.min.js') for u in pack['warm'])

    # PDFs: only with the enrich daemon, which fetches them; only the asker gets them
    assert client.post('/offline/pdfs', data={'pids': pids[1]}).status_code == 400
    monkeypatch.setattr(serve, 'ENRICH_ON', True)
    r = client.post('/offline/pdfs', data={'pids': f'{pids[1]},{pids[2]},9999.99999'}).get_json()
    assert r['pdfs'] == {pids[1]: 'waiting', pids[2]: 'waiting'}
    assert client.get(f'/offline/pdf/{pids[1]}').status_code == 404

    class Fetch:
        def get(self, url, max_bytes):
            return (url, b'%PDF-1.5 paper') if pids[1] in url else (None, b'')

    # each request is the device's whole set: papers left out of it (read ones) make room
    client.post('/offline/pdfs', data={'pids': pids[0]})
    assert set(db.offline_pdfs('alice')) == {pids[0]}
    monkeypatch.setattr(serve, 'OFFLINE_PDF_MAX', 1)
    r = client.post('/offline/pdfs', data={'pids': f'{pids[1]},{pids[2]}'}).get_json()
    assert r['left_out'] == 1 and set(db.offline_pdfs('alice')) == {pids[1]}
    monkeypatch.setattr(serve, 'OFFLINE_PDF_MAX', 60)
    client.post('/offline/pdfs', data={'pids': f'{pids[1]},{pids[2]}'})
    assert set(db.offline_pdfs('alice')) == {pids[1], pids[2]}
    assert enrich_daemon.fetch_pdfs(Fetch()) == 2
    assert db.pdfs_wanted() == []
    r = client.get(f'/ui/offline/pdfs?pids={pids[1]},{pids[2]}').get_json()
    assert r['pdfs'] == {pids[1]: 'ready', pids[2]: 'failed'}
    assert r['sizes'] == {pids[1]: len(b'%PDF-1.5 paper')}  # for the progress on the device
    r = client.get(f'/offline/pdf/{pids[1]}')
    assert r.status_code == 200 and r.data == b'%PDF-1.5 paper' and r.mimetype == 'application/pdf'

    # enrichment reads that copy instead of downloading it again, and keeps one it downloads for a waiting user
    assert pids[1] in enrich_daemon.wanted(db.get_papers_db()) and pids[1] in db.offline_pids()

    class NoNet:
        def get(self, url, max_bytes):
            raise AssertionError(f'downloaded {url} again')

    assert enrich_daemon.get_pdf(pids[1], NoNet()) == b'%PDF-1.5 paper'
    db.ask_pdfs('alice', [pids[0]])
    assert enrich_daemon.get_pdf(pids[0], Fetch()) == b''  # no PDF there: nothing kept
    Fetch.get = lambda self, url, max_bytes: (url, b'%PDF-1.5 other')
    assert enrich_daemon.get_pdf(pids[0], Fetch()) == b'%PDF-1.5 other'
    assert db.pdf_states([pids[0]])[pids[0]][0] == 'ok' and pids[0] not in db.pdfs_wanted()
    client.post('/logout')
    login(client, user='bob')
    assert client.get(f'/offline/pdf/{pids[1]}').status_code == 404  # alice's

    # gone after OFFLINE_KEEP_DAYS, and with the account
    assert db.expire_pdfs(now=time.time() + 8 * 86400) == 3
    assert not os.listdir(db.PDFS_DIR)
    db.ask_pdfs('alice', [pids[1]])
    db.save_pdf(pids[1], b'%PDF')
    db.delete_user('alice')
    assert not os.listdir(db.PDFS_DIR) and db.pdf_states([pids[1]]) == {}


def test_the_app_works_offline(client):
    r = client.get('/sw.js')
    assert r.status_code == 200 and r.mimetype == 'text/javascript' and 'Set-Cookie' not in r.headers
    assert 'no-cache' in r.headers['Cache-Control']
    assert client.get('/offline').status_code == 200  # an app page
    shell = client.get('/').get_data(as_text=True)
    assert '/static/app/offline.js?v=' in shell and 'manifest.webmanifest' in shell
    assert client.get('/static/manifest.webmanifest').status_code == 200
    # the PDF reader: an app page, and pdf.js's worker and fonts go onto the device with the pack
    import serve

    assert client.get('/read?pid=x').status_code == 200 and '/static/app/reader.js?v=' in shell
    warm = serve.offline_files()
    assert any(u.endswith('pdf.worker.min.mjs') for u in warm) and any(u.endswith('FoxitSerif.pfb') for u in warm)
    assert all(client.get(u).status_code == 200 for u in warm if 'pdfjs' in u)


def test_data_goes_out_gzipped(client):
    import gzip
    import json

    plain = client.get('/ui/list', headers={'Accept': 'application/json'})
    assert 'Content-Encoding' not in plain.headers  # the client didn't ask for it
    r = client.get('/ui/list', headers={'Accept': 'application/json', 'Accept-Encoding': 'gzip, br'})
    assert r.headers['Content-Encoding'] == 'gzip' and 'Accept-Encoding' in r.headers['Vary']
    ids = lambda d: [p['id'] for p in d['papers']]
    assert ids(json.loads(gzip.decompress(r.data))) == ids(plain.get_json())
    small = client.get('/ui/me', headers={'Accept-Encoding': 'gzip'})
    assert 'Content-Encoding' not in small.headers  # not worth it
    css = client.get('/static/style.css', headers={'Accept-Encoding': 'gzip'})
    assert 'Content-Encoding' not in css.headers  # send_file's, left alone


def test_search_goes_over_the_notes(client, corpus):
    pids = sorted(corpus)
    login(client)
    client.post(f'/note/{pids[7]}', data={'text': 'Read **again** for the Zorblax trick, see [here](https://x.org)'})
    ids = lambda q: [p['id'] for p in client.get('/ui/list?q=' + q).get_json()['papers']]
    assert ids('zorblax') == [pids[7]]  # a word only the note has, not "corrected" away
    assert ids('zorbl trick')[0] == pids[7]  # word prefixes, every word
    assert ids('zorblax nothere') == []
    client.post(f'/note/{pids[7]}', data={'text': ''})
    assert ids('zorblax') == []  # the cached result went with the note
    client.post(f'/note/{pids[7]}', data={'text': 'zorblax'})
    client.post('/logout')
    assert ids('zorblax') == []  # only the user's own search finds their notes


def test_search_results_say_what_to_mark(client):
    g = client.get('/ui/list?q=learning to rank').get_json()['gvars']
    assert g['highlight'] == [['learning', False], ['to', True], ['rank', False]]
    assert client.get('/ui/list?rank=time').get_json()['gvars']['highlight'] == []


def test_a_fresh_model_ranks_with_the_scores_its_fit_made(client, corpus, monkeypatch):
    """fit scores every paper anyway (for "top x%"): the page that trained the model doesn't score them twice"""
    import serve

    calls = []
    real = serve.apply
    monkeypatch.setattr(serve, 'apply', lambda *a, **k: calls.append(1) or real(*a, **k))
    pid = sorted(corpus)[5]
    first = client.get(f'/ui/list?rank=pid&pid={pid}').get_json()['papers']
    assert first and calls == []
    serve._rank_cache.clear()
    again = client.get(f'/ui/list?rank=pid&pid={pid}').get_json()['papers']  # the model from memory: scored now
    assert calls and [p['id'] for p in again] == [p['id'] for p in first]


def test_crawlers_get_a_cheap_page_per_paper(client, corpus):
    """/p/<id>: the paper as plain html, no session, cacheable; robots.txt lets crawlers in, the costly paths stay closed"""
    import urllib.robotparser

    from aslite import db

    pids = sorted(corpus)
    with db.get_refs_db() as rdb:
        rdb.put_refs(pids[0], 'ok', [(1, pids[1], 'x', '', 'raw')])  # it cites pids[1]
    r = client.get(f'/p/{pids[0]}')
    body = r.get_data(as_text=True)
    assert r.status_code == 200 and corpus[pids[0]]['title'] in body and corpus[pids[0]]['summary'] in body
    assert 'Set-Cookie' not in r.headers and 'public' in r.headers['Cache-Control']
    assert '<script' not in body and 'href="/?rank=pid' not in body  # "similar" is a form, which crawlers don't submit
    assert f'href="/p/{pids[1]}"' in body  # on to the next cheap page
    assert f'href="/p/{pids[0]}"' in client.get(f'/p/{pids[1]}').get_data(as_text=True)  # and back, as "cited by"
    assert client.get('/p/2601.99999').status_code == 404
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(client.get('/robots.txt').get_data(as_text=True).splitlines())
    assert rp.can_fetch('bot', f'/p/{pids[0]}')


def test_pages_rank_with_the_rough_pass_like_without(client, corpus, monkeypatch):
    """with the rough index the page scores only a shortlist (taken over from the fit): the same papers, same order"""
    import numpy as np

    import serve
    from aslite import rank as R

    with serve.app.test_request_context():
        f = dict(serve.get_features())
    x = f['x'].toarray().astype(np.float32)
    f['x_emb'] = x / np.linalg.norm(x, axis=1, keepdims=True)  # stand-in embeddings: the tfidf rows
    monkeypatch.setattr(serve, 'get_features', lambda: f)
    monkeypatch.setattr(R, 'COARSE_MIN', 10)
    monkeypatch.setattr(serve, 'COARSE_K', 60)  # shortlist half of the 120 papers
    monkeypatch.setattr(serve, 'COARSE_PER_RESULT', 1)
    monkeypatch.setattr(serve, 'RANK_CACHE_RESULTS', 5)  # a page asks for 26
    monkeypatch.setattr(R, 'COARSE_K', 60)
    calls = []
    real = serve.shortlist
    monkeypatch.setattr(serve, 'shortlist', lambda *a, **k: calls.append(real(*a, **k)) or calls[-1])
    pid = sorted(corpus)[0]

    def page(fresh_model=True):
        serve._rank_cache.clear()
        if fresh_model:
            serve._models.clear()
        return [p['id'] for p in client.get(f'/ui/list?rank=pid&pid={pid}').get_json()['papers']]

    f['x_coarse'] = None
    plain = page()
    f['coarse_proj'], f['x_coarse'], f['coarse_scale'] = R.coarse_index(f['x_emb'])
    assert page() == plain and calls == []  # trained now: the fit's shortlist is taken over
    # a model from memory: its own shortlist (about 60: the rough pass keeps ties at its cut)
    assert page(fresh_model=False) == plain and len(calls) == 1 and 60 <= len(calls[0]) <= 66


def test_papers_from_openreview(client, corpus, monkeypatch):
    """links to OpenReview, its API with the server's account, and the same paper kept once across sites"""
    import contextlib
    import io
    import json
    import urllib.error
    import urllib.request

    from aslite import db, refs, sources

    o = sources.OPENREVIEW
    for link in [
        'https://openreview.net/forum?id=nZeVKeeFYf9',
        'openreview.net/forum?id=nZeVKeeFYf9&noteId=abcdefgh',
        'https://openreview.net/pdf?id=nZeVKeeFYf9',
        'https://openreview.net/attachment?name=pdf&id=nZeVKeeFYf9',
    ]:
        assert sources.find_paper_id(link) == 'openreview:nZeVKeeFYf9', link
    pid = 'openreview:nZeVKeeFYf9'
    assert sources.is_paper_id(pid) and sources.source_of(pid) is o and '/' not in pid
    assert sources.links(pid)['url'] == 'https://openreview.net/forum?id=nZeVKeeFYf9'
    assert o.download_url(pid) == 'https://api2.openreview.net/pdf?id=nZeVKeeFYf9'

    # without the server's account: said so, and nothing is requested
    monkeypatch.delenv('OPENREVIEW_USERNAME', raising=False)
    login(client)
    got = client.post('/import', data={'text': 'https://openreview.net/forum?id=nZeVKeeFYf9', 'tag': 'or'}).get_json()
    assert got['results'][0]['status'] == o.unavailable() and 'account' in o.unavailable()
    assert o.headers(o.download_url(pid)) == {}

    # with it: logged in once (again after a 401), API 2 first, then API 1 for older venues
    monkeypatch.setenv('OPENREVIEW_USERNAME', 'bot@example.org')
    monkeypatch.setenv('OPENREVIEW_PASSWORD', 'pw')
    monkeypatch.setattr(sources.OpenReview, '_token', None)
    v2 = {
        'id': 'nZeVKeeFYf9',
        'forum': 'nZeVKeeFYf9',
        'readers': ['everyone'],
        'pdate': 1643673600000,  # Feb 1 2022
        'license': 'CC BY 4.0',
        'content': {
            'title': {'value': 'LoRA:  Low-Rank Adaptation'},
            'authors': {'value': ['Edward Hu', 'Yelong Shen']},
            'abstract': {'value': 'We adapt.'},
            'venue': {'value': 'ICLR 2022 poster'},
            'venueid': {'value': 'ICLR.cc/2022/Conference'},
        },
    }
    v1 = {
        'id': 'OldPaper01',
        'forum': 'OldPaper01',
        'readers': ['everyone'],
        'cdate': 1525132800000,
        'content': {'title': 'Old one', 'authors': ['A B']},
    }
    calls = []

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        calls.append((url, req.get_header('Authorization')))
        if url.endswith('/login'):
            return io.BytesIO(json.dumps({'token': 'tok%d' % len(calls)}).encode())
        if len([c for c in calls if 'id=nZeVKeeFYf9' in c[0]]) == 1:
            raise urllib.error.HTTPError(url, 401, 'expired', {}, None)
        if url.startswith('https://api2.') and 'nZeVKeeFYf9' in url:
            return io.BytesIO(json.dumps({'notes': [v2]}).encode())
        if url.startswith('https://api.') and 'OldPaper01' in url:
            return io.BytesIO(json.dumps({'notes': [v1]}).encode())
        return io.BytesIO(b'{"notes": []}')

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    found = o.fetch([pid, 'openreview:OldPaper01', 'openreview:Missing001'])
    assert list(found) == [pid, 'openreview:OldPaper01']
    assert [u.split('?')[0] for u, _ in calls[:4]] == [
        'https://api2.openreview.net/login',
        'https://api2.openreview.net/notes',
        'https://api2.openreview.net/login',
        'https://api2.openreview.net/notes',
    ]
    assert calls[3][1] == 'Bearer tok3'
    p = found[pid]
    assert (p['title'], p['summary'], p['_time_str'], p['arxiv_journal_ref']) == (
        'LoRA: Low-Rank Adaptation',
        'We adapt.',
        'Feb 01 2022',
        'ICLR 2022 poster',
    )
    assert [a['name'] for a in p['authors']] == ['Edward Hu', 'Yelong Shen'] and o.license(pid) == 'by/4.0'
    assert found['openreview:OldPaper01']['title'] == 'Old one' and o.license('openreview:OldPaper01') == ''
    # a rejected one isn't shown as published
    rejected = o.paper(dict(v2, content=dict(v2['content'], venue={'value': 'Submitted to ICLR 2022'})))
    assert (rejected['arxiv_journal_ref'], rejected['arxiv_comment']) == ('', 'Submitted to ICLR 2022')
    assert o.paper(dict(v2, id='review123', forum='nZeVKeeFYf9')) is None  # a review, not a paper

    # here already from the NeurIPS proceedings: kept once, as that one, without asking arXiv
    nips = 'neurips:2023.3f5ee243547dee91fbd053c1c4a845aa-Conference'
    base = corpus[sorted(corpus)[0]]
    with db.get_papers_db() as pdb:
        pdb.upsert([dict(base, _id=nips, _idv=nips + 'v1', title='LoRA: low-rank adaptation', authors=p['authors'])])
    monkeypatch.setattr(o, 'slot', lambda: contextlib.nullcontext())
    searched = []
    monkeypatch.setattr(sources.ARXIV, 'by_title', lambda t, same: searched.append(t))
    got = client.post('/import', data={'text': 'https://openreview.net/forum?id=nZeVKeeFYf9', 'tag': 'or'}).get_json()
    assert (got['results'][0]['pid'], got['results'][0]['status']) == (
        nips,
        f'on NeurIPS Proceedings too ({nips}), already here',
    )
    assert pid not in db.get_papers_db() and searched == [] and db.get_tags('alice')['or'] == {nips}

    # both copies here (from before): OpenReview's goes into the proceedings' one, with its saves
    with db.get_papers_db() as pdb:
        pdb.upsert([p])
    client.post(f'/add/{pid}/or2')
    with db.get_papers_db() as pdb, db.get_refs_db() as rdb:
        assert refs.merge_twins(pdb, rdb) == [(pid, nips)]
        assert pid not in pdb and refs.merge_twins(pdb, rdb) == []
    assert db.get_tags('alice')['or2'] == {nips}


def test_openreview_on_cards(client, corpus):
    """what openreview_sync.py stored about a paper is on its card, for visitors too"""
    from aslite import db, sources

    pid = '2601.00003'
    sub = {'id': 'Sub0000001', 'venue': 'ICLR 2027', 'status': 'review', 'ratings': [6, 8], 't': 2}
    with db.get_refs_db() as rdb:
        rdb.put_reviews({pid: [sub]})
    cards = [c for c in client.get('/ui/list?rank=pid&pid=' + pid).get_json()['papers'] if c['id'] == pid]
    assert cards and cards[0]['review']['matches'] == [sub]
    assert sources.review_status('Submitted to ICLR 2025', 'ICLR.cc/2025/Conference/Rejected_Submission') == 'rejected'
    assert sources.review_status('ICLR 2025 Poster', 'ICLR.cc/2025/Conference') == 'accepted'
    assert sources.review_status('Under review for TMLR', 'TMLR/Submitted') == 'review'
    assert sources.review_status('ICLR 2025 Conference Withdrawn Submission', 'x') == 'withdrawn'
    assert sources.OpenReview.short_name('TMLR/Submitted') == 'TMLR'


def test_openreview_sync(corpus, monkeypatch):
    """openreview_sync.py: a venue's public submissions with their replies, matched to our papers by title"""
    import io
    import json
    import urllib.error
    import urllib.request

    from conftest import run_script

    from aslite import db, sources

    pdb = db.PapersDB()
    a, b, c = (pdb.get_many([p])[p] for p in ('2601.00003', '2601.00004', '2601.00005'))
    monkeypatch.setenv('OPENREVIEW_USERNAME', 'bot@example.org')
    monkeypatch.setenv('OPENREVIEW_PASSWORD', 'pw')
    monkeypatch.setattr(sources.OpenReview, '_token', 'tok')
    venue = {
        'submission_name': {'value': 'Submission'},
        'submission_venue_id': {'value': 'ICLR.cc/2027/Conference/Submission'},
        'rejected_venue_id': {'value': 'ICLR.cc/2027/Conference/Rejected_Submission'},
    }

    def sub(i, title, venueid, replies, readers=('everyone',)):
        return {
            'id': f'Sub{i:07d}',
            'forum': f'Sub{i:07d}',
            'readers': list(readers),
            'cdate': 1790000000000 + i,
            'content': {'title': {'value': title}, 'venueid': {'value': venueid}},
            'details': {'replies': replies},
        }

    rev = lambda r, readers=('everyone',): {
        'readers': list(readers),
        'invitations': ['ICLR.cc/2027/Conference/Submission1/-/Official_Review'],
        'content': {'recommendation': {'value': r}},
    }  # noqa: E731
    notes = [
        # a review only the area chairs (and so maybe the admin's account) may read: not counted
        sub(1, a['title'], 'ICLR.cc/2027/Conference/Submission', [rev(6), rev(3), rev(1, ['ICLR/Area_Chairs'])]),
        sub(
            2,
            b['title'],
            'ICLR.cc/2027/Conference',
            [
                rev('8: strong accept'),
                {
                    'readers': ['everyone'],
                    'invitations': ['x/-/Decision'],
                    'content': {'decision': {'value': 'Accept (oral)'}},
                },
            ],
        ),
        sub(3, 'A paper that is nowhere here at all', 'ICLR.cc/2027/Conference/Submission', []),
        # a confidential submission the admin's account may read (they review it): never stored
        sub(4, c['title'], 'ICLR.cc/2027/Conference/Submission', [rev(9)], readers=['ICLR/Reviewers']),
    ]
    calls = []

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        calls.append(url)
        if '/groups?id=ICLR' in url:
            return io.BytesIO(json.dumps({'groups': [{'id': 'ICLR.cc/2027/Conference', 'content': venue}]}).encode())
        if '/groups?id=active_venues' in url:
            return io.BytesIO(
                json.dumps({'groups': [{'members': ['ICLR.cc/2027/Conference', 'Hidden/2027']}]}).encode()
            )
        if '/groups?id=Hidden' in url:
            return io.BytesIO(json.dumps({'groups': [{'id': 'Hidden/2027', 'content': {}}]}).encode())
        if 'invitation=ICLR' in url and 'details=replies' in url:
            return io.BytesIO(json.dumps({'notes': notes}).encode())
        if 'invitation=Hidden' in url:
            return io.BytesIO(b'{"notes": []}')
        raise AssertionError(url)

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    with db.get_refs_db() as rdb:  # a submission found before, at another venue: it stays
        rdb.put_reviews(
            {a['_id']: [{'id': 'Old0000001', 'venue': 'ICLR 2026', 'status': 'rejected', 'ratings': [], 't': 1}]}
        )
    code, out = run_script('openreview_sync.py', '--once')
    assert code == 0, out
    assert '3 public submissions, 2 under review, 2 of our papers' in out
    with db.get_refs_db() as rdb:
        got = rdb.reviews_of([a['_id'], b['_id'], c['_id']])
        assert c['_id'] not in got
        (new_a, old_a), (sb,) = got[a['_id']]['matches'], got[b['_id']]['matches']
        assert (new_a['venue'], new_a['status'], new_a['ratings'], old_a['id']) == (
            'ICLR 2027',
            'review',
            [6, 3],
            'Old0000001',
        )
        assert (sb['status'], sb['decision'], sb['ratings']) == ('accepted', 'Accept (oral)', [8])
        assert rdb.venue_synced('Hidden/2027')[1:] == (0, 0)
    # the next round: nothing due, only the list of venues is asked for
    n = len(calls)
    assert run_script('openreview_sync.py', '--once')[0] == 0
    assert len(calls) == n + 1

    # a 429: every process waits as long as it says
    def busy(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 429, 'slow down', {'Retry-After': '120'}, None)

    monkeypatch.setattr(urllib.request, 'urlopen', busy)
    slept = []
    monkeypatch.setattr('time.sleep', lambda s: slept.append(s))
    code, out = run_script('openreview_sync.py', '--venue', 'ICLR.cc/2027/Conference')
    assert 115 < db.host_backoff_left('openreview') <= 120 and max(slept) > 100


def test_openreview_service(corpus, monkeypatch):
    """the login stays in the openreview container: the others ask it, and it only hands out public things"""
    import io
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import openreview_service as svc

    from aslite import sources

    o = sources.OPENREVIEW
    # the service's side: logged in, public papers and PDFs only
    monkeypatch.setenv('OPENREVIEW_USERNAME', 'bot@example.org')
    monkeypatch.setenv('OPENREVIEW_PASSWORD', 'pw')
    monkeypatch.setattr(sources.OpenReview, '_token', 'tok')
    note = {
        'id': 'Pub0000001',
        'forum': 'Pub0000001',
        'readers': ['everyone'],
        'cdate': 1790000000000,
        'content': {'title': {'value': 'A public paper'}, 'authors': {'value': ['A B']}},
    }
    secret = dict(note, id='Sec0000001', forum='Sec0000001', readers=['ICLR/Reviewers'])
    real_urlopen = urllib.request.urlopen

    def upstream(req, timeout=None):
        url = req.full_url if hasattr(req, 'full_url') else req
        if url.startswith('http://127.0.0.1'):
            return real_urlopen(req, timeout=timeout)
        assert req.get_header('Authorization') == 'Bearer tok'
        if url.startswith('https://api.openreview.net'):  # API 1: nothing there
            return io.BytesIO(b'{"notes": []}')
        if '/notes?' in url:
            n = note if 'Pub0000001' in url else secret
            return io.BytesIO(json.dumps({'notes': [n]}).encode())
        if '/pdf?' in url:
            return io.BytesIO(b'%PDF-1.4 ...')
        raise AssertionError(url)

    monkeypatch.setattr(urllib.request, 'urlopen', upstream)
    assert svc.paper('Pub0000001')[1]['paper']['title'] == 'A public paper'
    assert svc.paper('Sec0000001')[0] == 404  # the admin may read it, the site may not have it
    assert svc.pdf('Pub0000001')[:2] == (200, b'%PDF-1.4 ...')
    assert svc.pdf('Sec0000001')[0] == 404

    # the others' side: no login, OPENREVIEW_PROXY; no token sent, no slot of their own
    monkeypatch.delenv('OPENREVIEW_USERNAME')
    monkeypatch.delenv('OPENREVIEW_PASSWORD')
    seen = []

    class Fake(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get('Authorization')))
            status, body = (200, b'{"ok": true}') if self.path == '/health' else (404, b'{}')
            if self.path.startswith('/paper?id=Pub0000001'):
                status, body = 200, json.dumps({'paper': {'_id': 'openreview:Pub0000001', 'title': 'x'}}).encode()
            self.send_response(status)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.delenv('OPENREVIEW_PROXY', raising=False)
        monkeypatch.setattr(sources.OpenReview, '_up', (0.0, False))
        assert o.unavailable()  # neither login nor service
        base = f'http://127.0.0.1:{server.server_port}'
        monkeypatch.setenv('OPENREVIEW_PROXY', base)
        assert o.unavailable() == ''
        got = o.fetch(['openreview:Pub0000001', 'openreview:Gone000001'])
        assert list(got) == ['openreview:Pub0000001']
        url = o.download_url('openreview:Pub0000001')
        assert url == base + '/pdf?id=Pub0000001' and sources.source_of_url(url) is o
        assert o.headers(url) == {} and all(a is None for _, a in seen)
        with o.slot():  # a no-op: the service keeps the pace
            pass
    finally:
        server.shutdown()
