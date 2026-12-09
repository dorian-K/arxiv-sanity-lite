"""references and thumbnails (aslite/refs.py, aslite/thumbs.py, enrich_daemon.py) and the Cited tab"""

import io
import os
import sys
import urllib.error

from conftest import login
from aslite import db, refs, thumbs


def bibitem(n, title=None, blocks=(), link=None):
    """a <li> as LaTeXML writes it: labelled (bibtex) or as plain blocks"""
    parts = [f'<span class="ltx_tag ltx_tag_bibitem">[{n}]</span>']
    if title is not None:
        parts += [
            '<span class="ltx_bibblock"><span class="ltx_text ltx_bib_author">A. Author, B. Author</span>'
            '<span class="ltx_text ltx_bib_year"> (2024)</span></span>',
            f'<span class="ltx_bibblock"><span class="ltx_text ltx_bib_title">{title}</span>.</span>',
        ]
    parts += [f'<span class="ltx_bibblock">{b}.</span>' for b in blocks]
    if link:
        parts.append(f'<span class="ltx_bibblock">External Links: <a href="{link}">Link</a></span>')
    parts.append('<span class="ltx_bibblock ltx_bib_cited">Cited by: <a href="#S1">§1</a>.</span>')
    return f'<li id="bib.bib{n}" class="ltx_bibitem">{"".join(parts)}</li>'


def page(*items, figures=''):
    return (
        '<html><body><div class="ltx_page_main">'
        + figures
        + '<ul class="ltx_biblist">'
        + ''.join(items)
        + '</ul></div></body></html>'
    )


def png(w=600, h=400):
    from PIL import Image

    out = io.BytesIO()
    Image.new('RGBA', (w, h), (200, 30, 30, 128)).save(out, 'PNG')
    return out.getvalue()


def pdf_bytes():
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def test_parse_splits_references_and_finds_their_titles():
    html = page(
        bibitem(1, 'Attention is all you need', link='https://arxiv.org/abs/1706.03762'),
        bibitem(2, blocks=['C. Writer and D. Writer', 'A hand-written reference title', 'In Some Venue, 2020']),
    )
    a, b = refs.parse(html)
    assert a['title'] == 'Attention is all you need' and 'https://arxiv.org/abs/1706.03762' in a['links']
    assert 'Cited by' not in a['raw'] and '§1' not in a['raw']
    assert refs.candidate_titles(b) == ['A hand-written reference title', 'In Some Venue, 2020']
    assert refs.norm('Über-Fast  GANs: a Study!') == 'uber fast gans a study'


def test_parse_pdf_reads_numbered_lists_only():
    body = '\n'.join(f'[{i}] A. Person. Some paper number {i}. In Venue, 2020.' for i in range(1, 6))
    got = refs.parse_pdf('1 Introduction\nblah blah\nReferences\n' + body)
    assert len(got) == 5 and got[0]['raw'] == 'A. Person. Some paper number 1. In Venue, 2020.'
    assert refs.parse_pdf('References\nSmith, J. (2020). A paper. Journal.\nDoe, A. (2019). Another.') == []
    assert refs.parse_pdf('no heading at all [1] x [2] y [3] z') == []


def test_parse_pdf_splits_author_year_lists():
    head = 'Published as a conference paper at ICLR 2015'  # a running head on every page
    entries = [
        'Amari, Shun-Ichi. Natural gradient works efficiently in learning. Neural computation, 1998.',
        'Duchi, John, Hazan, Elad, and Singer, Yoram. Adaptive subgradient methods for online learning and stochastic\noptimization. JMLR, 2011.',
        'Hinton, G.E. and Salakhutdinov, R.R. Reducing the dimensionality of data with neural networks. Science, 313\n(5786):504–507, 2006.',
        'Hinton, Geoffrey E, Srivastava, Nitish, and Salakhutdinov, Ruslan R. Im\ufffeproving neural networks by\npreventing co-adaptation of feature detectors. arXiv preprint arXiv:1207.0580, 2012b.',
        'van der Maaten, Laurens and Hinton, Geoffrey. Visualizing data using t-SNE. JMLR, 2008.',
        'Zeiler, Matthew D. Adadelta: An adaptive learning rate method. arXiv preprint arXiv:1212.5701, 2012.',
    ]
    text = (
        f'{head}\n1 Introduction\nblah\n9\n{head}\nREFERENCES\n'
        + '\n'.join(entries[:3])
        + f'\n10\n{head}\n'
        + '\n'.join(entries[3:])
        + f'\n11\n{head}'
    )
    got = [r['raw'] for r in refs.parse_pdf(text)]
    assert got == [' '.join(e.replace('Im\ufffeproving', 'Improving').split()) for e in entries]
    assert refs.PDF_END.search('\n10 APPENDIX\n') and refs.PDF_END.search('\nAppendix A\n')  # where the list ends
    # ACL style (names, then the year) and APA style (the year in parentheses)
    acl = [
        'Alan Akbik, Duncan Blythe, and Roland Vollgraf.\n2018. Contextual string embeddings for sequence\nlabeling. In COLING, pages\n1638–1649.',
        'Rie Kubota Ando and Tong Zhang. 2005. A framework\nfor learning predictive structures. JMLR.',
        'Samuel R. Bowman, Gabor Angeli, Christopher Potts,\nand Christopher D. Manning. 2015. A large annotated corpus. In EMNLP.',
        'Ciprian Chelba and Tony Robinson. 2013. One billion word benchmark. arXiv preprint arXiv:1312.3005.',
        'Z. Chen, H. Zhang, and L. Zhao. 2018. Quora question pairs.',
        'Wilson L Taylor. 1953. Cloze procedure. Journalism Bulletin.',
    ]
    got = [r['raw'] for r in refs.parse_pdf('References\n' + '\n'.join(acl))]
    assert got == [' '.join(e.split()) for e in acl]
    apa = [f'Person{i}, A. B. and Other, C. ({2010 + i}). Paper number {i}.\nSome Journal, 3:1-2.' for i in range(6)]
    assert len(refs.parse_pdf('References\n' + '\n'.join(apa))) == 6
    # prose after a references heading is no list
    assert refs.parse_pdf('References\n' + 'We thank, Someone. For help.\nAnd more text here.\n' * 4) == []


def test_references_are_matched_by_id_title_table_and_our_titles(corpus):
    pid, paper = next(iter(corpus.items()))
    with db.get_papers_db() as pdb, db.get_refs_db() as rdb:
        rdb.put_titles([(refs.title_hash('A Quantum Paper In Another Category'), '2101.00001')])
        m = refs.Matcher(pdb, rdb)
        assert m.match({'links': ['https://arxiv.org/abs/2401.12345v2'], 'raw': ''}) == ('2401.12345', 'id')
        assert m.match({'title': 'A quantum paper in another category', 'raw': ''}) == ('2101.00001', 'title')
        assert m.match({'title': paper['title'].lower(), 'raw': ''}) == (pid, 'title')  # ours, not in the table
        raw = f"[3] Someone. {paper['title']}. In Proceedings of Things, 2021."
        assert m.match({'raw': raw, 'links': [], 'blocks': []}) == (pid, 'text')
        # a PDF reference: no labels, but one piece of it is a title from the table
        raw = 'J. Doe and K. Roe. A quantum paper in another category. Phys. Rev. A, 2019.'
        assert m.match({'raw': raw, 'links': [], 'blocks': []}) == ('2101.00001', 'text')
        assert m.match({'title': 'Nothing like this exists anywhere', 'raw': 'x'}) == (None, None)


def test_the_figure_thumbnail_is_the_first_real_figure():
    grid = ''.join(f'<img class="ltx_graphics" src="p{i}.png" width="86" height="86">' for i in range(4))
    figs = (
        '<figure class="ltx_table"><img class="ltx_graphics" src="t.png" width="900"></figure>'
        f'<figure class="ltx_figure">{grid}</figure>'  # a teaser grid of small panels: skipped
        '<figure class="ltx_figure"><img class="ltx_graphics" src="2601.00001v1/x1.png" width="640"></figure>'
        '<figure class="ltx_figure"><img class="ltx_graphics" src="https://evil.example/x.png" width="640"></figure>'
    )
    urls = thumbs.figure_urls(page(figures=figs), 'https://arxiv.org/html/2601.00001v1')
    assert urls == ['https://arxiv.org/html/2601.00001v1/x1.png']  # nothing from other hosts
    from PIL import Image

    for made in (thumbs.from_image(png()), thumbs.from_pdf(pdf_bytes())):
        img = Image.open(io.BytesIO(made))
        assert img.format == 'JPEG' and img.width <= thumbs.SIZE[0] and img.height <= thumbs.SIZE[1]


def test_licenses():
    code = thumbs.license_code
    assert code('http://creativecommons.org/licenses/by/4.0/') == 'by/4.0'
    assert code('http://creativecommons.org/licenses/by-nc-nd/4.0/') == 'by-nc-nd/4.0'
    assert code('http://creativecommons.org/publicdomain/zero/1.0/') == 'zero/1.0'
    assert code('http://creativecommons.org/licenses/publicdomain/') == 'publicdomain'
    assert code('http://arxiv.org/licenses/nonexclusive-distrib/1.0/') == 'arxiv'
    assert code(None) == ''
    assert [thumbs.is_open(c) for c in ('by/4.0', 'zero/1.0', 'arxiv', '')] == [True, True, False, False]
    assert thumbs.license_label('by-nc-sa/4.0') == 'CC BY-NC-SA 4.0' and thumbs.license_label('zero/1.0') == 'CC0 1.0'
    page_ = '<div class="abs-license"><a href="http://creativecommons.org/licenses/by-sa/4.0/" title="Rights">'
    assert thumbs.abs_license(page_) == 'by-sa/4.0' and thumbs.abs_license('<html></html>') == ''


def fake_arxiv(monkeypatch, site):
    """arXiv replaced by site {url: body}: None is a 404, an exception is raised"""
    import enrich_daemon

    asked = []

    def get(self, url, max_bytes, timeout=90):
        asked.append(url)
        body = site.get(url)
        if isinstance(body, Exception):
            raise body
        if body is None:
            return None, b''
        # arXiv redirects /html/<id> to the latest version
        final = url + 'v1' if url.startswith('https://arxiv.org/html/') and url.count('/') == 4 else url
        return final, body if isinstance(body, bytes) else body.encode()

    monkeypatch.setattr(enrich_daemon.Fetcher, 'get', get)
    return asked


def run_daemon(monkeypatch):
    import enrich_daemon

    monkeypatch.setattr(sys, 'argv', ['enrich_daemon.py', '--once'])
    enrich_daemon.main()


def test_saved_papers_get_references_and_thumbnails_with_fallbacks(client, corpus, monkeypatch):
    import enrich_daemon

    pids = sorted(corpus)
    with_html, without_html, default_license = pids[:3]
    cited = pids[10:13]
    login(client)
    for p in (with_html, without_html, default_license):
        client.post(f'/add/{p}/cv')
    r = client.get('/ui/list?rank=cited&tags=cv').get_json()
    assert "aren't known yet" in r['notice']  # nothing fetched yet: say so

    with db.get_refs_db() as rdb:  # from the snapshot (import_snapshot.py --titles); without_html is too new
        rdb.put_licenses([(with_html, 'by/4.0'), (default_license, 'arxiv')])
    titles = [corpus[p]['title'] for p in cited]
    fig = f'<figure class="ltx_figure"><img class="ltx_graphics" src="{with_html}v1/x1.png" width="640"></figure>'
    site = {
        f'https://arxiv.org/html/{with_html}': page(*(bibitem(i, t) for i, t in enumerate(titles)), figures=fig),
        f'https://arxiv.org/html/{with_html}v1/x1.png': png(),
        f'https://arxiv.org/pdf/{with_html}': pdf_bytes(),
        # not in the snapshot: the license from the abstract page; no HTML version: the PDF stands in
        f'https://arxiv.org/abs/{without_html}': '<div class="abs-license"><a href="http://creativecommons.org/licenses/by-sa/4.0/">',
        f'https://arxiv.org/html/{without_html}': None,
        f'https://arxiv.org/pdf/{without_html}': pdf_bytes(),
        # arXiv's default license: references only, no figure, no PDF
        f'https://arxiv.org/html/{default_license}': page(
            bibitem(0, titles[2]), figures=fig.replace(with_html, default_license)
        ),
    }
    asked = fake_arxiv(monkeypatch, site)
    pdf_refs = '\n'.join(
        f'[{i}] Some One. {t}. In Venue, 2021.' for i, t in enumerate([titles[0], 'x y z', 'u v w'], 1)
    )
    monkeypatch.setattr(enrich_daemon.thumbs, 'pdf_text', lambda data: 'References\n' + pdf_refs)
    run_daemon(monkeypatch)
    assert sorted(asked) == sorted(site)  # each page once, and nothing else
    with db.get_refs_db() as rdb:
        done = {p: s[0] for p, s in rdb.fetched().items()}
        c = rdb.counts()
    assert done == {with_html: 'ok', without_html: 'ok', default_license: 'ok'}
    assert (c['html'], c['pdf'], c['figure'], c['page']) == (2, 1, 1, 2)
    asked.clear()
    run_daemon(monkeypatch)
    assert asked == []  # done is done

    got = client.get('/ui/list?rank=cited&tags=cv').get_json()
    assert [(p['id'], p['weight']) for p in got['papers']][:2] == [(cited[0], 2), (cited[2], 2)]
    assert {p['id'] for p in got['papers']} == set(cited)
    assert 'From the references of 3 of the 3 papers' in got['notice']
    assert client.get('/ui/list?rank=saved&tags=cv').get_json()['n_cited'] == 3

    # cards show the figure, or the first page where there is no figure, with the license
    saved = {p['id']: p for p in client.get('/ui/list?rank=saved&tags=cv').get_json()['papers']}
    assert saved[with_html]['thumb_url'] == f'/thumb/figure/{with_html}'
    assert saved[with_html]['thumb_license'] == 'CC BY 4.0'
    assert saved[without_html]['thumb_url'] == f'/thumb/page/{without_html}'
    assert saved[without_html]['thumb_license'] == 'CC BY-SA 4.0'
    assert saved[default_license]['thumb_url'] == ''
    r = client.get(saved[with_html]['thumb_url'])
    assert r.status_code == 200 and r.mimetype == 'image/jpeg' and r.data[:2] == b'\xff\xd8'
    assert client.get('/thumb/figure/..%2F..%2Fusers.sqlite').status_code == 404
    # clicking a card's image opens the big one: a readable page
    from PIL import Image

    big = client.get(saved[without_html]['thumb_url'] + '?size=big')
    assert big.status_code == 200 and Image.open(io.BytesIO(big.data)).width > thumbs.SIZE[0]
    card = client.get(saved[without_html]['thumb_url'])
    assert Image.open(io.BytesIO(card.data)).width <= thumbs.SIZE[0]
    os.remove(db._thumb_file(with_html, 'figure', big=True))  # made before there were big ones
    assert client.get(saved[with_html]['thumb_url'] + '?size=big').data == r.data
    run_daemon(monkeypatch)  # ...and made again, once, now with a big one
    assert os.path.isfile(db._thumb_file(with_html, 'figure', big=True))
    asked.clear()
    run_daemon(monkeypatch)
    assert asked == []
    # an image made under a license that doesn't allow showing it is never served
    db.save_thumb(default_license, 'page', thumbs.from_pdf(pdf_bytes()))
    assert client.get(f'/thumb/page/{default_license}').status_code == 404


def test_failures_are_retried_a_day_later_at_most_three_times(client, corpus, monkeypatch):
    import enrich_daemon

    pid = sorted(corpus)[0]
    login(client)
    client.post(f'/add/{pid}/cv')
    fake_arxiv(monkeypatch, {f'https://arxiv.org/html/{pid}': urllib.error.URLError('timed out')})
    run_daemon(monkeypatch)
    with db.get_refs_db() as rdb, db.get_papers_db() as pdb:
        assert rdb.fetched()[pid][0] == 'error'
        assert enrich_daemon.queue(pdb, rdb) == []  # not right away
        rdb.con.execute('UPDATE fetched SET t = 0')
        rdb.con.commit()
        assert enrich_daemon.queue(pdb, rdb) == [pid]  # a day later
        rdb.con.execute('UPDATE fetched SET tries = 3')
        rdb.con.commit()
        assert enrich_daemon.queue(pdb, rdb) == []  # three times is enough


def test_references_matched_later(corpus):
    import enrich_daemon

    with db.get_papers_db() as pdb, db.get_refs_db() as rdb:
        rdb.put_refs(
            '2601.99999', 'ok', [(0, None, 'Some Physics Paper Title', None, '[1] X. Some Physics Paper Title.')]
        )
        m = refs.Matcher(pdb, rdb)
        assert enrich_daemon.rematch(rdb, m) == 0
        rdb.put_titles([(refs.title_hash('Some physics paper title'), '1901.00002')])  # --titles ran since
        assert enrich_daemon.rematch(rdb, m) == 1
        assert rdb.cited_by(['2601.99999'])[0] == {'1901.00002': {'2601.99999'}}


def test_a_refs_db_from_before_the_thumbnails_is_migrated(tmp_path):
    """the server ran refs_daemon.py's schema (statuses ok/missing, no refs_from/license)"""
    import sqlite3

    path = str(tmp_path / 'refs.sqlite')
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE refs (citing TEXT NOT NULL, pos INTEGER NOT NULL, cited TEXT, title TEXT NOT NULL, doi TEXT,"
        " raw TEXT NOT NULL, PRIMARY KEY (citing, pos));"
        "CREATE TABLE fetched (pid TEXT PRIMARY KEY, status TEXT NOT NULL, t REAL NOT NULL, tries INTEGER NOT NULL,"
        " n INTEGER NOT NULL);"
        "CREATE TABLE titles (h INTEGER PRIMARY KEY, id TEXT NOT NULL);"
        "INSERT INTO refs VALUES ('2601.00001', 0, '1706.03762', 'Attention is all you need', NULL, 'x');"
        "INSERT INTO fetched VALUES ('2601.00001', 'ok', 1, 1, 1), ('2601.00002', 'missing', 1, 1, 0);"
        "INSERT INTO titles VALUES (42, '1706.03762');"
    )
    con.commit()
    con.close()
    with db.get_refs_db(path) as rdb:
        assert rdb.fetched() == {}  # processed again: now with thumbnails and the PDF fallback
        assert rdb.lookup_title(42) == '1706.03762' and rdb.cited_by(['2601.00001'])[0]  # kept
        rdb.put_refs('2601.00001', 'ok', [(0, '1706.03762', 't', None, 'r')], 'html', True, False, 'by/4.0')
        rdb.put_licenses([('2601.00001', 'by/4.0')])
        assert rdb.thumb_license('2601.00001') == 'by/4.0'


def test_the_citation_graph_and_asking_for_papers(client, corpus, monkeypatch):
    import enrich_daemon
    import serve

    a, b, c, d = sorted(corpus)[:4]
    with db.get_refs_db() as rdb:  # a cites b and c; b cites c
        rdb.put_refs(a, 'ok', [(1, b, 'B', None, 'B'), (2, c, 'C', None, 'C'), (3, None, 'X', None, 'X')], 'html')
        rdb.put_refs(b, 'ok', [(1, c, 'C', None, 'C')], 'html')
    g = client.get(f'/ui/graph?pid={b}').get_json()
    assert {n['id']: n['state'] for n in g['nodes']} == {b: 'analyzed', c: 'new', a: 'analyzed'}
    assert sorted(map(tuple, g['edges'])) == sorted([(a, b), (a, c), (b, c)])  # the link between neighbours too
    assert g['n_refs'] == 1 and g['n_citing'] == 1
    assert client.get('/ui/graph?pid=../x').status_code == 400

    # asking for a paper's references: logged in, and only where the server reads references at all
    assert client.post('/graph/analyze', data={'pid': c}).status_code == 403
    login(client)
    monkeypatch.setattr(serve, 'ENRICH_ON', False)
    assert client.post('/graph/analyze', data={'pid': c}).status_code == 400
    monkeypatch.setattr(serve, 'ENRICH_ON', True)
    assert client.post('/graph/analyze', data={'pid': c}).get_json() == {'state': 'queued'}
    assert client.post('/graph/analyze', data={'pid': a}).get_json() == {'state': 'analyzed'}
    assert next(n for n in client.get(f'/ui/graph?pid={b}').get_json()['nodes'] if n['id'] == c)['state'] == 'queued'
    # the daemon takes it before everything else, and forgets the request once it is done
    client.post(f'/add/{d}/cv')
    with db.get_refs_db() as rdb, db.get_papers_db() as pdb:
        assert enrich_daemon.queue(pdb, rdb)[:2] == [c, d]
        rdb.put_refs(c, 'ok', [], 'html')
        assert enrich_daemon.requested_due(pdb, rdb) == [] and rdb.requested() == []


def test_a_tags_citation_graph(client, corpus, monkeypatch):
    a, b, c, d, e, f, x = sorted(corpus)[:7]
    with db.get_refs_db() as rdb:  # a and b are saved; both cite c, only a cites d; e cites a and b
        rdb.put_refs(a, 'ok', [(1, c, 'C', None, 'C'), (2, d, 'D', None, 'D'), (3, b, 'B', None, 'B')], 'html')
        rdb.put_refs(b, 'ok', [(1, c, 'C', None, 'C')], 'html')
        rdb.put_refs(e, 'ok', [(1, a, 'A', None, 'A'), (2, b, 'B', None, 'B')], 'html')
        rdb.put_refs(f, 'ok', [(1, x, 'X', None, 'X')], 'html')
        assert sorted(rdb.links_of([a, b])) == sorted([(a, c), (a, d), (a, b), (b, c), (e, a), (e, b)])
    assert client.get('/ui/graph?tag=cv').status_code == 404  # nobody's tag
    login(client)
    client.post(f'/add/{a}/cv')
    client.post(f'/add/{b}/cv')
    r = client.get('/ui/graph?tag=cv').get_json()
    # a tag of a few papers: everything linked to one of them, else only what links to several
    assert {n['id']: n['intag'] for n in r['nodes']} == {a: True, b: True, c: False, d: False, e: False}
    assert r['pid'] == '' and r['n_tag'] == 2 and (a, b) in map(tuple, r['edges'])
    import serve

    monkeypatch.setattr(serve, 'TAG_GRAPH_FEW', 1)
    assert {n['id'] for n in client.get('/ui/graph?tag=cv').get_json()['nodes']} == {a, b, c, e}
    # a paper spread out on the tag's graph keeps saying which papers are the tag's
    r = client.get(f'/ui/graph?pid={c}&tag=cv').get_json()
    assert {n['id']: n['intag'] for n in r['nodes']}[a] is True
    assert client.get('/ui/graph?tag=nope').status_code == 404
    assert client.get('/ui/graph?tag=cv&pid=../x').status_code == 400
    # a link sent to someone else names the owner: shown if the profile is public, else said why not
    client.post('/logout')
    r = client.get('/ui/graph?tag=cv')
    assert r.status_code == 404 and 'Log in' in r.get_json()['error']
    r = client.get('/ui/graph?tag=cv&u=alice')
    assert r.status_code == 404 and "isn't public" in r.get_json()['error']
    db.set_public('alice', True)
    r = client.get('/ui/graph?tag=cv&u=alice').get_json()
    assert {n['id'] for n in r['nodes'] if n['intag']} == {a, b}


def test_papers_whose_list_an_older_parser_missed_may_be_read_again(client, corpus, monkeypatch):
    import enrich_daemon
    import serve

    a, b = sorted(corpus)[:2]
    monkeypatch.setattr(serve, 'ENRICH_ON', True)
    since = refs.PDF_AUTHOR_YEAR_SINCE

    def read(rdb, pid, t):  # read at time t, no list found
        rdb.put_refs(pid, 'ok', [], '')
        rdb.con.execute('UPDATE fetched SET t = ? WHERE pid = ?', (t, pid))
        rdb.con.commit()

    with db.get_refs_db() as rdb:
        read(rdb, a, since - 1)  # by the older parser
        read(rdb, b, since + 1)  # by the current one
    states = {n['id']: n['state'] for n in client.get(f'/ui/graph?pid={a}').get_json()['nodes']}
    assert states[a] == 'new'
    login(client)
    assert client.post('/graph/analyze', data={'pid': a}).get_json() == {'state': 'queued'}
    assert client.post('/graph/analyze', data={'pid': b}).get_json() == {'state': 'analyzed'}
    with db.get_refs_db() as rdb, db.get_papers_db() as pdb:
        assert enrich_daemon.requested_due(pdb, rdb) == [a]
        read(rdb, a, since + 2)  # read again, still nothing: done for good
        assert enrich_daemon.requested_due(pdb, rdb) == [] and not refs.may_reread(rdb.status_of([a])[a])


def test_a_refs_db_without_the_requests_table_gets_it(tmp_path):
    import sqlite3

    path = str(tmp_path / 'refs.sqlite')
    con = sqlite3.connect(path)
    con.executescript(db.REFS_SCHEMA.split('CREATE TABLE IF NOT EXISTS requested')[0])
    con.close()
    with db.get_refs_db(path) as rdb:
        rdb.request('2601.00001')
        assert rdb.requested() == ['2601.00001'] and rdb.status_of(['2601.00001']) == {}


def test_graph_topics_and_alike_papers(monkeypatch):
    import numpy as np

    import serve

    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    pids = [f'2601.{i:05d}' for i in range(50)]
    features = {'x_emb': x, 'pids': pids, 'ptoi': {p: i for i, p in enumerate(pids)}, '_version': 'test'}
    monkeypatch.setattr(serve, 'neighbours', lambda pid: (pids[1:10], pids[10:12], 9))
    # the papers nearest in content that aren't linked already, best first
    near = serve.ghosts(features, pids[0], set(pids[:12]))
    sims = x @ x[0]
    assert [p for p, _ in near] == [pids[i] for i in np.argsort(-sims) if i >= 12][: serve.GHOSTS]
    # every paper with an embedding gets a height on the root's topic axis, the same on every call
    nodes = [{'id': p} for p in pids[:12]] + [{'id': '2601.99999'}]
    serve.add_topics(features, nodes, serve.topic_axis(features, pids[0]))
    assert all(-3 <= n['topic'] <= 3 for n in nodes[:12]) and 'topic' not in nodes[-1]
    assert serve.topic_axis(features, pids[0]) is serve.topic_axis(features, pids[0])


def test_the_alike_papers_of_any_paper_on_the_graph(client, corpus, monkeypatch):
    import serve

    a, b, c = sorted(corpus)[:3]
    with db.get_refs_db() as rdb:
        rdb.put_refs(a, 'ok', [(1, b, 'B', None, 'B')], 'html')
    seen = {}

    def fake(features, pid, skip):
        seen[pid] = skip
        return [(c, 0.9)]

    monkeypatch.setattr(serve, 'ghosts', fake)
    monkeypatch.setattr(serve, 'topic_axis', lambda features, root: None)
    monkeypatch.setattr(serve, 'add_topics', lambda features, nodes, axis: None)
    r = client.get(f'/ui/graph/alike?pid={b}&root={a}').get_json()
    # the paper's own citations are left out: alike, but not linked
    assert seen[b] == {a, b} and [(n['id'], n['similarity']) for n in r['ghosts']] == [(c, 0.9)]
    assert client.get('/ui/graph/alike?pid=../x').status_code == 400


def test_papers_from_other_sources_are_found_in_references_and_read_from_their_own_site(client, corpus, monkeypatch):
    """an ACL Anthology paper: a reference's link keeps its id, a click on the graph fetches it from
    the Anthology (never from arXiv), and the daemon reads its PDF there, under the Anthology's license"""
    import contextlib

    import pytest

    import enrich_daemon
    import serve
    from aslite import sources

    acl = '2024.acl-long.12'
    a, b = sorted(corpus)[:2]
    with db.get_papers_db() as pdb, db.get_refs_db() as rdb:
        m = refs.Matcher(pdb, rdb)
        ref = {'title': 'A paper only the Anthology has', 'links': [f'https://aclanthology.org/{acl}'], 'raw': 'x'}
        assert m.match(ref) == (acl, 'id')
        raw = 'A. Author. 2020. Words. In Proc. of ACL. https://doi.org/10.18653/v1/2020.acl-main.1'
        assert m.match({'raw': raw, 'links': [], 'blocks': []}) == ('2020.acl-main.1', 'id')
        ref = {'title': 'Nowhere on arXiv', 'raw': 'y', 'links': ['https://proceedings.mlr.press/v202/aamand23a.html']}
        assert m.match(ref) == ('pmlr:v202.aamand23a', 'id')
        rdb.put_refs(a, 'ok', [(1, acl, 'A paper only the Anthology has', None, 'x'), (2, b, 'B', None, 'B')], 'html')
    node = next(n for n in client.get(f'/ui/graph?pid={a}').get_json()['nodes'] if n['id'] == acl)
    assert (node['here'], node['state'], node['year']) == (False, 'new', '2024')
    assert node['title'] == 'A paper only the Anthology has' and node['url'] == f'https://aclanthology.org/{acl}/'

    paper = dict(corpus[b], _id=acl, _idv=acl + 'v1', title='A paper only the Anthology has')
    asked = []
    monkeypatch.setattr(sources.ACL, 'fetch', lambda ids: asked.append(ids) or {acl: paper})
    monkeypatch.setattr(sources.ACL, 'slot', lambda: contextlib.nullcontext())
    monkeypatch.setattr(sources.ARXIV, 'fetch', lambda ids: pytest.fail(f'asked arXiv for {ids}'))
    monkeypatch.setattr(serve, 'ENRICH_ON', True)
    login(client)
    assert client.post('/graph/analyze', data={'pid': acl}).get_json() == {'state': 'queued'}
    assert asked == [[acl]]

    pdf_refs = '\n'.join(f'[{i}] Some One. {corpus[b]["title"]}. In Venue, 2021.' for i in (1, 2, 3))
    monkeypatch.setattr(enrich_daemon.thumbs, 'pdf_text', lambda data: 'References\n' + pdf_refs)
    monkeypatch.setattr(sources.ACL, 'allowed', lambda url: True)  # its robots.txt, read from the real site before
    site = fake_arxiv(monkeypatch, {f'https://aclanthology.org/{acl}.pdf': pdf_bytes()})
    run_daemon(monkeypatch)
    assert site == [f'https://aclanthology.org/{acl}.pdf']  # no html, no abstract page: the Anthology has neither
    with db.get_refs_db() as rdb:
        status, src, rows = rdb.references_of(acl)
        assert (status, src, rows[0][1], rdb.thumb_license(acl)) == ('ok', 'pdf', b, 'by/4.0')
    assert client.get(f'/thumb/page/{acl}').status_code == 200


def test_daemon_never_stalls_on_graph_requests_and_pdfs(client, corpus, monkeypatch):
    """a graph request with an offline PDF waiting, or more graph requests than a batch holds, once
    stopped every batch before its first paper: the daemon spun without doing anything"""
    import enrich_daemon

    pids = sorted(corpus)
    requested = pids[:12]  # more than one batch of 10
    pdfs = ['pdf-wanted']
    done, pdfs_fetched = [], []
    monkeypatch.setattr(
        enrich_daemon, 'requested_due', lambda pdb, rdb, now=None: [p for p in requested if p not in done]
    )
    monkeypatch.setattr(enrich_daemon, 'queue', lambda pdb, rdb, now=None: [p for p in requested if p not in done])
    monkeypatch.setattr(enrich_daemon.db, 'pdfs_wanted', lambda now=None: list(pdfs))

    def fetch_pdfs(fetch, limit=5):
        pdfs_fetched.extend(pdfs)
        n = len(pdfs)
        pdfs.clear()
        return n

    monkeypatch.setattr(enrich_daemon, 'fetch_pdfs', fetch_pdfs)
    monkeypatch.setattr(enrich_daemon, 'paper_license', lambda pid, fetch, rdb: '')
    turns = []

    def process(pid, fetch, matcher, license):
        assert not pdfs_fetched  # graph requests first
        done.append(pid)
        return [], '', False, False, ''

    monkeypatch.setattr(enrich_daemon, 'process', process)
    orig_queue = enrich_daemon.queue

    def counted_queue(pdb, rdb, now=None):
        turns.append(1)
        assert len(turns) < 50, 'the daemon spins without progress'
        return orig_queue(pdb, rdb, now)

    monkeypatch.setattr(enrich_daemon, 'queue', counted_queue)
    run_daemon(monkeypatch)
    assert done == requested and pdfs_fetched == ['pdf-wanted']
