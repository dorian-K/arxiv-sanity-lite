"""
Where papers come from. arXiv is the site's source: arxiv_daemon.py, the bulk importers and the
snapshot fill papers.sqlite from it. Other sources (the ACL Anthology, PMLR, JMLR, the CVF's open
access proceedings, NeurIPS's proceedings, the ISCA Archive, OpenReview) only ever add single papers someone asks
for: a user's /import, the graph's open box, a cited paper clicked on the graph. We never crawl them. (OpenReview
is the one a regular fetch of new submissions may come to some day: its API client, OpenReview.api and .paper,
is what such a job would call. It isn't written, and starting it is the user's decision, see CLAUDE.md.)

Everything that depends on where a paper lives goes through the Source of its id: what its ids
look like, finding one in a link, its pages (abstract, pdf, html), its year, fetching its metadata
(one request per `batch` ids, inside the source's own slot), and its license. Code elsewhere never
builds a url of a paper site itself. Ids of different sources can't be confused: arXiv's are
2401.12345 (or cs/0701001, which we can't store), the Anthology's 2026.emnlp-main.2349 or P19-1001,
the others' start with their name (pmlr:v202.aamand23a). Ids never contain a '/', since they go
into paths (/add/<pid>/<tag>).

The proceedings sites all put the citation_* meta tags (Google Scholar's) on a paper's page, so
one parser (CitationPage) reads them all; a new site of that kind is a small subclass.
"""

import calendar
import contextlib
import html as htmllib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from html.parser import HTMLParser

from aslite import arxiv

USER_AGENT = 'arxiv-resanity (self-hosted; single papers on user request)'


class Source:
    name = ''  # short, stable
    label = ''  # for people: 'arXiv'
    venue_note = ''  # where a paper's venue comes from, shown next to it
    venues = ''  # what people know it for, after its name where the sites are listed for people (sites_text)
    host = ''  # the site its pages are on: requests to it share one slot
    pause = 3.5  # seconds between metadata requests across all processes
    batch = 1  # ids per metadata request
    id_re = re.compile(r'(?!)')  # a stored id, whole

    def owns(self, pid):
        return bool(self.id_re.fullmatch(pid or ''))

    def find_link(self, text):
        """the id in a link to one of its pages (or a DOI of its own) anywhere in text, or None"""
        return None

    def find(self, text):
        """the id in a link, or a bare id, or None"""
        pid = self.find_link(text)
        return pid or (text.strip() if self.owns(text.strip()) else None)

    def abs_url(self, pid):
        raise NotImplementedError

    def pdf_url(self, pid):
        raise NotImplementedError

    def html_url(self, pid):
        """its full text as html (arXiv's LaTeXML), None if the source has none"""
        return None

    def year(self, pid):
        """the year its id says, or None"""
        return None

    def fetch(self, pids):
        """{pid: paper dict} for up to `batch` ids, one request; unknown ids are left out. raises on network errors"""
        raise NotImplementedError

    def license(self, pid):
        """its license code (aslite/thumbs.py; '' = none that allows a thumbnail), or None if only its abstract page says"""
        return ''

    def unavailable(self):
        """why this server can't fetch this source's papers ('' if it can): shown to whoever asks for one"""
        return ''

    def download_url(self, pid):
        """where the server downloads the PDF from (the enrich daemon); people get pdf_url"""
        return self.pdf_url(pid)

    def headers(self, url):
        """extra request headers for a url on this source's site (an API token)"""
        return {}

    def slot(self):
        """the turn to send one request to this source (db.host_slot)"""
        from aslite import db  # db links papers through this module

        return db.host_slot(self.name, self.pause)


class ArXiv(Source):
    name, label, host, batch = 'arxiv', 'arXiv', 'arxiv.org', 100
    venue_note = 'from arXiv metadata, unverified'
    id_re = re.compile(r'\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7}')

    def find(self, text):
        return arxiv.find_arxiv_id(text)

    def abs_url(self, pid):
        return f'https://arxiv.org/abs/{pid}'

    def pdf_url(self, pid):
        return f'https://arxiv.org/pdf/{pid}'

    def html_url(self, pid):
        return f'https://arxiv.org/html/{pid}'

    def year(self, pid):
        m = re.match(r'(\d\d)\d\d\.', pid) or re.search(r'/(\d\d)', pid)
        return ((2000 if int(m.group(1)) < 90 else 1900) + int(m.group(1))) if m else None

    def fetch(self, pids):
        return arxiv.fetch_papers_by_id(pids)

    def by_title(self, title, same=None):
        """the arXiv paper with this title for which same(paper) holds (a search of the API), or None"""
        return arxiv.search_title(title, same)

    def license(self, pid):
        return None  # the snapshot's table, else the abstract page (enrich_daemon.paper_license)

    def slot(self):
        from aslite import db

        return db.arxiv_slot()


class _CitationMeta(HTMLParser):
    """a paper page's citation_* meta tags, the text of its abstract (the first element whose id or
    class matches `abstract_re`) and of the element with id `cite_id` (the Anthology's informal citation)"""

    def __init__(self, abstract_re, cite_id=None):
        super().__init__()
        self.meta, self.abstract, self.cite = {}, [], []
        self.abstract_re, self.cite_id = abstract_re, cite_id
        self._in, self._depth, self._seen_abstract = None, 0, False

    def handle_starttag(self, tag, attrs):
        a = {k: v or '' for k, v in attrs}
        if tag == 'meta' and a.get('name', '').startswith('citation_'):
            self.meta.setdefault(a['name'], []).append(a.get('content', ''))
        if tag in ('meta', 'br', 'img', 'input', 'link', 'hr'):
            return  # void elements: no end tag to count
        if self._in:
            self._depth += 1
        elif not self._seen_abstract and self.abstract_re.search(a.get('id', '') + ' ' + a.get('class', '')):
            self._in, self._depth, self._seen_abstract = 'abstract', 1, True
        elif self.cite_id and a.get('id') == self.cite_id:
            self._in, self._depth = 'cite', 1

    def handle_endtag(self, tag):
        if self._in and tag not in ('meta', 'br', 'img', 'input', 'link', 'hr'):
            self._depth -= 1
            if self._depth == 0:
                self._in = None

    def handle_data(self, data):
        if self._in == 'abstract':
            self.abstract.append(data)
        elif self._in == 'cite':
            self.cite.append(data)


# full venue names in citation_conference_title / citation_journal_title, and what people call them
VENUE_SHORT = [
    ('Empirical Methods in Natural Language Processing', 'EMNLP'),
    ('International Conference on Machine Learning', 'ICML'),
    ('Neural Information Processing Systems', 'NeurIPS'),
    ('Computer Vision and Pattern Recognition', 'CVPR'),
    ('International Conference on Computer Vision', 'ICCV'),
    ('Winter Conference on Applications of Computer Vision', 'WACV'),
    ('Artificial Intelligence and Statistics', 'AISTATS'),
    ('Conference on Learning Theory', 'COLT'),
    ('Uncertainty in Artificial Intelligence', 'UAI'),
    ('Conference on Robot Learning', 'CoRL'),
    ('Learning for Dynamics and Control', 'L4DC'),
    ('Algorithmic Learning Theory', 'ALT'),
    ('Journal of Machine Learning Research', 'JMLR'),
    ('Interspeech', 'Interspeech'),
]


def short_venue(full, year):
    """'ICML 2023' for 'Proceedings of the 40th International Conference on Machine Learning', else the full name"""
    short = next((s for name, s in VENUE_SHORT if name.lower() in full.lower()), '')
    if short and 'workshop' not in full.lower():
        return f'{short} {year}' if year else short
    return full


class CitationPage(Source):
    """a site whose paper pages carry citation_* meta tags: one request to the page per paper"""

    category = 'cs.LG'  # stored as the paper's category, so filters and the about page make sense of it
    abstract_re = re.compile(r'abstract', re.I)  # the id or class of the element holding the abstract

    ROBOTS_TTL = 24 * 3600  # how long a site's robots.txt is trusted, per process

    def allowed(self, url):
        """whether the site's robots.txt lets us fetch url (the ISCA Archive disallows its newest
        Interspeech, for one). Read once a day per process; unreadable (a network error) means no"""
        robots = getattr(self, '_robots', None)
        if robots is None or time.time() - robots[0] > self.ROBOTS_TTL:
            rp = urllib.robotparser.RobotFileParser()
            origin = re.match(r'https?://[^/]+', url).group(0)
            req = urllib.request.Request(origin + '/robots.txt', headers={'User-Agent': USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    rp.parse(r.read(500_000).decode('utf-8', 'replace').splitlines())
            except urllib.error.HTTPError as e:
                if e.code not in (404, 410):  # no robots.txt: everything is allowed
                    raise
                rp.parse([])
            robots = self._robots = (time.time(), rp)
        return robots[1].can_fetch(USER_AGENT, url)

    def fetch(self, pids):
        out = {}
        for pid in pids:
            if not self.allowed(self.abs_url(pid)):
                continue  # left out like an unknown id
            req = urllib.request.Request(self.abs_url(pid), headers={'User-Agent': USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    page = r.read(5_000_000).decode('utf-8', 'replace')
            except urllib.error.HTTPError as e:
                if e.code in (404, 410):
                    continue
                raise
            paper = self.parse(pid, page)
            if paper:
                out[pid] = paper
        return out

    def venue(self, meta, cite, year):
        full = (meta('citation_conference_title') or meta('citation_journal_title') or [''])[0]
        return short_venue(full, year)

    def parse(self, pid, page, cite_id=None):
        """the paper dict of its page (shaped like arXiv's, see db._paper_to_row), or None if it isn't one"""
        p = _CitationMeta(self.abstract_re, cite_id)
        p.feed(page)
        meta = lambda k: [' '.join(htmllib.unescape(v).split()) for v in p.meta.get(k, [])]
        title = (meta('citation_title') or [''])[0]
        if not title:
            return None
        abstract = ' '.join(''.join(p.abstract).split())
        abstract = re.sub(r'^Abstract:?\s*', '', abstract)
        m = re.match(r'(\d{4})(?:[/-](\d{1,2}))?(?:[/-](\d{1,2}))?', (meta('citation_publication_date') or [''])[0])
        year = int(m.group(1)) if m else self.year(pid) or 1970
        month = min(max(int(m.group(2)), 1), 12) if m and m.group(2) else 1
        day = min(max(int(m.group(3)), 1), 28) if m and m.group(3) else 1
        when = datetime(year, month, day, tzinfo=timezone.utc)
        # "Kirillov, Alexander" (CVF, NeurIPS) reads "Alexander Kirillov" everywhere else
        authors = [re.sub(r'^([^,]+), ([^,]+)$', r'\2 \1', a) for a in meta('citation_author')]
        return {
            '_id': pid,
            '_idv': f'{pid}v1',
            '_version': 1,
            '_time': calendar.timegm(when.utctimetuple()),
            '_time_str': when.strftime('%b %d %Y'),
            'published': when.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'title': title,
            'summary': abstract,
            'authors': [{'name': a} for a in authors],
            'tags': [{'term': self.category}],
            'arxiv_comment': '',
            'arxiv_journal_ref': self.venue(meta, ' '.join(''.join(p.cite).split()), year),  # what venue() shows
        }


# Anthology ids: 2026.emnlp-main.2349 (since 2020: year, volume, paper) or P19-1001 (before)
ACL_ID = r'\d{4}\.[a-z][a-z\d]*(?:-[a-z\d]+)*\.\d+|[A-Z]\d{2}-\d{4}'
# in a link to the Anthology (also the old aclweb.org ones) or an ACL DOI (10.18653/v1/<id>)
ACL_IN = re.compile(
    rf'(?:aclanthology\.org/|aclweb\.org/anthology/(?:[A-Z]/[A-Z]\d\d/)?|10\.18653/(?:v1/)?)({ACL_ID})(?:v\d+)?(?![\w-])',
    re.I,
)


class Acl(CitationPage):
    name, label, host, pause, category = 'acl', 'the ACL Anthology', 'aclanthology.org', 5, 'cs.CL'
    venues = 'ACL, EMNLP, NAACL, ...; also ACL DOIs and ids like 2024.acl-long.12'
    venue_note = 'from the ACL Anthology'
    id_re = re.compile(ACL_ID)
    abstract_re = re.compile(r'\bacl-abstract\b')  # not the corrections form's "Correct abstract if needed"

    def find_link(self, text):
        m = ACL_IN.search(text or '')
        return self.norm(m.group(1)) if m else None

    def find(self, text):
        bare = re.sub(r'(?:v\d+)?(?:\.pdf)?/?$', '', text.strip())
        return self.find_link(text) or (self.norm(bare) if re.fullmatch(ACL_ID, bare, re.I) else None)

    @staticmethod
    def norm(pid):
        return pid.upper() if re.fullmatch(r'[A-Z]\d{2}-\d{4}', pid, re.I) else pid.lower()

    def abs_url(self, pid):
        return f'https://aclanthology.org/{pid}/'

    def pdf_url(self, pid):
        return f'https://aclanthology.org/{pid}.pdf'

    def year(self, pid):
        if pid[:4].isdigit():
            return int(pid[:4])
        yy = int(pid[1:3])
        return (2000 if yy < 60 else 1900) + yy

    def parse(self, pid, page, cite_id='citeRichText'):
        return super().parse(pid, page, cite_id)

    def venue(self, meta, cite, year):
        # "(Kuan et al., EMNLP 2026)": the venue as people cite it, else the volume's full name
        last = re.findall(r'\(([^()]*)\)', cite)
        if last and ', ' in last[-1]:
            return last[-1].rsplit(', ', 1)[-1]
        return (meta('citation_conference_title') or meta('citation_journal_title') or [''])[0]

    def license(self, pid):
        # the Anthology's terms: CC BY 4.0 from 2016 on, CC BY-NC-SA 3.0 before
        return 'by/4.0' if (self.year(pid) or 0) >= 2016 else 'by-nc-sa/3.0'


class Pmlr(CitationPage):
    """Proceedings of Machine Learning Research: ICML, AISTATS, COLT, CoRL, ... (pmlr:v202.aamand23a)"""

    name, label, host = 'pmlr', 'PMLR', 'proceedings.mlr.press'
    venues = 'ICML, AISTATS, COLT, CoRL, ...'
    venue_note = 'from PMLR'
    id_re = re.compile(r'pmlr:v\d+\.[a-z\d-]+')

    def find_link(self, text):
        m = re.search(
            r'(?:proceedings\.mlr\.press|jmlr\.org/proceedings/papers)/(v\d+)/([a-z\d-]+?)(?:\.html|\.pdf|/\2\.pdf)',
            text or '',
        )
        return f'pmlr:{m.group(1)}.{m.group(2)}' if m else None

    def _parts(self, pid):
        return pid[len('pmlr:') :].split('.', 1)

    def abs_url(self, pid):
        v, key = self._parts(pid)
        return f'https://proceedings.mlr.press/{v}/{key}.html'

    def pdf_url(self, pid):
        v, key = self._parts(pid)
        return f'https://proceedings.mlr.press/{v}/{key}/{key}.pdf'

    def year(self, pid):
        m = re.search(r'(\d\d)[a-z]*$', self._parts(pid)[1])  # aamand23a: 2023
        return 2000 + int(m.group(1)) if m else None


class Jmlr(CitationPage):
    """the Journal of Machine Learning Research (jmlr:v24.18-080)"""

    name, label, host = 'jmlr', 'JMLR', 'jmlr.org'
    venue_note = 'from JMLR'
    id_re = re.compile(r'jmlr:v\d+\.[\w-]+')

    def find_link(self, text):
        m = re.search(r'jmlr\.org/papers/(?:v|volume)(\d+)/([\w-]+?)(?:\.html|\.pdf|/|$|\s)', text or '')
        return f'jmlr:v{m.group(1)}.{m.group(2)}' if m else None

    def _parts(self, pid):
        v, key = pid[len('jmlr:v') :].split('.', 1)
        return v, key

    def abs_url(self, pid):
        v, key = self._parts(pid)
        return f'https://jmlr.org/papers/v{v}/{key}.html'

    def pdf_url(self, pid):
        v, key = self._parts(pid)
        return f'https://jmlr.org/papers/volume{v}/{key}/{key}.pdf'

    def year(self, pid):
        return 1999 + int(self._parts(pid)[0])  # volume 1 is 2000


class Cvf(CitationPage):
    """the CVF's open access proceedings: CVPR, ICCV, WACV and their workshops
    (cvf:ICCV2023.Kirillov_Segment_Anything_ICCV_2023_paper; the folder's '/' as '~' for workshops)"""

    name, label, host, category = 'cvf', 'CVF Open Access', 'openaccess.thecvf.com', 'cs.CV'
    venues = 'CVPR, ICCV, WACV'
    venue_note = 'from CVF Open Access'
    id_re = re.compile(r'cvf:[\w~-]+\.[\w-]+_paper')

    def find_link(self, text):
        m = re.search(
            r'openaccess\.thecvf\.com/(content/[\w/-]+?|content_\w+)/(?:html|papers)/([\w-]+_paper)\.(?:html|pdf)',
            text or '',
        )
        if not m:
            return None
        folder = m.group(1)[len('content/') :] if m.group(1).startswith('content/') else m.group(1)
        return f'cvf:{folder.replace("/", "~")}.{m.group(2)}'

    def _parts(self, pid):
        folder, name = pid[len('cvf:') :].split('.', 1)
        folder = folder.replace('~', '/')
        return (folder if folder.startswith('content_') else 'content/' + folder), name

    def abs_url(self, pid):
        folder, name = self._parts(pid)
        return f'https://openaccess.thecvf.com/{folder}/html/{name}.html'

    def pdf_url(self, pid):
        folder, name = self._parts(pid)
        return f'https://openaccess.thecvf.com/{folder}/papers/{name}.pdf'

    def year(self, pid):
        m = re.search(r'_(\d{4})_paper$', pid)
        return int(m.group(1)) if m else None


class NeurIps(CitationPage):
    """NeurIPS's proceedings (neurips:2017.3f5ee243547dee91fbd053c1c4a845aa, since 2022 with the track:
    neurips:2023.<hash>-Conference), the part after -Abstract/-Paper in its file names"""

    name, label, host = 'neurips', 'NeurIPS Proceedings', 'proceedings.neurips.cc'
    venue_note = 'from the NeurIPS proceedings'
    id_re = re.compile(r'neurips:\d{4}\.[0-9a-f]{32}(?:-\w+)?')

    def find_link(self, text):
        m = re.search(
            r'(?:proceedings\.neurips\.cc|papers\.nips\.cc)/paper(?:_files/paper)?/(\d{4})/(?:hash|file)/'
            r'([0-9a-f]{32})-(?:Abstract|Paper)(-\w+?)?\.(?:html|pdf)',
            text or '',
        )
        return f'neurips:{m.group(1)}.{m.group(2)}{m.group(3) or ""}' if m else None

    def _parts(self, pid):
        year, rest = pid[len('neurips:') :].split('.', 1)
        return year, rest[:32], rest[32:]

    def abs_url(self, pid):
        year, h, track = self._parts(pid)
        return f'https://proceedings.neurips.cc/paper_files/paper/{year}/hash/{h}-Abstract{track}.html'

    def pdf_url(self, pid):
        year, h, track = self._parts(pid)
        return f'https://proceedings.neurips.cc/paper_files/paper/{year}/file/{h}-Paper{track}.pdf'

    def year(self, pid):
        return int(self._parts(pid)[0])


class Isca(CitationPage):
    """the ISCA Archive: Interspeech, SSW and the other ISCA conferences and workshops
    (isca:interspeech_2025.lu25c_interspeech: the event's folder and the paper's file name)"""

    name, label, host, category = 'isca', 'ISCA Archive', 'isca-archive.org', 'eess.AS'
    venues = 'Interspeech'
    venue_note = 'from the ISCA Archive'
    id_re = re.compile(r'isca:[a-z\d]+_\d{4}\.[a-z\d]+_[a-z\d]+')

    def find_link(self, text):
        # isca-speech.org/archive/ is the archive's old address, with the same paths
        m = re.search(
            r'(?:isca-archive\.org|isca-speech\.org/archive)/([a-z\d]+_\d{4})/([a-z\d]+_[a-z\d]+)\.(?:html|pdf)',
            text or '',
        )
        return f'isca:{m.group(1)}.{m.group(2)}' if m else None

    def _parts(self, pid):
        return pid[len('isca:') :].split('.', 1)

    def abs_url(self, pid):
        event, key = self._parts(pid)
        return f'https://www.isca-archive.org/{event}/{key}.html'

    def pdf_url(self, pid):
        event, key = self._parts(pid)
        return f'https://www.isca-archive.org/{event}/{key}.pdf'

    def year(self, pid):
        return int(self._parts(pid)[0].rsplit('_', 1)[1])


OPENREVIEW_LICENSE = re.compile(r'CC[\s-]*BY((?:-(?:NC|SA|ND))*)[\s-]*(\d\.\d)', re.I)


class OpenReview(Source):
    """
    OpenReview (openreview:<forum id>, e.g. openreview:nZeVKeeFYf9): ICLR, NeurIPS's and ICML's reviewing,
    TMLR, many workshops. Its site and API answer anonymous requests with a bot check only, and its docs
    say the API needs an account: so the server logs in with one (OPENREVIEW_USERNAME/OPENREVIEW_PASSWORD
    in the environment), and without it says so instead of fetching. In docker only the openreview container
    (openreview_service.py) has the login: the others ask it (OPENREVIEW_PROXY), so a breach of the web
    service can't reach the admin's account (user request); there, this class sends no token and keeps no
    pace of its own (the service does). API 2 (2023 on), then API 1 (the
    older venues). Papers keep their per-paper license (OpenReview's own default is none, the authors'),
    rejected and withdrawn ones are kept as what they are (the venue in the comment, not as published)
    """

    name, label, host, pause = 'openreview', 'OpenReview', 'openreview.net', 5
    venues = 'ICLR, TMLR, ...'
    venue_note = 'from OpenReview'
    category = 'cs.LG'
    id_re = re.compile(r'openreview:[A-Za-z0-9_-]{5,24}')
    API = ('https://api2.openreview.net', 'https://api.openreview.net')

    def find_link(self, text):
        m = re.search(r'openreview\.net/(?:forum|pdf|attachment)/?\?(?:[^\s#]*?&)?id=([A-Za-z0-9_-]{5,24})', text or '')
        return f'openreview:{m.group(1)}' if m else None

    def abs_url(self, pid):
        return f'https://openreview.net/forum?id={pid[len("openreview:") :]}'

    def pdf_url(self, pid):
        return f'https://openreview.net/pdf?id={pid[len("openreview:") :]}'

    def download_url(self, pid):
        fid = pid[len("openreview:") :]
        return f'{self.proxy()}/pdf?id={fid}' if self.proxy() else f'{self.API[0]}/pdf?id={fid}'

    @staticmethod
    def has_login():
        return bool(os.environ.get('OPENREVIEW_USERNAME') and os.environ.get('OPENREVIEW_PASSWORD'))

    @classmethod
    def proxy(cls):
        """the openreview container's address, when this process doesn't hold the login itself ('' otherwise)"""
        return '' if cls.has_login() else os.environ.get('OPENREVIEW_PROXY', '').rstrip('/')

    _up = (0.0, False)  # (when asked, whether the service answered)
    UP_TTL = 60

    def proxy_up(self):
        """whether the openreview container answers (asked at most once a minute per process)"""
        t, up = OpenReview._up
        if time.time() - t < self.UP_TTL:
            return up
        try:
            with urllib.request.urlopen(self.proxy() + '/health', timeout=3) as r:
                up = r.status == 200
        except Exception:
            up = False
        OpenReview._up = (time.time(), up)
        return up

    def unavailable(self):
        if self.has_login() or (self.proxy() and self.proxy_up()):
            return ''
        return (
            "this server can't fetch OpenReview papers (it needs an OpenReview account, which its admin hasn't set up)"
        )

    def slot(self):
        if self.proxy():  # the service keeps the pace: taking the slot here too would deadlock it
            return contextlib.nullcontext()
        return super().slot()

    _token = None

    def token(self, again=False):
        """the API token of the server's account, logged in once per process (again: the old one expired)"""
        if self._token is None or again:
            body = json.dumps({'id': os.environ['OPENREVIEW_USERNAME'], 'password': os.environ['OPENREVIEW_PASSWORD']})
            req = urllib.request.Request(
                self.API[0] + '/login',
                data=body.encode(),
                headers={'User-Agent': USER_AGENT, 'Content-Type': 'application/json'},
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                OpenReview._token = json.load(r)['token']
        return self._token

    def headers(self, url):
        if not self.has_login() or not url.startswith(self.API):
            return {}
        return {'Authorization': 'Bearer ' + self.token()}

    def api(self, base, path, params, timeout=60):
        """GET from the API (one request, inside the caller's slot), logged in; a 429 raises, as any error
        (openreview_sync.py waits as long as it says, outside the slot, see db.host_backoff)"""
        url = base + path + '?' + urllib.parse.urlencode(params)
        for again in (False, True):
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, **self.headers(url)})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 401 and not again:
                    self.token(again=True)
                    continue
                raise
        return None

    def fetch(self, pids):
        if self.unavailable():
            raise RuntimeError(self.unavailable())
        if self.proxy():
            return self._fetch_proxied(pids)
        out = {}
        for pid in pids:
            fid = pid[len('openreview:') :]
            for base in self.API:  # API 2 knows the venues since 2023, API 1 the older ones
                try:
                    notes = self.api(base, '/notes', {'id': fid}).get('notes') or []
                except urllib.error.HTTPError as e:
                    if e.code in (400, 403, 404):  # not a note there (or not public)
                        continue
                    raise
                paper = self.paper(notes[0], base is self.API[1]) if notes else None
                if paper:
                    out[pid] = paper
                    break
        return out

    def review_of(self, note, replies, venue=None):
        """
        {id, url, venue (short, "ICLR 2027"), status (review | accepted | rejected | withdrawn | desk rejected),
        decision, ratings (the reviewers' public scores, numbers), t (submitted, unix time)} of a submission
        and its replies. venue: its venue group's content (venue_info), which names the venueid of each status
        """
        ratings, decision = [], ''
        for r in replies:
            if not public(r):  # a review only the admin's account may read
                continue
            inv = ' '.join(r.get('invitations') or [r.get('invitation') or ''])
            c = r.get('content') or {}
            if re.search(r'/-/Official_Review\b', inv):
                score = next((self._value(c, k, False) for k in RATING_KEYS if self._value(c, k, False)), '')
                m = re.match(r'\s*(\d+(?:\.\d+)?)', str(score))
                if m:
                    ratings.append(float(m.group(1)) if '.' in m.group(1) else int(m.group(1)))
            elif re.search(r'/-/Decision\b', inv):
                decision = str(self._value(c, 'decision', False) or '')
        c = note.get('content') or {}
        text = ' '.join(str(self._value(c, 'venue', False) or '').split())
        venueid = str(self._value(c, 'venueid', False) or '')
        status = None
        if venue:  # the venue says which venueid means what
            ids = {
                venue.get('withdrawn_venue_id'): 'withdrawn',
                venue.get('desk_rejected_venue_id'): 'desk rejected',
                venue.get('rejected_venue_id'): 'rejected',
                venue.get('submission_venue_id'): 'review',
                venue.get('id'): 'accepted',
            }
            status = ids.get(venueid) if venueid else None
            if status == 'review' and decision:
                status = review_status('', '', decision)
        return {
            'id': note['id'],
            'url': self.abs_url('openreview:' + note['id']),
            'venue': self.short_name(venueid or (venue or {}).get('id', '')) or text,
            'venue_full': text,
            'status': status or review_status(text, venueid, decision),
            'decision': decision,
            'ratings': ratings,
            't': int((note.get('cdate') or note.get('tcdate') or 0) // 1000),
        }

    def venue_ids(self, group='active_venues'):
        """the venue ids OpenReview lists (active_venues: those running now; venues: every one), one request"""
        got = self.api(self.API[0], '/groups', {'id': group})
        groups = (got or {}).get('groups') or []
        return list(groups[0].get('members') or []) if groups else []

    def venue_info(self, venue_id):
        """a venue group's content as plain values ({submission_name, submission_venue_id, ...}, plus its id),
        or None if it isn't readable. one request"""
        try:
            got = self.api(self.API[0], '/groups', {'id': venue_id})
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            raise
        groups = (got or {}).get('groups') or []
        if not groups:
            return None
        content = groups[0].get('content') or {}
        info = {k: v.get('value') if isinstance(v, dict) else v for k, v in content.items()}
        return dict(info, id=venue_id)

    def submissions(self, venue, offset, limit):
        """one page of a venue's submissions that this account can read (the public ones), each with its
        replies (reviews, decision), as OpenReview's docs fetch them: one request"""
        name = venue.get('submission_name') or 'Submission'
        inv = venue.get('submission_id') or f"{venue['id']}/-/{name}"
        params = {'invitation': inv, 'details': 'replies', 'offset': offset, 'limit': limit}
        got = self.api(self.API[0], '/notes', params, timeout=300)
        return (got or {}).get('notes') or []

    @staticmethod
    def short_name(venueid):
        """'ICLR.cc/2027/Conference/Submission' -> 'ICLR 2027', 'TMLR/Submitted' -> 'TMLR'"""
        parts = [p for p in venueid.split('/') if p]
        if not parts:
            return ''
        org = parts[0].split('.')[0]
        year = next((p for p in parts[1:] if re.fullmatch(r'(19|20)\d\d', p)), '')
        return (org + ' ' + year).strip()

    def _fetch_proxied(self, pids):
        """fetch through the openreview container (openreview_service.py /paper), one paper per request"""
        out = {}
        for pid in pids:
            url = self.proxy() + '/paper?' + urllib.parse.urlencode({'id': pid[len('openreview:') :]})
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    out[pid] = json.load(r)['paper']
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
        return out

    @staticmethod
    def _value(content, key, v1):
        v = content.get(key)
        return v if v1 or not isinstance(v, dict) else v.get('value')

    def paper(self, note, v1=False):
        """the paper dict of an API note (shaped like arXiv's, see db._paper_to_row), or None if it isn't a paper"""
        c = note.get('content') or {}
        val = lambda k: self._value(c, k, v1)  # noqa: E731
        title = ' '.join((val('title') or '').split())
        if not title or note.get('id') != note.get('forum', note.get('id')):  # a review or comment, not a submission
            return None
        if not public(note):  # visible to the admin's account only: never here
            return None
        ms = note.get('pdate') or note.get('odate') or note.get('cdate') or note.get('tcdate') or 0
        when = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        venue = ' '.join((val('venue') or '').split())
        venueid = val('venueid') or ''
        # accepted: the venue as published ("ICLR 2024 poster"); else said in the comment, which venue()
        # doesn't take for a publication ("Submitted to ICLR 2024", rejected, withdrawn)
        accepted = venue and not re.search(r'submitted|withdrawn|rejected|desk', venue + ' ' + venueid, re.I)
        pid = 'openreview:' + note['id']
        lic = OPENREVIEW_LICENSE.search(note.get('license') or '')
        code = ('by' + lic.group(1).lower() + '/' + lic.group(2)) if lic else ''
        if re.search(r'\bCC0\b', note.get('license') or ''):
            code = 'zero/1.0'
        self._remember_license(pid, code)
        return {
            '_id': pid,
            '_idv': f'{pid}v1',
            '_version': 1,
            '_time': int(ms // 1000),
            '_time_str': when.strftime('%b %d %Y'),
            'published': when.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'title': title,
            'summary': ' '.join((val('abstract') or val('TL;DR') or '').split()),
            'authors': [{'name': a} for a in val('authors') or []],
            'tags': [{'term': self.category}],
            'arxiv_comment': '' if accepted else venue,
            'arxiv_journal_ref': venue if accepted else '',
        }

    @staticmethod
    def _remember_license(pid, code):
        """kept with the papers' licenses (refs.sqlite), since only the API's answer says it"""
        try:
            from aslite import db

            with db.get_refs_db() as rdb:
                rdb.put_licenses([(pid, code)])
        except Exception as e:  # only thumbnails depend on it: none then
            print("license of %s: %s" % (pid, e))

    def license(self, pid):
        try:
            from aslite import db

            with db.get_refs_db() as rdb:
                return rdb.license_of(pid) or ''
        except Exception:
            return ''


# where a venue's reviews keep their score: ICLR's 'rating', others 'recommendation' and the like
RATING_KEYS = ('rating', 'recommendation', 'overall_rating', 'overall_assessment', 'overall_recommendation', 'score')
MAX_WAIT = 3600  # s: the longest a Retry-After of OpenReview's is taken for (db.host_backoff)


def public(note):
    """whether an OpenReview note is readable by everyone. the API shows the account everything it may read,
    and the admin's account may read confidential things (a submission they review, their own under review):
    only public ones may be stored or shown here"""
    readers = note.get('readers')
    return isinstance(readers, list) and 'everyone' in readers


def retry_after(headers, default, cap):
    """the seconds a Retry-After header asks for (a number of seconds or a date), else default; at most cap"""
    v = (headers or {}).get('Retry-After') if headers is not None else None
    try:
        secs = float(v)
    except (TypeError, ValueError):
        try:
            secs = calendar.timegm(time.strptime(v, '%a, %d %b %Y %H:%M:%S GMT')) - time.time()
        except (TypeError, ValueError):
            secs = default
    return max(1, min(cap, secs))


def review_status(venue, venueid, decision=''):
    """where an OpenReview submission stands: review | accepted | rejected | withdrawn | desk rejected.
    ICLR's under review: 'ICLR 2027 Conference Submission' (venueid .../Submission), rejected: 'Submitted to
    ICLR 2025' (.../Rejected_Submission), TMLR's: 'Under review for TMLR' (TMLR/Submitted), 'TMLR/Rejected'"""
    text = (venue + ' ' + venueid).lower()
    if 'withdrawn' in text:
        return 'withdrawn'
    if 'desk' in text:
        return 'desk rejected'
    if 'reject' in text or decision.lower().startswith('reject'):
        return 'rejected'
    if decision.lower().startswith('accept'):
        return 'accepted'
    if re.search(r'submission|submitted|under review|/submitted', text) or not venue:
        return 'review'
    return 'accepted'


ARXIV, ACL, PMLR, JMLR, CVF, NEURIPS, ISCA = ArXiv(), Acl(), Pmlr(), Jmlr(), Cvf(), NeurIps(), Isca()
OPENREVIEW = OpenReview()
# the order says which copy stays of a paper on two sites other than arXiv (refs.merge_twins): the
# proceedings (the final version) before OpenReview
SOURCES = (ARXIV, ACL, PMLR, JMLR, CVF, NEURIPS, ISCA, OPENREVIEW)
OTHERS = SOURCES[1:]


def sites_text(venues=False):
    """the sites other than arXiv, for people: 'the ACL Anthology, PMLR, ... and OpenReview' (venues: with
    what each is for). every text that lists them is made here, so a new source shows up everywhere"""
    names = [s.label + (f' ({s.venues})' if venues and s.venues else '') for s in OTHERS]
    return ', '.join(names[:-1]) + ' and ' + names[-1]


def source_of(pid):
    """the Source a stored id belongs to (arXiv for anything unknown, as before there were others)"""
    return next((s for s in SOURCES if s.owns(pid)), ARXIV)


def is_paper_id(pid):
    return any(s.owns(pid) for s in SOURCES)


def find_paper_id(text):
    """the paper id in a link, DOI or bare id of any source, or None. The other sites' links first:
    they are unambiguous, while arXiv's pattern would find digits in anything"""
    for s in OTHERS:
        pid = s.find(text)
        if pid:
            return pid
    return ARXIV.find(text)


def find_linked(text):
    """the id of a paper outside arXiv that a link or DOI in text points to (a reference's), or None"""
    return next((pid for s in OTHERS if (pid := s.find_link(text))), None)


def abs_url(pid):
    return source_of(pid).abs_url(pid)


def pdf_url(pid):
    return source_of(pid).pdf_url(pid)


def links(pid):
    """the paper's own pages, for cards and graph nodes"""
    s = source_of(pid)
    return {'url': s.abs_url(pid), 'pdf': s.pdf_url(pid), 'source': s.label, 'venue_note': s.venue_note}


def year(pid):
    return source_of(pid).year(pid)


def source_of_url(url):
    """the Source whose site a url is on, else None"""
    if OPENREVIEW.proxy() and (url or '').startswith(OPENREVIEW.proxy() + '/'):
        return OPENREVIEW  # its PDFs, through the openreview container
    host = re.sub(r'^https?://(?:www\.)?([^/:]+).*$', r'\1', url or '')
    return next((s for s in SOURCES if host == s.host or host.endswith('.' + s.host)), None)
