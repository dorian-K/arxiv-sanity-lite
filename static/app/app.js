// the app: header, footer and the page for the address. who is logged in comes first (/ui/me),
// each page then fetches its own data (see lib.js)
import { render } from 'preact';
import { html, useState, useEffect, useRef, Err, me, refreshMe, api, location, shared, setAddress, SHARED_PATHS, offline, unsynced, flushChanges, rememberMe, lastMe, slowCopy, SLOW_MS } from 'app/lib';
import { initAbout } from 'app/papers';
import { ListPage } from 'app/list';
import { DigestPage, InspectPage, StatsPage, TextPage } from 'app/pages';
import { ProfilePage, ImportPage, AgentsPage, HistoryPage } from 'app/account';

// pages most visits never open (the citation graph, the offline pack, the PDF reader: ~150 kB of
// modules) are loaded when opened, not with the app. what they import is asked for at once
// (modulepreload), not one import level at a time. a page opened by its address starts loading
// together with /ui/me (below); offline, the modules come from sw.js's cache (keepApp and loadKept)
const preload = specs => specs.forEach(s => {
    try {
        const l = document.createElement('link');
        l.rel = 'modulepreload';
        l.href = import.meta.resolve(s);
        document.head.append(l);
    } catch (e) { /* import() finds them itself */ }
});
const lazy = (spec, name, deps, caption) => {
    let mod = null, p = null;
    const load = () => p || (p = (preload(deps), import(spec)).then(m => { mod = m; return m; }, e => { p = null; throw e; }));
    const Page = () => {
        const [, setDone] = useState(false);
        const [err, setErr] = useState('');
        useEffect(() => { // also when it loaded between the render and now
            load().then(() => setDone(true), () => setErr(offline.get() || !navigator.onLine
                ? 'This page isn\'t kept on this device, and the server can\'t be reached.'
                : 'This page could not be loaded. Try reloading.'));
        }, []);
        if (mod) return html`<${mod[name]} />`;
        if (err) return html`<div class="page"><section class="card"><${Err} msg=${err} /></section></div>`;
        return html`<div class="skeleton" role="status" aria-busy="true" aria-live="polite"><div class="skel-caption">${caption}</div></div>`;
    };
    Page.load = load;
    return Page;
};
const GraphPage = lazy('app/graph', 'GraphPage', ['app/graph-edges'], 'Loading the citation graph…');
const OfflinePage = lazy('app/offline', 'OfflinePage', [], 'Loading your papers on this device…');
const ReaderPage = lazy('app/reader', 'ReaderPage', ['app/offline'], 'Loading the reader…');

const PAGES = {
    '/': ListPage,
    '/digest': DigestPage,
    '/inspect': InspectPage,
    '/stats': StatsPage,
    '/profile': ProfilePage,
    '/import': ImportPage,
    '/agents': AgentsPage,
    '/history': HistoryPage,
    '/graph': GraphPage,
    '/offline': OfflinePage,
    '/read': ReaderPage,
    '/about': () => html`<${TextPage} name="about" />`,
    '/privacy': () => html`<${TextPage} name="privacy" />`,
    '/imprint': () => html`<${TextPage} name="imprint" />`,
};

// the sticky header's height as --header-h, for things that stick just below it (the digest's
// tag headings); it changes when the nav wraps on narrow screens
const trackHeight = header => {
    if (!header) return;
    const set = () => document.documentElement.style.setProperty('--header-h', header.offsetHeight + 'px');
    set();
    if ('ResizeObserver' in window) new ResizeObserver(set).observe(header);
    else window.addEventListener('resize', set);
};

// what logged-in users have in the header, shown to visitors too but grayed out: hovering (with a mouse)
// or tapping one opens a popover saying what it is, with a link to log in or sign up (user request). The
// popover sits beside the button, not in it (a button's content may be clipped), and a tap keeps it open
// until a tap elsewhere, so its link can be tapped (focus alone closed it first on touch screens)
const LOCKED = { // one short line each (user: the popover was too verbose)
    home: 'Recommendations for your tags.',
    toread: 'Papers you saved and haven\'t read yet.',
    digest: 'The best new papers for your tags, every week.',
    add: 'Add papers by link.',
    offline: 'Your papers and PDFs, on this device.',
};
const Locked = ({ icon, label, cls }) => {
    const text = LOCKED[icon];
    const [open, setOpen] = useState(false);
    const ref = useRef(null);
    useEffect(() => {
        if (!open) return undefined;
        const away = e => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
        const esc = e => { if (e.key === 'Escape') setOpen(false); };
        document.addEventListener('pointerdown', away);
        document.addEventListener('keydown', esc);
        return () => { document.removeEventListener('pointerdown', away); document.removeEventListener('keydown', esc); };
    }, [open]);
    const id = 'locked-' + icon;
    return html`
    <span class=${'nav-locked' + (cls ? ' ' + cls : '') + (open ? ' open' : '')} ref=${ref}>
        <button type="button" class="nav-locked-tab" aria-disabled="true" aria-expanded=${open} aria-describedby=${id}
                onClick=${() => setOpen(o => !o)}>
            <span class="nav-locked-label"><${Icon} name=${icon} /><span>${label}</span></span>
        </button>
        <span class="tabpop navpop" role="tooltip" id=${id}>${text}${' '}
            <a href="/profile" onClick=${() => setOpen(false)}>Log in or sign up</a> to use it.</span>
    </span>`;
};

// the header's pages are folder tabs (user's pick of several designs), in the order they're used: home
// (/), the user's own lists (To read, the digest), everything new, tools (add, offline), help (agents).
// Each with a line icon, the current page's tab in the page's colour, opening into it. Icons are drawn here, not loaded (no third parties,
// and the same on every device, which text symbols aren't)
const ICONS = { // functions: a fresh vnode per use
    home: () => html`<path d="M4 11l8-7 8 7" /><path d="M6 9.5V20h12V9.5" /><path d="M10 20v-5h4v5" />`,
    newest: () => html`<circle cx="12" cy="12" r="8" /><path d="M12 8v4l3 2" />`,
    agents: () => html`<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" /><path d="M18.5 15.5l.7 1.8 1.8.7-1.8.7-.7 1.8-.7-1.8-1.8-.7 1.8-.7z" />`,
    toread: () => html`<path d="M7 4h10v16l-5-3.5L7 20z" />`,
    digest: () => html`<rect x="4" y="6" width="16" height="12" rx="2" /><path d="M4 8l8 5 8-5" />`,
    add: () => html`<path d="M12 5v14M5 12h14" />`,
    offline: () => html`<path d="M3 13l18-7-5 15-3-6z" /><path d="M13 15l3-3" />`,
};
const Icon = ({ name }) => html`<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
    stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]()}</svg>`;

// which tab is the page on screen (none for pages without one). / is home for users (For you); for
// visitors it is the newest papers, so their home tab is grayed out (user) and / marks newest
const currentTab = (url, m) => {
    const p = url.pathname, rank = url.searchParams.get('rank');
    if (p === '/') return !m.user || rank === 'time' ? 'newest' : rank === 'unread' ? 'toread' : 'home';
    return { '/agents': 'agents', '/digest': 'digest', '/import': 'add', '/offline': 'offline' }[p] || null;
};
const Tab = ({ name, href, label, title, cls, on }) => html`
    <a href=${href} class=${'nav-tab' + (cls ? ' ' + cls : '')} title=${title} aria-current=${on === name ? 'page' : null}>
        <${Icon} name=${name} /><span>${label}</span></a>`;

// light or dark: a click shows the other one and keeps the choice in this browser; a choice equal to
// the system's is forgotten, so the page follows the system again (user request: an easier way than
// the system setting). static/app/theme.js applies it before the page is drawn
const THEME_KEY = 'resanity-theme';
const systemDark = window.matchMedia('(prefers-color-scheme: dark)');
const ThemeToggle = () => {
    const [, setTick] = useState(0);
    useEffect(() => {
        const f = () => setTick(t => t + 1);
        systemDark.addEventListener('change', f);
        return () => systemDark.removeEventListener('change', f);
    }, []);
    const chosen = document.documentElement.dataset.theme;
    const dark = chosen ? chosen === 'dark' : systemDark.matches;
    const flip = () => {
        const next = dark ? 'light' : 'dark';
        const follows = next === (systemDark.matches ? 'dark' : 'light');
        if (follows) delete document.documentElement.dataset.theme;
        else document.documentElement.dataset.theme = next;
        try {
            if (follows) localStorage.removeItem(THEME_KEY);
            else localStorage.setItem(THEME_KEY, next);
        } catch (e) { /* storage blocked: this page only */ }
        setTick(t => t + 1);
        window.dispatchEvent(new Event('resanity-theme')); // for what paints its own colors (the graph's canvas)
    };
    const label = dark ? 'Switch to light mode' : 'Switch to dark mode';
    return html`<button type="button" class="theme-toggle" onClick=${flip} aria-label=${label}
        title=${label + (chosen ? ' (your choice in this browser; the system says ' + (systemDark.matches ? 'dark' : 'light') + ')' : ' (following your system now)')}>
        ${dark ? '☀' : '☾'}</button>`;
};

const Header = ({ m }) => {
    const n = unsynced.use();
    const url = location.use();
    const on = currentTab(url, m);
    useEffect(() => fitHeader(tracked), [m.user, m.readonly, n]);
    return html`
    <header id="header" ref=${trackHeader}>
        <a href="/" id="home-link">Arxiv <span>Resanity</span></a>
        <nav>
            <span class="nav-links">
            ${m.user ? html`
                <${Tab} name="home" href="/" label="home" title="the best recent papers for your tags (For you), your tags and searches" on=${on} />
                <${Tab} name="toread" href="/?rank=unread&tags=all" label="to read" title="saved papers you haven't marked as read" on=${on} />
                <${Tab} name="digest" href="/digest" label="digest" title="every week, the best new papers for each of your tags" on=${on} />
                <${Tab} name="newest" href="/?rank=time" cls="nav-secondary" label="newest" title="every paper, newest first" on=${on} />` : html`
                <${Locked} icon="home" label="home" />
                <${Locked} icon="toread" label="to read" />
                <${Locked} icon="digest" label="digest" />
                <${Tab} name="newest" href="/" label="newest" title="every paper, newest first, and search" on=${on} />
                <${Locked} icon="add" label="add" cls="nav-secondary" />
                <${Locked} icon="offline" label="offline" />`}
            ${m.user && !m.readonly ? html`
                <${Tab} name="add" href="/import" label="add" title="add papers by arXiv link" on=${on} />
                <${Tab} name="offline" href="/offline" label="offline" title="keep your papers and their PDFs on this device, for reading without a network (on a plane)" on=${on} />` : null}
            <${Tab} name="agents" href="/agents" label="agents" title="how to use this site with Claude and other AI agents" on=${on} />
            </span>
            <span class="nav-me">
            <a href="/profile" class=${m.user ? 'nav-user' : 'nav-login'} aria-current=${url.pathname === '/profile' ? 'page' : null} title=${m.readonly ? 'read-only view' : null}>
                ${m.readonly ? '👁 ' + m.user : m.user || 'log in'}</a>
            <${ThemeToggle} />
            ${n ? html`<a href="/offline" class="nav-unsynced" title="changes made offline, sent when the server can be reached">⟳ ${n} to send</a>` : null}
            </span>
        </nav>
    </header>`;
};

// one row above phones: the tabs show the icon above the name when the row doesn't fit with it beside
// (it depends on the user's name and the "to send" note, not only on the window, so it's measured)
const WIDE = window.matchMedia('(min-width: 721px)');
const fitHeader = header => {
    if (!header) return;
    header.classList.remove('nav-stacked');
    if (WIDE.matches && header.scrollWidth > header.clientWidth) header.classList.add('nav-stacked');
};
let tracked = null;
const trackHeader = elt => {
    if (!elt || tracked === elt) return;
    tracked = elt;
    trackHeight(elt);
    fitHeader(elt);
    window.addEventListener('resize', () => fitHeader(elt));
};

const Footer = () => html`
    <footer id="footer">
        <a href="/about">about</a> · <a href="/?rank=time">newest</a> · <a href="/?rank=random&time_filter=7">random</a> ·
        ${' '}<a href="/stats">stats</a> · <a href="/agents" title="use this site from Claude and other AI agents">AI agents</a> ·
        ${' '}<a href="https://github.com/dorian-K/arxiv-sanity-lite" title="the source code of this site">source on GitHub</a> ·
        ${' '}<a href="/privacy">privacy</a> · <a href="/imprint">imprint</a>
    </footer>`;

// right after signing up: public profile or not (the account stays private until this is answered,
// see CLAUDE.md), with the box ticked
const AskPublic = ({ m }) => {
    const ref = useRef(null);
    useEffect(() => { ref.current.showModal(); }, []);
    const submit = e => {
        e.preventDefault();
        const pub = e.target.elements.public.checked;
        api('/sharing', { public: pub ? '1' : '0' }).then(refreshMe).catch(err => alert(err.message));
    };
    return html`
    <dialog id="askpublic" aria-labelledby="askpublic-title" ref=${ref} onCancel=${e => e.preventDefault()}>
        <form onSubmit=${submit}>
            <h2 id="askpublic-title">Welcome, ${m.user}!</h2>
            <label class="check" title="Anyone with a link to your pages (it contains your username) can see your tags, saved papers, recommendations and digest, read-only; never your email address">
                <input type="checkbox" name="public" value="1" checked />
                <span><b>Public profile</b><br /><span class="muted small">Others with a link can view your tags and saved
                    papers read-only and copy a tag to their account. Never your email. You can change this any time on your profile.</span></span>
            </label>
            <button type="submit" class="btn btn-primary">Continue</button>
        </form>
    </dialog>`;
};

const App = () => {
    const m = me.use();
    const url = location.use();
    // one's own pages with a public profile carry ?u=<name>, so any address can be copied and sent
    useEffect(() => {
        if (!SHARED_PATHS.includes(url.pathname)) shared.owner = m.sharing ? m.user : '';
        if (m.sharing && SHARED_PATHS.includes(url.pathname) && !url.searchParams.has('u')) {
            const here = new URL(url.href);
            here.searchParams.set('u', m.user);
            setAddress(here.href);
        }
    }, [url, m]);
    // without a network every address shows the papers kept on the device (static/app/offline.js),
    // but the reader, which reads them from there
    const PageComponent = offline.use() && url.pathname !== '/read' ? OfflinePage : PAGES[url.pathname] || ListPage;
    const kept = slowCopy.use();
    return html`
        <${Header} m=${m} />
        ${kept ? html`<div class="slow-note" role="status">Slow connection: this is the page as you last saw it
            (${new Date(kept * 1000).toLocaleString([], { weekday: 'short', hour: '2-digit', minute: '2-digit' })}).
            The current one replaces it when it arrives.</div>` : null}
        <main><${PageComponent} key=${url.pathname} /></main>
        <${Footer} />
        ${m.ask_public ? html`<${AskPublic} m=${m} />` : null}`;
};

// the first page's data was asked for by static/app/boot.js together with /ui/me (api() takes it), and
// a lazy page's modules too: here, they load if boot.js didn't run
const here = new URL(window.location.href);
if (PAGES[here.pathname] && PAGES[here.pathname].load) PAGES[here.pathname].load().catch(() => {});

// with a reading pack on this device, the offline page and the reader are loaded in the background:
// they must be in sw.js's cache when the network goes (the cache drops a deployed module's old
// version once the new html is kept), and offline.js keeps the pack in step with votes
const loadKept = m => {
    if (!m.user || typeof caches === 'undefined') return;
    caches.has('pack-v1').then(has => {
        if (has) { OfflinePage.load().catch(() => {}); ReaderPage.load().catch(() => {}); }
    }).catch(() => {});
};

const start = m => {
    me.set(m);
    initAbout(m.card_tab);
    const root = document.getElementById('app');
    root.textContent = ''; // the boot skeleton of index.html
    render(html`<${App} />`, root);
};

// a slow connection: whoever was logged in last starts the app after SLOW_MS (the page's data
// still comes from the server, or its kept copy meanwhile), corrected when /ui/me answers
let started = false;
const slowStart = setTimeout(() => {
    const m = lastMe();
    if (m && m.user) { started = true; start(m); }
}, SLOW_MS);

api('/ui/me').then(m => {
    clearTimeout(slowStart);
    rememberMe(m);
    if (started) me.set(m);
    else start(m);
    // changes made offline go out first; then an old offline pack is brought up to date, a little after
    // the page has what it needs (offline.js autoUpdate)
    loadKept(m);
    if (m.user && !m.readonly) {
        flushChanges().catch(() => {}).then(() => setTimeout(() => {
            if (typeof caches === 'undefined') return;
            caches.has('pack-v1').then(has => has && import('app/offline').then(o => o.autoUpdate())).catch(() => {});
        }, 4000));
    }
}).catch(() => {
    clearTimeout(slowStart);
    const m = lastMe();
    if (m && m.user) {
        offline.set(true);
        if (!started) start(m);
        return;
    }
    document.getElementById('app').innerHTML = '<div class="page"><section class="card"><p class="form-error">The server could not be reached. Try reloading the page.</p></section></div>';
});

// the network comes and goes (a plane): offline, every address shows the papers on the device
window.addEventListener('offline', () => { if (me.get() && me.get().user) offline.set(true); });
window.addEventListener('online', () => {
    refreshMe().then(m => {
        offline.set(false);
        if (m.user && !m.readonly) flushChanges();
    }).catch(() => {});
});

// the service worker (sw.js) answers from the device only when the server can't be reached
if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(() => {});
