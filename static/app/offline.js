// reading without a network (on a plane): a pack of the user's papers kept on the device, and
// the page that shows it. "Get ready" asks the server for the pack (/ui/offline: To read, the
// latest digest, the best of For you), waits for their AI summaries, and downloads the PDFs that
// enrich_daemon.py fetches for it (/offline/pdfs; arXiv gets one request per paper at its pace,
// so that takes minutes). everything goes into the Cache Storage PACK, which sw.js answers from
// when the server can't be reached. votes, read marks and notes made offline wait in lib.js's
// queue, and the pack on the device follows them (onPaperChange). the pack also has the rest of
// the saved papers (closed, no summaries, thumbnails or PDFs), so the search box finds them offline.
// tabs show one kind of list (the address /digest opens the digest), an order puts what can be read
// here first, and each paper's references can be saved to a tag, offline too (queued in lib.js).
// a PDF whose paper leaves the PDF set (read, out of the digest) but stays in the pack isn't deleted:
// it becomes a light copy of ~200 kB (shrink.js: worse images, the reader's own fonts for the text,
// rounded drawings, stored LZMA-packed; nothing left out), up to LIGHT_BUDGET for all of them, the
// oldest let go of first
import { html, useState, useEffect, useRef, store, api, tagRequest, CopyLink, me, offline, unsynced, flushChanges, refreshMe, onPaperChange, canEdit, pageReady, location, keepDraft, takeDraft, placeCursor } from 'app/lib';
import { Paper, Page } from 'app/papers';
import { matcher } from 'app/highlight';

const PACK = 'pack-v1'; // as in sw.js
const PACK_URL = '/ui/offline';
const OPTS_KEY = 'resanity-pack-pdfs';
const PDF_POLL = 10000; // ms between asking how far the PDFs are
const PDF_POLL_FOR = 2 * 3600 * 1000; // ms it keeps asking, then stops (the server may be down for days)
const PDF_TIMEOUT = 5 * 60000; // one PDF's download to the device
const DEVICE_TRIES = 3; // downloads of one PDF to the device before giving it up
const SUMMARY_ROUNDS = 60; // ~3 minutes of asking for AI summaries
const LIGHT = 'X-Resanity-Light'; // header of a light copy on the device: its size in bytes
const PACKED = 'X-Resanity-Packed'; // a light copy stored packed by shrink.js (sw.js unpacks it)
const LIGHT_BUDGET = 300e6; // bytes of light copies on the device, all together
const LIGHT_MAX_ONE = 300e3; // a PDF shrink.js can't make lighter (pdf-lib can't read it) is kept only up to this

const hasCaches = () => typeof caches !== 'undefined';
const sleep = ms => new Promise(r => setTimeout(r, ms));
export const pdfPath = pid => '/offline/pdf/' + pid;

// -----------------------------------------------------------------------------
// the pack on the device

export async function readPack() {
    if (!hasCaches()) return null;
    try {
        const r = await (await caches.open(PACK)).match(PACK_URL);
        return r ? await r.json() : null;
    } catch (e) {
        return null;
    }
}

let writing = Promise.resolve();
// one write at a time, each on top of the last: fn gets the stored pack and changes it
function updatePack(fn) {
    writing = writing.then(async () => {
        const pack = await readPack();
        if (!pack) return;
        fn(pack);
        await savePack(pack);
    }).catch(() => {});
    return writing;
}

async function savePack(pack) {
    const c = await caches.open(PACK);
    await c.put(PACK_URL, new Response(JSON.stringify(pack), { headers: { 'Content-Type': 'application/json' } }));
    packStore.set(pack);
}

// pid -> 'full' or 'light', for the PDFs on the device, in the order they were stored
export async function pdfsOnDevice() {
    const out = new Map();
    if (!hasCaches()) return out;
    const c = await caches.open(PACK);
    for (const k of await c.keys()) {
        const path = new URL(k.url).pathname;
        if (!path.startsWith('/offline/pdf/')) continue;
        const r = await c.match(k);
        out.set(path.slice(13), r && r.headers.get(LIGHT) ? 'light' : 'full');
    }
    return out;
}

const allPapers = pack => pack.sections.flatMap(s => s.papers);
const unique = papers => [...new Map(papers.map(p => [p.id, p])).values()];
// the papers the pack is for, each once (the digest shows papers of To read again); the extra
// sections are only there to be searched
const mainPapers = pack => unique(pack.sections.filter(s => !s.extra).flatMap(s => s.papers));

// a vote, read mark or note (sent or kept for later): the stored copy of the card follows
const without = (l, t) => (l || []).filter(x => x !== t);
const withTag = (l, t) => [...without(l, t), t];
const TAG_OPS = {
    add: (p, t) => { p.utags = withTag(p.utags, t); p.ntags = without(p.ntags, t); p.stags = without(p.stags, t); },
    sub: (p, t) => { p.utags = without(p.utags, t); },
    addneg: (p, t) => { p.ntags = withTag(p.ntags, t); p.utags = without(p.utags, t); p.stags = without(p.stags, t); },
    subneg: (p, t) => { p.ntags = without(p.ntags, t); },
    seen: (p, t) => { p.stags = withTag(p.stags, t); p.utags = without(p.utags, t); p.ntags = without(p.ntags, t); },
    unseen: (p, t) => { p.stags = without(p.stags, t); },
};
onPaperChange((path, form) => {
    const m = path.match(/^\/([a-z]+)\/(.+)$/);
    if (!m) return;
    const [, op, rest] = m;
    let pid = rest, apply;
    if (op === 'read' || op === 'unread') apply = p => { p.read = op === 'read'; };
    else if (op === 'note') apply = p => { p.note = String(form.text || '').trim(); };
    else if (TAG_OPS[op]) {
        const cut = rest.lastIndexOf('/'); // old arXiv ids have a slash: cs/0701001/<tag>
        pid = rest.slice(0, cut);
        const tag = decodeURIComponent(rest.slice(cut + 1));
        apply = p => TAG_OPS[op](p, tag);
    } else return;
    updatePack(pack => allPapers(pack).filter(p => p.id === pid).forEach(apply));
});

// -----------------------------------------------------------------------------
// getting ready: the pack, its summaries, its PDFs. runs on when the page is left (in the app)

const packStore = store(undefined); // undefined: not read yet
const job = store(null); // {step, summaries: [done, total], pdfs: {...}, error} while getting ready

const PDF_SECTIONS = [['toread', 'To read'], ['digest', 'the digest'], ['foryou', 'For you']];
const readOpts = () => {
    try { return JSON.parse(localStorage.getItem(OPTS_KEY)) || { toread: true, digest: true, foryou: false }; } catch (e) { return { toread: true, digest: true, foryou: false }; }
};
const opts = store(readOpts());
const setOpt = (k, v) => {
    const o = { ...opts.get(), [k]: v };
    opts.set(o);
    try { localStorage.setItem(OPTS_KEY, JSON.stringify(o)); } catch (e) { /* not remembered */ }
};

const patchJob = d => job.set({ ...(job.get() || {}), ...d });

// one update at a time across the site's tabs (each opened tab would otherwise update on its own, and
// download the same PDFs side by side)
async function getReady(auto) {
    if (job.get() && job.get().running) return;
    if (!navigator.locks) return prepare(auto);
    return navigator.locks.request('resanity-pack', { ifAvailable: true }, lock => (lock ? prepare(auto)
        : auto ? null : patchJob({ note: 'Another tab of this site is updating the papers on this device already.' })));
}

async function prepare(auto) {
    if (auto && Date.now() / 1000 - ((await readPack()) || { made: 0 }).made < AUTO_UPDATE_S) return; // another tab just did
    job.set({ running: true, auto: !!auto, resumed: true, step: 'Getting your latest lists' });
    try {
        if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
        const pack = await api(PACK_URL);
        const old = await readPack();
        await savePack(pack);
        const c = await caches.open(PACK);
        const thumbs = allPapers(pack).map(p => p.thumb_url).filter(Boolean);
        // PDFs of the papers no longer in the pack (read, out of the digest) leave the device first: room
        if (old) {
            const keep = new Set(allPapers(pack).map(p => p.id));
            await Promise.all([...(await pdfsOnDevice()).keys()].filter(pid => !keep.has(pid)).map(pid => c.delete(pdfPath(pid))));
        }
        // then everything at once (user: "make sure we are not wasting any time there"): the site and the
        // thumbnails, the summaries, and the PDFs, which download while old ones are made light copies
        const site = async () => {
            // the site itself, and cards that look the same offline: thumbnails and the math typesetting;
            // what is on the device already isn't asked for again
            await Promise.all([
                keepApp(pack.warm),
                ...thumbs.map(u => c.match(u).then(had => had || fetch(u).then(r => r.ok && c.put(u, r))).catch(() => {})),
            ]);
            if (old) { // and thumbnails of papers that left
                const keepThumbs = new Set(thumbs.map(u => new URL(u, window.location.href).pathname));
                const gone = (await c.keys()).filter(req => {
                    const path = new URL(req.url).pathname;
                    return path.startsWith('/thumb/') && !keepThumbs.has(path);
                });
                await Promise.all(gone.map(req => c.delete(req)));
            }
        };
        patchJob({ step: 'Saving the site, thumbnails and PDFs' });
        await Promise.all([site(), summaries(pack), pdfs(pack)]);
        patchJob({ running: false, step: '', file: null });
    } catch (e) {
        patchJob({ running: false, step: '', file: null, error: e.message });
    }
}

// the pack is kept up to date on its own while there is a network (user: "why doesnt it just
// automatically get everything ready for offline when im still online?"): when the site is opened and
// the pack is older than AUTO_UPDATE_S. only a pack the user made once (the first is their choice: it
// takes room on the device), never on a connection that asks to save data, and what is on the device
// already isn't downloaded again
const AUTO_UPDATE_S = 6 * 3600;
export async function autoUpdate() {
    const m = me.get();
    if (!hasCaches() || !m || !m.user || m.readonly || offline.get() || (job.get() && job.get().running)) return;
    if (navigator.connection && navigator.connection.saveData) return;
    const pack = await readPack();
    if (!pack || Date.now() / 1000 - pack.made < AUTO_UPDATE_S) return;
    await getReady(true);
}

// the app's html and every file it loads, into sw.js's caches: written here, so they are there even
// if the service worker took over only after this page had loaded them
async function keepApp(extra) {
    const shell = await fetch('/', { cache: 'no-cache' });
    if (shell.ok) await (await caches.open('shell-v1')).put('/', shell);
    const urls = new Set(extra);
    document.querySelectorAll('link[rel="modulepreload"], script[src], link[rel="stylesheet"]')
        .forEach(e => urls.add(e.getAttribute('href') || e.getAttribute('src')));
    try {
        Object.values(JSON.parse(document.querySelector('script[type="importmap"]').textContent).imports).forEach(u => urls.add(u));
    } catch (e) { /* the modulepreload links have them too */ }
    const c = await caches.open('static-v1');
    await Promise.all([...urls].map(async u => {
        if (await c.match(u, { ignoreVary: true })) return;
        const r = await fetch(u).catch(() => null);
        if (r && r.ok) await c.put(u, r);
    }));
}

async function summaries(pack) {
    const m = me.get();
    if (!m.summaries_ask) return;
    let missing = mainPapers(pack).filter(p => !p.ai).map(p => p.id);
    const total = mainPapers(pack).length;
    for (let round = 0; missing.length && round < SUMMARY_ROUNDS; round++) {
        patchJob({ summaries: [total - missing.length, total] });
        const got = {}, pending = [];
        for (let i = 0; i < missing.length; i += 60) {
            const res = await api('/summaries', { pids: missing.slice(i, i + 60).join(',') }, { keep: true });
            Object.assign(got, res.summaries);
            pending.push(...res.pending);
        }
        if (Object.keys(got).length) await updatePack(pk => allPapers(pk).forEach(p => { if (got[p.id]) p.ai = got[p.id]; }));
        missing = pending.filter(p => !got[p]);
        if (missing.length) await sleep(3000);
    }
    patchJob({ summaries: [total - missing.length, total] });
}

// the PDFs of the chosen sections: asked for, then downloaded one by one as the server has them
async function pdfs(pack) {
    if (!pack.pdfs_on) return;
    const o = opts.get();
    const want = [];
    for (const [key] of PDF_SECTIONS) {
        if (!o[key]) continue;
        for (const s of pack.sections) if (s.key === key) want.push(...s.papers.map(p => p.id));
    }
    const pids = [...new Set(want)].slice(0, pack.pdf_max);
    // the whole set, even none: the server lets go of the rest, and so does the device
    const res = await api('/offline/pdfs', { pids: pids.join(',') }, { keep: true });
    if (res.left_out) patchJob({ note: `${res.left_out} PDFs left out: at most ${pack.pdf_max} at a time.` });
    const keep = new Set(pids);
    const leaving = [...(await pdfsOnDevice())].filter(([pid, kind]) => kind === 'full' && !keep.has(pid)).map(([pid]) => pid);
    // the light copies are made (on this device's processor) while the new PDFs download (the network):
    // neither waits for the other. a download that finds the device full waits for them (pdfLoop.freeing)
    const freeing = lighten(leaving, new Set(allPapers(pack).map(p => p.id)))
        .finally(() => { if (pdfLoop.freeing === freeing) pdfLoop.freeing = null; });
    pdfLoop.freeing = freeing;
    await Promise.all([freeing, pids.length ? downloadPdfs(pids) : null]);
}

// the full PDFs of papers that left the set: a light copy each if the paper is still in the pack
// (shrink.js; pdf-lib is loaded only now), else deleted; then the oldest light copies over LIGHT_BUDGET go
export async function lighten(pids, inPack) {
    const c = await caches.open(PACK);
    let shrinkPdf = null;
    for (const [i, pid] of pids.entries()) {
        const r = await c.match(pdfPath(pid));
        if (!r || !inPack.has(pid)) { await c.delete(pdfPath(pid)); continue; }
        patchJob({ light: { done: i, total: pids.length, step: '' } });
        const bytes = new Uint8Array(await r.arrayBuffer());
        let light = null, small = false;
        try {
            shrinkPdf = shrinkPdf || (await import('app/shrink')).shrinkPdf;
            const got = await shrinkPdf(bytes, { progress: t => patchJob({ light: { done: i, total: pids.length, step: t } }) });
            if (got === 'not smaller') small = true; // compact already: it is its own light copy, whatever its size
            else light = got;
        } catch (e) { /* kept as it is if it is small, else let go of */ }
        const out = light || bytes; // a light copy is kept even above shrink.js's TARGET: it never leaves anything out
        if (!light && !small && out.length > LIGHT_MAX_ONE) { await c.delete(pdfPath(pid)); continue; }
        try {
            await c.delete(pdfPath(pid)); // so the copy goes to the end of the order: the newest
            const headers = { 'Content-Type': 'application/pdf', 'Content-Length': String(out.length), [LIGHT]: String(out.length) };
            if (light) headers[PACKED] = '1';
            await c.put(pdfPath(pid), new Response(new Blob([out]), { headers }));
        } catch (e) { /* no room: it is gone, as it was before light copies */ }
    }
    if (pids.length) patchJob({ light: null });
    let total = 0;
    const copies = [];
    for (const k of await c.keys()) {
        const path = new URL(k.url).pathname;
        if (!path.startsWith('/offline/pdf/')) continue;
        // its paper left the pack altogether (unsaved): nothing would open it, so it goes
        if (!inPack.has(path.slice(13))) { await c.delete(k); continue; }
        const n = Number((await c.match(k)).headers.get(LIGHT) || 0);
        if (n) { copies.push([k, n]); total += n; }
    }
    for (const [k, n] of copies) { // oldest first
        if (total <= LIGHT_BUDGET) break;
        await c.delete(k);
        total -= n;
    }
}

// one PDF from the server into the pack, its progress told as it comes in; throws with what went wrong.
// ctl aborts it (a PDF no longer wanted, the pack removed); it also gives up after PDF_TIMEOUT
async function savePdf(c, pid, size, say, ctl) {
    const timer = setTimeout(() => { pdfLoop.timedOut = true; ctl.abort(); }, PDF_TIMEOUT);
    say(0, size || 0);
    try {
        // no-store: past sw.js, which would answer with the light copy on the device
        const r = await fetch(pdfPath(pid), { signal: ctl.signal, cache: 'no-store' });
        if (!r.ok) throw new Error(`the server answered ${r.status}`);
        const total = Number(r.headers.get('Content-Length')) || size || 0;
        const chunks = [];
        let got = 0, told = 0;
        const reader = r.body.getReader();
        for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            chunks.push(value);
            got += value.length;
            if (Date.now() - told > 400) { told = Date.now(); say(got, total); }
        }
        await c.put(pdfPath(pid), new Response(new Blob(chunks, { type: 'application/pdf' }), {
            headers: { 'Content-Type': 'application/pdf', 'Content-Length': String(got) },
        }));
    } finally {
        clearTimeout(timer);
    }
}

const pdfProblem = e =>
    e.name === 'QuotaExceededError' ? 'This device has no room left for this site: free some space, or choose fewer PDFs.'
    : e.name === 'AbortError' ? `A PDF took over ${PDF_TIMEOUT / 60000} minutes to download; the connection may be too slow. It is tried again.`
    : `A PDF couldn't be saved on this device (${e.message}). It is tried again.`;

// the one loop that downloads PDFs to the device. whoever wants PDFs (an update, the page picking up
// where the last visit stopped) only hands it the set it wants: the loop goes on with that, so no PDF
// is ever downloaded twice at once, and one already coming in is finished if it is still wanted (user:
// pressing "Update for offline" during a download looked like it broke it off; it used to start a second
// loop, which downloaded the PDF in flight once more)
const pdfLoop = { freeing: null, want: null, until: 0, running: null, current: null, ctl: null, wake: null, timedOut: false, tries: {} };

// asks the server how far these papers' PDFs are, every PDF_POLL ms, and copies the ready ones to the
// device, one at a time, until none is left (a PDF that fails DEVICE_TRIES times is given up).
// resolves once the loop has nothing left to do
export function downloadPdfs(pids) {
    pdfLoop.want = pids;
    pdfLoop.until = Date.now() + PDF_POLL_FOR;
    if (pdfLoop.current && !pids.includes(pdfLoop.current)) pdfLoop.ctl.abort();
    if (pdfLoop.wake) pdfLoop.wake();
    if (!pdfLoop.running) pdfLoop.running = runPdfs().finally(() => { pdfLoop.running = null; });
    return pdfLoop.running;
}

// the loop ends, the PDF coming in is let go of (the pack is being removed)
function stopPdfs() {
    pdfLoop.want = null;
    if (pdfLoop.ctl) pdfLoop.ctl.abort();
    if (pdfLoop.wake) pdfLoop.wake();
}

async function runPdfs() {
    const c = await caches.open(PACK);
    const tries = pdfLoop.tries;
    for (;;) {
        const pids = pdfLoop.want;
        if (!pids) return;
        const res = await api('/ui/offline/pdfs?pids=' + encodeURIComponent(pids.join(',')));
        if (pdfLoop.want !== pids) continue; // another set meanwhile: asked about that one
        const have = await pdfsOnDevice();
        const count = st => pids.filter(p => res.pdfs[p] === st).length;
        const full = p => have.get(p) === 'full'; // a light copy is replaced by the full PDF
        const due = p => res.pdfs[p] === 'ready' && !full(p) && (tries[p] || 0) < DEVICE_TRIES;
        const state = () => ({
            device: pids.filter(full).length, total: pids.length, waiting: count('waiting'),
            failed: count('failed'), stuck: pids.filter(p => res.pdfs[p] === 'ready' && !full(p) && tries[p] >= DEVICE_TRIES).length,
            wait: res.wait,
        });
        const todo = pids.filter(due);
        for (const pid of todo) {
            if (pdfLoop.want !== pids) break; // a new set: on with that one
            const size = (res.sizes || {})[pid];
            const st = state();
            patchJob({ pdfs: st, overall: { done: st.device, total: st.total, what: 'PDFs on this device' },
                step: 'Downloading PDFs to this device', file: { got: 0, total: size || 0 } });
            tries[pid] = (tries[pid] || 0) + 1;
            pdfLoop.current = pid; pdfLoop.ctl = new AbortController(); pdfLoop.timedOut = false;
            try {
                await savePdf(c, pid, size, (got, total) => patchJob({ file: { got, total } }), pdfLoop.ctl);
                have.set(pid, 'full');
                patchJob({ pdfError: '' });
            } catch (e) {
                if (e.name === 'AbortError' && !pdfLoop.timedOut) { tries[pid]--; continue; } // not wanted any more
                if (e.name === 'QuotaExceededError' && pdfLoop.freeing) { // light copies are still making room
                    await pdfLoop.freeing.catch(() => {});
                    tries[pid]--;
                    continue;
                }
                patchJob({ pdfError: pdfProblem(e) });
                if (e.name === 'QuotaExceededError') for (const p of pids) tries[p] = DEVICE_TRIES; // no use trying the rest
            } finally {
                pdfLoop.current = null;
            }
        }
        if (pdfLoop.want !== pids) continue; // a new set: on with that one at once
        const st = state();
        patchJob({ pdfs: st, overall: { done: st.device, total: st.total, what: 'PDFs on this device' }, file: null,
            step: st.waiting ? 'Waiting for the server to fetch the rest' : '' });
        await updatePack(pk => allPapers(pk).forEach(p => { if (res.pdfs[p.id] !== undefined) p.offline_pdf = res.pdfs[p.id]; }));
        if (!st.waiting && !pids.some(due)) { if (pdfLoop.want === pids) pdfLoop.want = null; return; }
        if (Date.now() > pdfLoop.until) {
            patchJob({ step: `The server hasn't got ${st.waiting} of the PDFs yet. “Update for offline” later asks again.` });
            pdfLoop.want = null;
            return;
        }
        // until the next look, or at once when a new set comes in
        await new Promise(r => { const t = setTimeout(r, PDF_POLL); pdfLoop.wake = () => { clearTimeout(t); r(); }; });
        pdfLoop.wake = null;
    }
}

async function removePack() {
    if (!hasCaches()) return;
    stopPdfs();
    // and the server stops fetching PDFs for a pack that is gone
    api('/offline/pdfs', { pids: '' }, { keep: true }).catch(() => {});
    await caches.delete(PACK);
    packStore.set(null);
    job.set(null);
}

// -----------------------------------------------------------------------------
// the page

const ago = t => {
    const s = Date.now() / 1000 - t;
    return s < 3600 ? Math.max(1, Math.round(s / 60)) + ' min ago' : s < 86400 * 2 ? Math.round(s / 3600) + ' h ago' : Math.round(s / 86400) + ' days ago';
};
const kinds = (m, kind) => [...m.values()].filter(k => k === kind).length;
const mb = n => (n / 1e6 < 10 ? (n / 1e6).toFixed(1) : Math.round(n / 1e6)) + ' MB';

// what an update is doing: a line saying what, a bar for the work as a whole (PDFs on the device of
// those wanted, or thumbnails, light copies) and one for the PDF coming in (user: "two progress bars")
const Bar = ({ value, max, label }) => html`<div class="pack-bar">
    <progress value=${max ? value : undefined} max=${max || 1} aria-label=${label}></progress>
    <span class="muted small">${label}</span>
</div>`;

const Progress = ({ j }) => {
    if (!j) return null;
    const p = j.pdfs, o = j.overall, f = j.file;
    const busy = j.running || f || j.light || (p && p.waiting);
    return html`<div class="pack-progress" role="status">
        ${j.step ? html`<div>${busy ? html`<span class="pack-dot" aria-hidden="true"></span>` : null}${j.step}${j.auto && j.running ? ' (updating on its own)' : ''}</div>` : null}
        ${o && busy ? html`<${Bar} value=${o.done} max=${o.total} label=${`${o.done} of ${o.total} ${o.what}`} />` : null}
        ${f ? html`<${Bar} value=${f.got} max=${f.total} label=${`this PDF: ${f.total ? `${mb(f.got)} of ${mb(f.total)}` : mb(f.got)}`} />` : null}
        ${j.light ? html`<div class="muted small">Meanwhile, making light copies of PDFs you no longer need in full: ${j.light.done + 1} of ${j.light.total}${j.light.step ? ` (${j.light.step})` : ''}</div>` : null}
        ${j.summaries && j.summaries[0] < j.summaries[1] ? html`<div class="muted small">AI summaries: ${j.summaries[0]} of ${j.summaries[1]} ready</div>` : null}
        ${p && (p.waiting || p.failed || p.stuck) ? html`<div class="muted small">
            ${[p.waiting ? `${p.waiting} PDFs still being fetched by the server (about ${Math.max(1, Math.round(p.wait / 60))} min: arXiv wants one request every 15 s)` : '',
               p.failed ? `${p.failed} not available` : '',
               p.stuck ? `${p.stuck} couldn't be saved here (Update tries again)` : ''].filter(Boolean).join('; ')}.
            ${p.waiting ? ' Whatever is ready comes onto the device while the site is open.' : ''}</div>` : null}
        ${j.pdfError ? html`<p class="form-error">${j.pdfError}</p>` : null}
        ${j.note ? html`<div class="muted small">${j.note}</div>` : null}
        ${j.error ? html`<p class="form-error">${j.error}</p>` : null}
    </div>`;
};

// the top of the page. before the first pack: what it is for, and the button. after: one status line, the
// progress, Update, and the settings folded away (user: the page was mostly this card on a phone, the
// papers far below)
const Prepare = ({ pack, onDevice }) => {
    const j = job.use();
    const o = opts.use();
    const [usage, setUsage] = useState(null);
    useEffect(() => {
        if (navigator.storage && navigator.storage.estimate) navigator.storage.estimate().then(e => setUsage(e.usage)).catch(() => {});
    }, [pack, onDevice.size]);
    const running = j && j.running;
    const full = kinds(onDevice, 'full'), light = kinds(onDevice, 'light');
    // counted by paper (user: "64 papers · 60 PDFs · 15 light copies" didn't add up): the light copies are mostly
    // of saved papers that have left the lists, so the line says which papers have which
    const main = pack ? mainPapers(pack).map(p => p.id) : [];
    const mainSet = new Set(main);
    const withPdf = main.filter(p => onDevice.has(p)).length;
    const mainLight = main.filter(p => onDevice.get(p) === 'light').length;
    const older = [...onDevice.keys()].filter(p => !mainSet.has(p)).length;
    const settings = html`
        ${pack && pack.pdfs_on === false ? null : html`
        <fieldset class="pack-pdfs" title="the PDFs of these lists are downloaded to this device">
            <legend>PDFs for</legend>
            ${PDF_SECTIONS.map(([k, label]) => html`<label key=${k} class="check"><input type="checkbox" checked=${o[k]}
                onChange=${e => setOpt(k, e.target.checked)} /> ${label}</label>`)}
            <span class="hint">at most ${pack ? pack.pdf_max : 60} at a time; papers you've read leave the device when you update, making room; arXiv is asked for one every 15 s, so many take a while</span>
        </fieldset>`}
        <p class="hint">Tip: add this site to your home screen, so the browser keeps the papers (Safari deletes a site's data
            after a week unused otherwise). The server keeps the PDFs ${pack ? pack.keep_days : 7} days, for you only.</p>`;
    const update = html`<button class="btn btn-primary" disabled=${running} onClick=${() => getReady(false)}
        title=${pack ? "fetch your latest lists now, and the PDFs and summaries not on this device yet; downloads under way carry on, nothing is fetched twice"
            : 'fetch the papers, their summaries and PDFs onto this device'}>${running ? 'Updating…' : pack ? 'Update now' : 'Get ready for offline'}</button>`;
    if (!pack) {
        return html`<section class="card pack-prepare">
            <h2>Reading offline</h2>
            <p>Before a flight, get your papers onto this device: what is in To read, your latest digest and the best of For you,
                with their AI summaries and PDFs. They open here without a network; votes, read marks and notes you make
                offline are sent once you are back online. Once they are here, they are kept up to date whenever you open
                the site online.</p>
            ${settings}
            <div class="pack-actions">${update}</div>
            <${Progress} j=${j} />
        </section>`;
    }
    const status = [
        `${main.length} papers, ${withPdf === main.length ? 'all' : withPdf} with their PDF${mainLight ? ` (${mainLight} as light copies)` : ''}`,
        older ? `${older} more PDF${older === 1 ? '' : 's'} of papers you're done with, as light copies` : '',
        usage ? mb(usage) : '',
    ].filter(Boolean).join(' · ');
    return html`<section class="card pack-prepare pack-compact">
        <div class="pack-head">
            <div>
                <h2>Reading offline</h2>
                <div class="muted small" title=${`the papers of your lists (To read, the digest, For you) and their PDFs: at most ${pack.pdf_max} PDFs in full; a PDF whose paper you've read or that left the digest is kept as a light copy (smaller: worse images, nothing left out) while the paper is still saved, up to ${mb(LIGHT_BUDGET)}${full + light ? `; ${full} in full, ${light} light in all` : ''}`}>
                    On this device: ${status}</div>
                <div class="muted small" title=${`kept up to date on its own when you open the site online and the papers are over ${AUTO_UPDATE_S / 3600} hours old (not on a connection set to save data)`}>
                    Updated ${ago(pack.made)}; updates on its own every ${AUTO_UPDATE_S / 3600} h while you're online</div>
            </div>
            ${update}
        </div>
        <${Progress} j=${j} />
        <details class="pack-settings">
            <summary title="which PDFs to keep on this device, and removing everything">Settings</summary>
            ${settings}
            <button class="btn" disabled=${running} onClick=${() => confirm('Remove the papers and PDFs from this device?') && removePack()}
                title="frees the space on this device; nothing on your account changes">Remove from this device</button>
        </details>
    </section>`;
};

// a card whose PDF is on the device: its title and pdf link open that copy, its site gets a link of its own
export const readerPath = pid => '/read?pid=' + encodeURIComponent(pid);
const onDeviceCard = p => ({ ...p, url: readerPath(p.id), pdf: pdfPath(p.id), source_url: p.url });

// what a paper cites, from the pack: the ones with a known id can be saved to a tag (then they are in
// To read), offline too: /add for papers the site has, /import (it fetches the paper) for the others
export const refTag = store(''); // the tag cited papers are saved to, as last chosen

// the tag a cited paper of p goes to: the one last chosen, else the list's, else one p is in
export const refTagFor = (chosen, tags, tag, p) =>
    tags.includes(chosen) ? chosen : (tag && tags.includes(tag) ? tag : '') || ((p && p.utags) || []).find(t => tags.includes(t)) || tags[0] || '';

// saves a cited paper ({id, here}) to a tag: /add if the site has it, else /import (which fetches it);
// offline both wait in lib.js's queue. resolves to a note to show ('' if none), throws with the reason
export async function saveRef(r, tag) {
    const res = r.here ? await tagRequest('/add/' + r.id + '/' + encodeURIComponent(tag))
        : await api('/import', { text: r.id, tag });
    const got = res && res.results && res.results[0];
    if (got && (!got.pid || !/already here|added from/.test(got.status))) throw new Error(got.status); // not found, over the limit
    await updatePack(pack => allPapers(pack).forEach(q => (q.refs || []).forEach(x => {
        if (x.id === r.id && !(x.saved || []).includes(tag)) x.saved = [...(x.saved || []), tag];
    })));
    return typeof res === 'string' && res.includes('kept on this device') ? 'sent when you are back online' : '';
}

// the paper in the pack, from its first list
export const packPaper = (pack, pid) => (pack ? allPapers(pack).find(p => p.id === pid) : null) || null;
const PackRefs = ({ p, tag, tags, canEdit }) => {
    const [open, setOpen] = useState(false);
    const chosen = refTag.use();
    const refs = p.refs || [];
    if (!refs.length) return null;
    const to = refTagFor(chosen, tags, tag, p);
    return html`<div class="pack-refs">
        <button class="linkbtn" aria-expanded=${open} onClick=${() => setOpen(!open)}
                title="the papers this one cites; save the ones you want to read to a tag, offline too">
            ${open ? '▾' : '▸'} References (${refs.length})</button>
        ${open ? html`
        ${canEdit && to ? html`<div class="pack-refs-to">
            <label title="the tag “+ Save” puts a cited paper in; it then shows in To read">Save to
                <select value=${to} onChange=${e => refTag.set(e.target.value)}>
                    ${tags.map(t => html`<option key=${t} value=${t}>${t}</option>`)}
                </select></label>
            <span class="hint">saved papers go to To read; offline, they are sent when you're back online</span>
        </div>` : null}
        <ol class="pack-refs-list">${refs.map((r, i) => html`<${PackRef} key=${i} r=${r} to=${to} canEdit=${canEdit && to} />`)}</ol>` : null}
    </div>`;
};

const PackRef = ({ r, to, canEdit }) => {
    const [saved, setSaved] = useState(r.saved || []);
    const [msg, setMsg] = useState('');
    const save = async () => {
        const tag = to;
        setSaved(s => [...s, tag]);
        setMsg('');
        try {
            setMsg(await saveRef(r, tag));
        } catch (e) {
            setSaved(s => s.filter(t => t !== tag));
            setMsg(e.message);
        }
    };
    const title = r.url ? html`<a href=${r.url}>${r.title}</a>` : r.title;
    return html`<li>
        ${title}${r.id ? html` <span class="muted">${r.id}</span>` : null}
        ${saved.length ? html` <span class="pack-ref-saved" title="saved to these tags of yours">✓ ${saved.join(', ')}</span>` : null}
        ${canEdit && r.id && !saved.includes(to) ? html` <button class="btn btn-small" onClick=${save}
                title=${'save it to ' + to + (r.here ? '' : '; the site fetches the paper first')}>+ Save</button>` : null}
        ${!r.id ? html` <span class="muted" title="no arXiv or proceedings id was found for this reference">(not on a site we know)</span>` : null}
        ${msg ? html` <span class="muted">${msg}</span>` : null}
    </li>`;
};

const PackPaper = ({ p, tag, onDevice, tags, canEdit }) => html`<div class="pack-paper">
    ${onDevice.get(p.id) === 'full' ? html`<a class="btn btn-small btn-primary pack-read" href=${readerPath(p.id)}
            title="the PDF, from this device; tap a citation in it to see the reference and save it to a tag">📄 Read the PDF</a>`
        : onDevice.get(p.id) === 'light' ? html`<a class="btn btn-small pack-read" href=${readerPath(p.id)}
            title="kept small to save space on this device: every page, with lower-quality images and standard fonts for the text">📄 Read the PDF (light copy)</a>`
        : null}
    ${onDevice.has(p.id) ? html`<span class="pack-read-more">
        <a href=${pdfPath(p.id)} target="_blank" rel="noopener" title="the same PDF in your browser's own PDF viewer (citations can't be saved there)">browser viewer</a>
        <${CopyLink} href=${readerPath(p.id)} label="copy link" className="linkbtn"
            title="copy a link to this PDF in the reader; it opens for you only (the PDF is on your devices, not public)" />
    </span>`
        : p.offline_pdf === 'waiting' ? html`<span class="pack-pdf muted">PDF on its way to this device…</span>`
        : p.offline_pdf === 'failed' ? html`<span class="pack-pdf muted">no PDF for offline (the server couldn't get it)</span>` : null}
    <${Paper} paper=${onDevice.has(p.id) ? onDeviceCard(p) : p} quickTag=${tag || undefined} />
    <${PackRefs} p=${p} tag=${tag} tags=${tags || []} canEdit=${canEdit} />
</div>`;

const PackSection = ({ s, onDevice, order, page, alone }) => {
    const [open, setOpen] = useState(!s.extra || alone);
    return html`<section class="pack-section">
        <h2 class="pack-heading"><button class="linkbtn" aria-expanded=${open} onClick=${() => setOpen(!open)}>
            ${open ? '▾' : '▸'} ${s.title}</button> <span class="muted">${s.papers.length}</span></h2>
        ${s.extra && !open ? html`<p class="hint pack-extra-hint">Kept for searching: no PDFs or thumbnails.</p>` : null}
        ${open ? html`<div class="rel_papers">${sorted(s.papers, order, onDevice).map(p => html`<${PackPaper} key=${p.id} p=${p} tag=${s.tag}
            onDevice=${onDevice} tags=${page.userTags} canEdit=${page.canEdit} />`)}</div>` : null}
    </section>`;
};

// the order within each list. 'here': what can be read on this device first (the full PDF, then a
// light copy, then the rest), otherwise as the site had it: To read and Saved newest first, the
// digest and For you best first. 'cited': by the papers' citations on this site (cites, on every
// card; ties stay as on the site)
const ORDERS = [
    ['here', 'PDF on this device first', 'papers you can read here, without a network, come first; otherwise as on the site'],
    ['site', 'As on the site', 'To read and Saved newest first, the digest and For you best match first'],
    ['newest', 'Newest papers first', 'by the date of the paper'],
    ['cited', 'Most cited first', 'by how many papers cite it (❝ on the card), of all whose references this site has read'],
];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const paperDate = p => { // "Nov 25 2026"
    const m = String(p.time || '').match(/^(\w{3}) (\d+) (\d{4})/);
    return m ? Number(m[3]) * 10000 + (MONTHS.indexOf(m[1]) + 1) * 100 + Number(m[2]) : 0;
};
function sorted(papers, order, onDevice) {
    const key = order === 'here' ? p => ({ full: 0, light: 1 })[onDevice.get(p.id)] ?? 2
        : order === 'newest' ? p => -paperDate(p)
        : order === 'cited' ? p => -(p.cites || 0) : null;
    if (!key) return papers;
    return papers.map((p, i) => [key(p), i, p]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(x => x[2]);
}
const ORDER_KEY = 'resanity-pack-order';
const packOrder = store((() => { try { return localStorage.getItem(ORDER_KEY) || 'here'; } catch (e) { return 'here'; } })());
const setOrder = o => { packOrder.set(o); try { localStorage.setItem(ORDER_KEY, o); } catch (e) { /* not remembered */ } };

// the lists of the pack as tabs; the address picks the first one (/digest: the digest)
const VIEWS = [['all', 'Everything'], ['toread', 'To read'], ['digest', 'Digest'], ['foryou', 'For you'], ['saved', 'Saved']];
const VIEW_TIPS = {
    all: 'every list on this device', toread: 'saved papers not marked as read', digest: 'your latest digest, as it was sent',
    foryou: 'the best new papers for your tags', saved: 'your other saved papers, read ones too: no PDFs or thumbnails',
};
const viewOf = path => (path === '/digest' ? 'digest' : 'all');

// one tag's papers: its digest section, and in the other lists the papers saved to it (For you's
// papers aren't saved anywhere, so it has none)
const TAG_KEY = 'resanity-pack-tag';
const packTag = store((() => { try { return localStorage.getItem(TAG_KEY) || ''; } catch (e) { return ''; } })());
const setPackTag = t => { packTag.set(t); try { localStorage.setItem(TAG_KEY, t); } catch (e) { /* not remembered */ } };
const ofTag = (sections, tag) => sections
    .map(s => (s.tag ? (s.tag === tag ? s : null) : { ...s, papers: s.papers.filter(p => (p.utags || []).includes(tag)) }))
    .filter(s => s && s.papers.length);

const PackLists = ({ pack, onDevice, page }) => {
    const url = location.use();
    const [view, setView] = useState(viewOf(url.pathname));
    useEffect(() => setView(viewOf(url.pathname)), [url.pathname]);
    const order = packOrder.use();
    const tags = [...new Set([...(pack.tags || []), ...pack.sections.map(s => s.tag).filter(Boolean)])].sort();
    const chosen = packTag.use();
    const tag = tags.includes(chosen) ? chosen : '';
    const sections = tag ? ofTag(pack.sections, tag) : pack.sections;
    const count = key => unique(sections.filter(s => s.key === key).flatMap(s => s.papers)).length;
    const shown = sections.filter(s => view === 'all' || s.key === view);
    return html`<div class="pack-lists">
        <div class="tabrow">
            <nav class="tabs pack-tabs" aria-label="lists on this device">
                ${VIEWS.filter(([k]) => k === 'all' || count(k)).map(([k, label]) => html`<button key=${k} type="button"
                    aria-pressed=${view === k} class=${view === k ? 'active' : ''} title=${VIEW_TIPS[k]}
                    onClick=${() => setView(k)}>${label}${k === 'all' ? '' : ` (${count(k)})`}</button>`)}
            </nav>
            <label class="window" title=${ORDERS.find(o => o[0] === order)?.[2]}>
                <select aria-label="order" value=${order} onChange=${e => setOrder(e.target.value)}>
                    ${ORDERS.map(([k, label]) => html`<option key=${k} value=${k}>${label}</option>`)}
                </select>
            </label>
            ${tags.length > 1 ? html`<label class="window" title="only one tag's papers: its digest, and the papers saved to it">
                <select aria-label="tag" value=${tag} onChange=${e => setPackTag(e.target.value)}>
                    <option value="">All tags</option>
                    ${tags.map(t => html`<option key=${t} value=${t}>${t}</option>`)}
                </select>
            </label>` : null}
        </div>
        <p class="hint pack-order-hint">${ORDERS.find(o => o[0] === order)?.[2]}${view === 'digest' && pack.digest_time
            ? `. Your digest of ${pack.digest_time}: 👍 👎 😐 work offline too and are sent when you're back online.` : '.'}</p>
        ${tag && !shown.length ? html`<p class="muted">Nothing of ${tag} here${view === 'foryou' ? ' (For you isn\'t sorted by tag)' : ''}.
            <button class="linkbtn" onClick=${() => setPackTag('')}>Show all tags</button></p>`
        : view === 'digest' && !count('digest') ? html`<p class="muted">There was no digest when this device got its papers.</p>` : null}
        ${shown.map(s => html`<${PackSection} key=${view + s.key + s.title} s=${s} onDevice=${onDevice} order=${order} page=${page}
            alone=${view !== 'all'} />`)}
    </div>`;
};

// searching the pack, without a network: like the site's search, every word the query has (at a
// word's start, stopwords left out), best where it is in the title, the note or the authors
const SEARCH_SHOW = 50;
const WORD_RE = /[\p{L}\p{N}]+/gu;
const FIELDS = [
    [p => p.title, 4], [p => p.note, 4], [p => p.authors, 3], [p => p.id, 3],
    [p => (p.ai ? [p.ai.problem, p.ai.approach, p.ai.result, p.ai.caveat].join(' ') : ''), 1], [p => p.summary, 1],
];
const esc = w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const wordRe = w => new RegExp('(?<![\\p{L}\\p{N}])' + esc(w) + (w.length < 3 ? '(?![\\p{L}\\p{N}])' : ''), 'iu');

export function searchPack(pack, q) {
    const stop = new Set(pack.stopwords || []);
    const words = (String(q).toLowerCase().match(WORD_RE) || []).slice(0, 8);
    const terms = words.map(w => [w, stop.has(w)]);
    let need = [...new Set(words.filter(w => !stop.has(w)))];
    if (!need.length) need = [...new Set(words)];
    if (!need.length) return { papers: [], terms };
    const res = need.map(wordRe);
    const seen = new Set(), found = [];
    pack.sections.forEach(s => s.papers.forEach((p, i) => {
        if (seen.has(p.id)) return;
        seen.add(p.id);
        const texts = FIELDS.map(([f, w]) => [String(f(p) || ''), w]);
        let score = 0;
        for (const re of res) {
            const hits = texts.filter(([t]) => re.test(t));
            if (!hits.length) return;
            score += Math.max(...hits.map(([, w]) => w));
        }
        found.push({ p, tag: s.tag, score, order: found.length });
    }));
    found.sort((a, b) => b.score - a.score || a.order - b.order);
    return { papers: found, terms };
}

const PackSearch = ({ pack, onDevice, page, children }) => {
    const [q, setQ] = useState('');
    const [all, setAll] = useState(false);
    const field = useRef(null);
    useEffect(() => {
        const d = takeDraft(); // typed in the live site's box as the network went
        if (d) { field.current.value = d.text; setQ(d.text); placeCursor(field.current, d); }
        return () => keepDraft(field.current);
    }, []);
    const res = q.trim() ? searchPack(pack, q) : null;
    const shown = res ? (all ? res.papers : res.papers.slice(0, SEARCH_SHOW)) : [];
    return html`<div class="pack-search">
        <input class="form-control" type="search" ref=${field} value=${q} placeholder="Search the papers on this device"
            aria-label="search the papers on this device" title="titles, authors, abstracts, AI summaries and your notes; works offline"
            onInput=${e => { setQ(e.target.value); setAll(false); }} onKeyDown=${e => { if (e.key === 'Escape') setQ(''); }} />
        ${res ? html`<p class="muted pack-search-count">${res.papers.length ? `${res.papers.length} of the ${new Set(allPapers(pack).map(p => p.id)).size} papers on this device match` : 'No paper on this device matches.'}</p>
            <${Page.Provider} value=${{ ...page, hl: matcher(res.terms) }}>
                <div class="rel_papers">${shown.map(r => html`<${PackPaper} key=${r.p.id} p=${r.p} tag=${r.tag} onDevice=${onDevice}
                    tags=${page.userTags} canEdit=${page.canEdit} />`)}</div>
            </${Page.Provider}>
            ${res.papers.length > shown.length ? html`<button class="btn" onClick=${() => setAll(true)}>Show all ${res.papers.length}</button>` : null}` : children}
    </div>`;
};

export const OfflinePage = () => {
    const m = me.use();
    const isOffline = offline.use();
    const pack = packStore.use();
    const j = job.use();
    const n = unsynced.use();
    const [onDevice, setOnDevice] = useState(new Map());
    useEffect(() => {
        if (pack === undefined) readPack().then(p => packStore.set(p));
    }, []);
    useEffect(() => {
        if (pack === undefined) return;
        pdfsOnDevice().then(setOnDevice);
        pageReady();
        // an old pack is updated (autoUpdate); else PDFs that were still being fetched are downloaded now
        // (and ready ones that didn't make it to the device yet), handed to the one download loop
        if (pack && !isOffline && !(j && j.running) && !(j && j.resumed) && m.user) {
            patchJob({ resumed: true });
            if (Date.now() / 1000 - pack.made >= AUTO_UPDATE_S) { autoUpdate(); return; }
            if (pdfLoop.running) return;
            pdfsOnDevice().then(have => {
                const left = allPapers(pack)
                    .filter(p => p.offline_pdf === 'waiting' || (p.offline_pdf === 'ready' && have.get(p.id) !== 'full'))
                    .map(p => p.id);
                if (left.length) return downloadPdfs(left);
            }).catch(e => patchJob({ pdfError: e.message }));
        }
    }, [pack, j && j.pdfs && j.pdfs.device]);

    if (!hasCaches()) {
        return html`<div class="page"><section class="card"><h2>Reading offline</h2>
            <p>This browser can't keep pages for offline use (it needs https and a current browser).</p></section></div>`;
    }
    if (!m.user && !isOffline) {
        return html`<div class="page"><section class="card"><h2>Reading offline</h2>
            <p><a href="/profile">Log in</a> to keep your papers on this device for reading offline.</p></section></div>`;
    }
    const page = { rank: 'offline', tags: '', viewing: false, owner: '', canEdit: canEdit(m), userTags: (pack && pack.tags) || [] };
    return html`<div class="page pack-page">
        ${isOffline ? html`<section class="card pack-offline" role="status">
            <b>You're offline.</b> ${pack ? html`These are the papers on this device, from ${ago(pack.made)}.` : "There are no papers on this device: get them ready next time you're online."}
            ${n ? html` ${n} change${n > 1 ? 's' : ''} (votes, read marks, notes) will be sent when you're back online.` : null}
            ${' '}<button class="linkbtn" onClick=${() => refreshMe().then(() => { offline.set(false); flushChanges(); }).catch(() => {})}
                    title="look whether the server can be reached again">Try to connect</button>
        </section>` : html`<${Prepare} pack=${pack} onDevice=${onDevice} />`}
        ${pack ? html`<${PackSearch} pack=${pack} onDevice=${onDevice} page=${page}>
            <${Page.Provider} value=${page}>
                <${PackLists} pack=${pack} onDevice=${onDevice} page=${page} />
            </${Page.Provider}>
        </${PackSearch}>` : null}
    </div>`;
};
