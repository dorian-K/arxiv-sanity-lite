// the citation graph (/graph?pid=). What a reader wants from it, and so what it is built around:
// what to read first to understand a paper (its foundations: what it and its neighbours keep citing),
// what came after it (papers citing it, or newer ones alike in content, since a recent paper has
// barely been cited yet), and its siblings (papers sharing its references, or its content without
// a citation between them). Those three are the lenses of the side panel; the graph is the map
// they are shown on: the papers a lens picks are lit and numbered, the rest fade.
// Drawn as a river of time: every paper sits near its year, oldest
// on the left, so a paper's references lie to its left and the papers citing it to its right, and
// an area's foundations collect on the left as it is explored. Papers many others here cite grow.
// Hovering traces a paper's lineage (everything it builds on and everything building on it).
// Clicking a paper whose references are known spreads them out; one that hasn't been read is asked
// for (/graph/analyze) and spreads out once the server has read it. Height is topic: the main
// direction in which the embeddings of the paper's neighbourhood differ, so threads of related work
// form bands. Faint "ghosts" are the papers closest in content to the selected one that no
// citation links to it (/ui/graph/alike): related work it missed, or that missed it. A force layout in SVG, no library
import { html, useState, useEffect, useRef, me, api, location, navigate, Err, costly } from 'app/lib';
import { MathText } from 'app/math';
import { paintEdges } from 'app/graph-edges';

const YEAR_GAP = 120; // graph units between two years that have papers
const TOPIC_GAP = 150; // graph units per standard deviation on the topic axis
const INFLUENCE_PULL = 0.06; // how hard the most cited paper is pulled to the middle height (its topic pulls 0.03)
const REACH = 200; // graph units: papers further apart don't push each other
const POLL = 6000; // ms between looks at papers waiting to be read
const SECONDS_PER_PAPER = 60; // enrich_daemon.py: up to three requests to arxiv.org, 20 s apart

// the graph's state outside Preact: positions change every frame
export class Graph {
    constructor(root, seed = root) {
        this.root = root;
        // a random draw of its own, seeded by the graph's address: the same address lays out the same way
        this.random = seeded(seed);
        this.spread = 1; // the spacing slider: every height of the layout times this (time keeps its width)
        this.nodes = new Map(); // id -> {id, title, ..., x, y, vx, vy, expanded, born}
        this.edges = new Map(); // 'a>b' -> [a, b, born]: a cites b
        this.alpha = 1;
        this.years = [];
        this.yearW = new Map();
    }

    // a response of /ui/graph: new papers sprout from the one they came from
    merge(res, from) {
        const origin = this.nodes.get(from) || { x: 0, y: 0 };
        for (const n of res.nodes) {
            const old = this.nodes.get(n.id);
            if (old) Object.assign(old, n, { expanded: old.expanded, ghost: false });
            else this.place(n, origin, false);
        }
        const now = performance.now();
        for (const [a, b] of res.edges) if (!this.edges.has(a + '>' + b)) this.edges.set(a + '>' + b, [a, b, now]);
        this.edgesAt = now;
        const self = this.nodes.get(res.pid); // none on a tag's graph
        if (self) { self.expanded = true; self.ghost = false; }
        this.layoutYears();
        this.alpha = Math.max(this.alpha, 0.9);
    }

    place(n, origin, ghost) {
        const y = n.topic !== undefined ? n.topic * TOPIC_GAP * this.spread : origin.y;
        this.nodes.set(n.id, { ...n, ghost, x: origin.x + (this.random() - 0.5) * 60, y: y + (this.random() - 0.5) * 30, vx: 0, vy: 0, born: performance.now() });
    }

    // the papers alike to one paper (/ui/graph/alike) float around it as ghosts, replacing the last
    // paper's; those already on the graph for real stay as they are
    setGhosts(of, list) {
        for (const [id, n] of this.nodes) if (n.ghost) this.nodes.delete(id);
        const origin = this.nodes.get(of) || { x: 0, y: 0 };
        for (const n of list) if (!this.nodes.has(n.id)) this.place(n, origin, true);
        this.layoutYears();
        this.alpha = Math.max(this.alpha, 0.5);
    }

    // the spacing slider: the papers move apart (or together) up and down at once, and settle from there
    setSpread(s) {
        const f = s / this.spread;
        this.spread = s;
        for (const n of this.nodes.values()) n.y *= f;
        this.alpha = Math.max(this.alpha, 0.4);
    }

    // years with papers side by side (gaps in time take no room), each as wide as it is crowded
    layoutYears() {
        const count = new Map();
        for (const n of this.nodes.values()) if (n.year) count.set(n.year, (count.get(n.year) || 0) + 1);
        this.years = [...count.keys()].sort();
        this.yearW = new Map(this.years.map(y => [y, YEAR_GAP * Math.max(1, Math.sqrt(count.get(y) / 5))]));
        this.yearC = new Map();
        let x = 0;
        for (const y of this.years) { this.yearC.set(y, x + this.yearW.get(y) / 2); x += this.yearW.get(y); }
        for (const y of this.years) this.yearC.set(y, this.yearC.get(y) - x / 2);
    }

    // keeps a paper inside its year's band (bands are as wide as their year is crowded, see layoutYears)
    inYear(n) {
        if (!this.yearC || !this.yearC.has(n.year)) return;
        const yx = this.yearC.get(n.year), half = Math.max(0, this.yearW.get(n.year) / 2 - 6);
        n.x = Math.max(yx - half, Math.min(yx + half, n.x));
    }

    // the middle of a year's band (a paper without a year goes in the middle of all)
    yearX(year) {
        return this.yearC && this.yearC.has(year) ? this.yearC.get(year) : 0;
    }

    // how often each paper is cited here, and who cites whom
    // edges are only ever added, so their count says whether the stats (and the reach sets made from
    // them) are still those of the graph: the layout asks every frame, the page every render
    stats() {
        if (this._stats && this._stats.n === this.edges.size) return this._stats;
        const cited = new Map(), out = new Map(), inn = new Map();
        for (const [a, b] of this.edges.values()) {
            cited.set(b, (cited.get(b) || 0) + 1);
            if (!out.has(a)) out.set(a, []);
            out.get(a).push(b);
            if (!inn.has(b)) inn.set(b, []);
            inn.get(b).push(a);
        }
        this._stats = { cited, out, inn, n: this.edges.size, reach: new Map() };
        return this._stats;
    }

    // what is reachable from a paper by citations (dir: 'out' what it builds on, 'inn' what came of it)
    reach(start, dir) {
        const st = this.stats(), key = dir + '\n' + start;
        if (!st.reach.has(key)) st.reach.set(key, reach(start, st[dir]));
        return st.reach.get(key);
    }

    // one step of the layout: each paper is pulled to its year, papers push each other apart
    // vertically, and citations pull related papers to similar heights.
    // both the push and the collisions reach only a short way, so they are worked out between papers in
    // neighbouring cells of a grid (near-linear, where all pairs took a second a frame on 3000 papers)
    // push apart any two papers whose dots overlap, whatever the forces say: no paper may hide another
    collide(ns, rs, cell) {
        for (let pass = 0; pass < 2; pass++) {
            nearPairs(ns, cell, (a, b, i, j) => {
                const min = rs[i] + rs[j];
                let dx = a.x - b.x, dy = a.y - b.y;
                if (Math.abs(dx) > min || Math.abs(dy) > min) return;
                let d = Math.hypot(dx, dy);
                if (d >= min) return;
                if (d < 0.01) { dx = this.random() - 0.5; dy = this.random() - 0.5; d = Math.hypot(dx, dy); }
                const push = (min - d) / d / 2; // half each, mostly sideways in time, a bit in topic
                a.x += dx * push; a.y += dy * push * 0.7;
                b.x -= dx * push; b.y -= dy * push * 0.7;
                // sideways only inside their years: whatever the band's edge takes back is made up in height
                this.inYear(a); this.inYear(b);
                const ex = a.x - b.x, ey = a.y - b.y, left = min - Math.hypot(ex, ey);
                if (left > 0) {
                    const sy = ey === 0 ? (this.random() < 0.5 ? -1 : 1) : Math.sign(ey);
                    const need = Math.sqrt(Math.max(0, min * min - ex * ex)) - Math.abs(ey); // the height that clears them
                    a.y += (sy * need) / 2; b.y -= (sy * need) / 2;
                }
            });
        }
    }

    tick(dragging, cited) {
        if (this.alpha < 0.005) return false;
        const ns = [...this.nodes.values()];
        const k = this.alpha;
        // the push works out as if heights were divided by the spacing, then puts them back: the same
        // layout, stretched up and down (the slider; the dots stay as big)
        const s = this.spread;
        const rs = ns.map(n => (n.ghost ? 7 : radius(n.id, cited, n.id === this.root)) + 5); // once, not per pair
        // a cell is as wide as the furthest either force reaches (the push: 1.5 years sideways, 200 units, taller when stretched)
        const cell = Math.max(REACH * Math.max(1, s), 2 * Math.max(0, ...rs));
        nearPairs(ns, cell, (a, b) => {
            let dx = a.x - b.x;
            if (Math.abs(dx) > 1.5 * YEAR_GAP) return;
            if (Math.abs(dx) < 0.5) dx = this.random() - 0.5;
            let dy = (a.y - b.y) / s;
            if (Math.abs(dy) < 0.5) dy = this.random() - 0.5;
            const d2 = dx * dx + dy * dy;
            if (d2 > REACH * REACH) return;
            const f = (700 * k) / Math.max(d2, 30);
            // twice as hard sideways: a crowded year spreads out along time rather than into a tall column
            a.vx += 2 * dx * f; a.vy += dy * s * f;
            b.vx -= 2 * dx * f; b.vy -= dy * s * f;
        });
        for (const [ia, ib] of this.edges.values()) {
            const a = this.nodes.get(ia), b = this.nodes.get(ib);
            const dy = b.y - a.y;
            a.vy += dy * 0.012 * k; b.vy -= dy * 0.012 * k;
        }
        // the papers much cited here (and the paper itself) are pulled to the middle: to the graph's middle
        // height and their year's middle, more the more they are cited, so the landmarks stand in one row
        // across the middle and the rest spreads around them (user request: the graph was hard to read)
        let most = 1;
        for (const c of cited.values()) if (c > most) most = c;
        for (const n of ns) {
            const yx = this.yearX(n.year);
            const c = n.ghost ? 0 : n.id === this.root ? most : cited.get(n.id) || 0;
            const w = c >= 2 ? Math.sqrt(c / most) : 0; // 0..1
            n.vx += (yx - n.x) * (0.006 + 0.02 * w) * k; // the year is a suggestion: a gentle pull, so crowded years spread sideways
            if (n.topic !== undefined) n.vy += (n.topic * TOPIC_GAP * s - n.y) * 0.03 * k; // its topic's height
            else n.vy -= n.y * 0.004 * k;
            n.vy -= n.y * INFLUENCE_PULL * w * k;
            if (n === dragging) { n.vx = 0; n.vy = 0; continue; }
            n.vx *= 0.6; n.vy *= 0.6;
            n.x += n.vx; n.y += n.vy;
        }
        this.collide(ns, rs, cell);
        // every paper inside its own year's band, after the collisions too (they used to push papers across
        // it, and the band let them 0.3 years into the next: 2024 papers showed left of 2023 ones)
        for (const n of ns) if (n !== dragging) this.inYear(n);
        this.alpha *= 0.985;
        this.version = (this.version || 0) + 1; // the papers moved: the citations' layer is out of date
        return true;
    }

    bounds() {
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (const n of this.nodes.values()) {
            x0 = Math.min(x0, n.x); y0 = Math.min(y0, n.y); x1 = Math.max(x1, n.x); y1 = Math.max(y1, n.y);
        }
        return x0 === Infinity ? [-100, -100, 100, 100] : [x0, y0, x1, y1];
    }
}

// mulberry32, seeded by a string's hash
const seeded = str => {
    let a = 0x9e3779b9;
    for (let i = 0; i < (str || '').length; i++) a = Math.imul(a ^ str.charCodeAt(i), 0x85ebca6b) >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
};

// calls f(a, b, i, j) once for every two papers in the same or neighbouring cells of a grid of this size:
// every pair closer than a cell in both directions, and few others
const nearPairs = (ns, cell, f) => {
    const cells = new Map();
    for (let i = 0; i < ns.length; i++) {
        const cx = Math.floor(ns[i].x / cell), cy = Math.floor(ns[i].y / cell), key = cx * 1048576 + cy;
        let c = cells.get(key);
        if (!c) cells.set(key, (c = { cx, cy, list: [] }));
        c.list.push(i);
    }
    for (const c of cells.values()) {
        const l = c.list;
        for (let p = 0; p < l.length; p++) for (let q = p + 1; q < l.length; q++) f(ns[l[p]], ns[l[q]], l[p], l[q]);
        // the neighbours on one side only, so each pair comes once
        for (const [ox, oy] of [[1, -1], [1, 0], [1, 1], [0, 1]]) {
            const o = cells.get((c.cx + ox) * 1048576 + c.cy + oy);
            if (!o) continue;
            for (const i of l) for (const j of o.list) f(ns[i], ns[j], i, j);
        }
    }
};

// everything a paper builds on (following its references) or that builds on it, as far as known
const reach = (start, next) => {
    const seen = new Set([start]), todo = [start];
    while (todo.length) for (const x of next.get(todo.pop()) || []) if (!seen.has(x)) { seen.add(x); todo.push(x); }
    return seen;
};

// the graph's colors from the page's CSS, as rgb() a canvas takes: the custom properties hold light-dark(),
// so each is resolved on a probe element's color. again only when the theme changes
const COLOR_VARS = { past: '--g-past', future: '--g-future', other: '--g-other', saved: '--g-saved', ghost: '--g-ghost',
    accent: '--accent', surface: '--surface', text: '--text', muted: '--muted', link: '--link' };
let colorCache = null;
const colors = page => {
    const key = (document.documentElement.dataset.theme || '') + matchMedia('(prefers-color-scheme: dark)').matches;
    if (colorCache && colorCache.key === key && colorCache.page === page) return colorCache.C;
    const probe = document.createElement('span');
    probe.style.display = 'none';
    page.appendChild(probe);
    const C = {};
    for (const [k, name] of Object.entries(COLOR_VARS)) { probe.style.color = `var(${name})`; C[k] = getComputedStyle(probe).color; }
    C.font = getComputedStyle(page).fontFamily;
    probe.remove();
    colorCache = { key, page, C };
    return C;
};

// label widths, measured once per font and text (zoomed in, every paper on screen is a candidate each frame)
const widths = new Map();
const textWidth = (ctx, text) => {
    const key = ctx.font + '\n' + text;
    let w = widths.get(key);
    if (w === undefined) {
        if (widths.size > 5000) widths.clear();
        widths.set(key, (w = ctx.measureText(text).width));
    }
    return w;
};

const FRESH = 900; // ms a new paper or citation is drawn in (an animation)
const radius = (id, cited, center) => (center ? 13 : 6 + 3.2 * Math.sqrt(cited.get(id) || 0));
// the years on the ruler, in screen x, leaving out those that would overlap the one before
const rulerYears = (g, v) => {
    const out = [];
    for (const y of g.years) {
        const x = g.yearX(y) * v.k + v.x;
        if (!out.length || x - out[out.length - 1][1] >= 40) out.push([y, x]);
    }
    return out;
};
// -----------------------------------------------------------------------------
// drawing: a canvas, painted outside Preact (an SVG element per paper and citation made the browser
// restyle and repaint thousands of elements a frame; 3000 papers ran at one frame a second).
// L is what the page's last render decided: which papers are lit, labeled first, selected, ...

const easeOutBack = t => 1 + 2.7 * Math.pow(t - 1, 3) + 1.7 * Math.pow(t - 1, 2); // a sprout that overshoots a little
const nodeR = (n, L, grow) => (n.ghost ? 7 : radius(n.id, L.cited, n.id === L.pid)) * grow;

// the paper under a point of the graph (papers above ghosts, the last drawn first)
const hitNode = (g, L, x, y, k) => {
    if (!g || !L) return null;
    const grow = k < 1 ? Math.pow(1 / k, 0.65) : 1;
    let best = null, bestD = Infinity;
    for (const n of g.nodes.values()) {
        const r = nodeR(n, L, grow) + 3 / k, dx = n.x - x, dy = n.y - y, d = dx * dx + dy * dy;
        if (d > r * r) continue;
        const score = d + (n.ghost ? 1e9 : 0);
        if (score < bestD) { best = n; bestD = score; }
    }
    return best;
};

const curve = (ctx, a, b) => { const mx = (a.x + b.x) / 2; ctx.moveTo(a.x, a.y); ctx.bezierCurveTo(mx, a.y, mx, b.y, b.x, b.y); };
// a citation's side (its color) and state: plain, dim, or on the traced lineage
const edgeState = (L, ia, ib) => [
    L.side(ia === L.pid ? ib : ia),
    L.focus
        ? (L.lit(ia) && L.lit(ib) && ((L.up.has(ia) && L.up.has(ib)) || (L.down.has(ia) && L.down.has(ib))) ? 'on' : 'dim')
        : (L.lit(ia) && L.lit(ib) ? 'plain' : 'dim'),
];
// zoomed in, a citation keeps about its width on screen: scaled with the graph it got six times as wide,
// and wide translucent curves across the whole screen were what made zooming in lag
const thin = k => Math.pow(Math.max(k, 1), -0.8);
const edgeLook = (ctx, C, sd, st, fade, k) => {
    ctx.strokeStyle = sd === 'past' ? C.past : sd === 'future' ? C.future : C.other;
    ctx.globalAlpha = (st === 'on' ? 0.9 : st === 'dim' ? 0.06 : 0.28) * fade;
    ctx.lineWidth = (st === 'on' ? 2 : 1.1) * thin(k);
};

// the citations at this view, as a job for paintEdges (graph-edges.js): culled to the screen, grouped by
// look, dimmed ones first, the traced lineage last (those still drawing in are left to the main canvas)
const edgeJob = (cw, ch, dpr, g, v, L, C, now) => {
    const k = v.k;
    const x0 = -v.x / k, x1 = (cw / dpr - v.x) / k, y0 = -v.y / k, y1 = (ch / dpr - v.y) / k;
    const groups = new Map();
    for (const [ia, ib, born] of g.edges.values()) {
        const a = g.nodes.get(ia), b = g.nodes.get(ib);
        if (!a || !b || now - born < FRESH) continue;
        if (Math.max(a.x, b.x) < x0 || Math.min(a.x, b.x) > x1 || Math.max(a.y, b.y) < y0 || Math.min(a.y, b.y) > y1) continue;
        const [sd, st] = edgeState(L, ia, ib), key = st + sd;
        if (!groups.has(key)) groups.set(key, { sd, st, list: [] });
        groups.get(key).list.push(a.x, a.y, b.x, b.y);
    }
    const out = [];
    for (const st of ['dim', 'plain', 'on']) {
        for (const gr of groups.values()) {
            if (gr.st !== st) continue;
            const look = {};
            edgeLook(look, C, gr.sd, st, 1, k);
            out.push({ color: look.strokeStyle, alpha: look.globalAlpha, width: look.lineWidth, pts: new Float32Array(gr.list) });
        }
    }
    return { w: cw, h: ch, dpr, view: { x: v.x, y: v.y, k }, groups: out };
};

// the canvas the citations are shown on, under the papers' one. painting them is the slow part, so it is
// done by a worker (graph-edges.js) whenever it is free, with the newest view and layout, and never holds
// up a frame; meanwhile the last picture is moved and scaled to the view with a CSS transform (the
// compositor's work). without workers that can paint offscreen it is painted here, and then not while
// the view moves (only once it rests, or every MOVING_MS on a long move)
const MOVING_MS = 250;
class EdgeLayer {
    constructor(canvas) {
        this.canvas = canvas;
        this.key = null; // what the picture shown was made for
        this.shown = null; // its view
        this.view = null; // the view to place it for
        this.sent = null; // the job the worker is painting
        this.at = -1e9; // when it was last painted here
        this.jobs = 0;
        this.viewKey = null; this.movedAt = -1e9; // when the view last changed (drawGraph)
        if (typeof OffscreenCanvas !== 'undefined' && 'transferToImageBitmap' in OffscreenCanvas.prototype && typeof Worker !== 'undefined') {
            try {
                this.worker = new Worker(import.meta.resolve('app/graph-edges'), { type: 'module' });
                this.worker.onmessage = e => this.received(e.data);
                this.worker.onerror = () => this.offscreen();
                this.bitmaps = canvas.getContext('bitmaprenderer');
            } catch (err) { this.offscreen(); }
        }
        if (!this.bitmaps) this.ctx = canvas.getContext('2d');
    }
    // the worker failed (a browser that can't run module workers): painted here onto an OffscreenCanvas
    offscreen() {
        if (this.worker) this.worker.terminate();
        this.worker = null; this.sent = null;
        if (!this.bitmaps) return;
        this.local = this.local || new OffscreenCanvas(1, 1);
    }
    received(m) {
        const job = this.sent;
        this.sent = null;
        if (!job || m.id !== job.id) return;
        if (m.error) { this.offscreen(); return; }
        this.show(job, m.bitmap);
    }
    show(job, bitmap) {
        if (bitmap) this.bitmaps.transferFromImageBitmap(bitmap);
        this.key = job.key; this.shown = job.view;
        this.place();
    }
    place() {
        const v = this.view, s = this.shown;
        if (!v || !s) return;
        const sc = v.k / s.k;
        const tf = sc === 1 && v.x === s.x && v.y === s.y ? '' : `translate(${v.x - s.x * sc}px, ${v.y - s.y * sc}px) scale(${sc})`;
        if (this.canvas.style.transform !== tf) this.canvas.style.transform = tf;
    }
    // brings the picture up to date with key if it can (make() gives the job); true while it isn't
    update(key, v, moving, make) {
        this.view = v;
        const now = performance.now();
        if (this.sent && now - this.sent.at > 3000) this.sent = null; // lost (a worker that died quietly): asked again
        if (this.key !== key && !this.sent) {
            if (this.worker) {
                const job = make();
                job.id = ++this.jobs; job.key = key; job.at = now;
                this.sent = job;
                this.worker.postMessage(job, job.groups.map(gr => gr.pts.buffer));
            } else if (!moving || now - this.at >= MOVING_MS || this.key === null) {
                const job = make();
                job.key = key; this.at = now;
                if (this.local) {
                    const c = this.local;
                    if (c.width !== job.w || c.height !== job.h) { c.width = job.w; c.height = job.h; }
                    paintEdges(c.getContext('2d'), job);
                    this.show(job, c.transferToImageBitmap());
                } else {
                    const c = this.canvas;
                    if (c.width !== job.w || c.height !== job.h) { c.width = job.w; c.height = job.h; }
                    paintEdges(this.ctx, job);
                    this.show(job, null);
                }
            }
        }
        this.place();
        return this.key !== key;
    }
    stop() { if (this.worker) this.worker.terminate(); this.worker = null; }
}

// paints the graph; true while something animates (a paper sprouting, a citation drawing in, one being read,
// the citations' layer catching up with the view). E is the citations' EdgeLayer
const drawGraph = (cv, E, g, v, L, page) => {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return false;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
        cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext('2d');
    const C = colors(page);
    const sideColor = sd => (sd === 'past' ? C.past : sd === 'future' ? C.future : sd === 'center' ? C.accent : C.other);
    const now = performance.now(), k = v.k;
    const grow = k < 1 ? Math.pow(1 / k, 0.65) : 1; // papers keep a readable size when zoomed out to fit a wide graph
    let animating = false;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.setTransform(dpr * k, 0, 0, dpr * k, dpr * v.x, dpr * v.y); // graph units from here on
    const x0 = -v.x / k, x1 = (w - v.x) / k, y0 = -v.y / k, y1 = (h - v.y) / k; // what is on screen
    const off = (ax, ay, bx, by, pad) => Math.max(ax, bx) < x0 - pad || Math.min(ax, bx) > x1 + pad || Math.max(ay, by) < y0 - pad || Math.min(ay, by) > y1 + pad;

    // the years' bands
    ctx.fillStyle = C.text; ctx.globalAlpha = 0.025;
    g.years.forEach((y, i) => { if (i % 2) ctx.fillRect(g.yearX(y) - g.yearW.get(y) / 2, y0, g.yearW.get(y), y1 - y0); });

    // citations: one path per look, dimmed ones below, the traced lineage on top, on a canvas of their own
    // under this one (EdgeLayer: painted by a worker, moved with the view meanwhile); the papers on top
    // are always exact. (they used to be painted here, and copied onto this canvas every frame: zoomed
    // in, that dropped frames)
    const viewKey = [v.x, v.y, k].join('|');
    if (viewKey !== E.viewKey) { E.viewKey = viewKey; E.movedAt = now; }
    const key = [cv.width, cv.height, viewKey, C.past, g.version, L.version, g.edges.size, now - (g.edgesAt || 0) < FRESH].join('|');
    if (E.update(key, { x: v.x, y: v.y, k }, now - E.movedAt < MOVING_MS, () => edgeJob(cv.width, cv.height, dpr, g, v, L, C, now))) {
        animating = true; // painted again until the layer has caught up
    }
    for (const [ia, ib, born] of g.edges.values()) { // new ones fade in, painted every frame meanwhile
        if (now - born >= FRESH) continue;
        const a = g.nodes.get(ia), b = g.nodes.get(ib);
        if (!a || !b) continue;
        animating = true;
        edgeLook(ctx, C, ...edgeState(L, ia, ib), (now - born) / FRESH, k);
        ctx.beginPath(); curve(ctx, a, b); ctx.stroke();
    }

    // threads from the selected paper to the ones alike to it
    const subj = g.nodes.get(L.subject);
    if (subj) {
        ctx.strokeStyle = C.ghost; ctx.lineWidth = 1.2 / k; ctx.setLineDash([2 / k, 4 / k]);
        for (const n of L.alike) {
            ctx.globalAlpha = L.lit(n.id) ? 0.55 : 0.12;
            ctx.beginPath(); ctx.moveTo(subj.x, subj.y); ctx.lineTo(n.x, n.y); ctx.stroke();
        }
        ctx.setLineDash([]);
    }

    // papers, batched by look; ghosts first, below the real ones
    const batches = new Map(), rings = [];
    for (const pass of [true, false]) {
        for (const n of g.nodes.values()) {
            if (!!n.ghost !== pass) continue;
            let r = nodeR(n, L, grow);
            if (off(n.x, n.y, n.x, n.y, r + 10)) continue;
            if (now - n.born < 600) { r *= Math.max(0, easeOutBack((now - n.born) / 600)); animating = true; }
            const alpha = L.lit(n.id) ? 1 : 0.18;
            const sd = n.ghost ? 'ghost' : L.side(n.id);
            let fill, fa = 1, stroke = C.surface, lw = 2, dash = n.ghost || !n.here;
            if (n.ghost) { fill = C.ghost; fa = 0.22; stroke = C.ghost; }
            else if (n.state === 'new' || n.state === 'queued' || n.state === 'failed') {
                fill = C.surface; lw = 2.2; stroke = n.state === 'failed' ? C.other : sideColor(sd);
            } else { fill = sideColor(sd); if (sd === 'center') lw = 3; }
            if (n.id === L.selected) { stroke = C.text; lw = 3; }
            const glow = sd === 'center' && n.state !== 'new' && !n.ghost;
            const key = [pass, fill, fa, stroke, lw, dash, alpha, glow].join('|');
            if (!batches.has(key)) batches.set(key, { fill, fa, stroke, lw, dash, alpha, glow, list: [] });
            batches.get(key).list.push([n, r]);
            if (n.saved && n.saved.length) rings.push([n, r + 5, C.saved, 2.5, alpha, null]);
            if (n.state === 'queued') { rings.push([n, r + 4, C.link, 2.5, alpha, 'scan']); animating = true; }
        }
        for (const b of batches.values()) {
            // a glow around the center (on a tag's graph, the tag's papers): two soft rings, not a shadow
            // blur, which cost a blur pass over every glowing dot's area each frame (big when zoomed in)
            if (b.glow) {
                ctx.strokeStyle = C.accent;
                for (const [w, a] of [[9, 0.12], [5, 0.2]]) {
                    ctx.beginPath();
                    for (const [n, r] of b.list) { ctx.moveTo(n.x + r + 1.5 / k, n.y); ctx.arc(n.x, n.y, r + 1.5 / k, 0, 2 * Math.PI); }
                    ctx.globalAlpha = b.alpha * a; ctx.lineWidth = w / k; ctx.stroke();
                }
            }
            ctx.beginPath();
            for (const [n, r] of b.list) { ctx.moveTo(n.x + r, n.y); ctx.arc(n.x, n.y, r, 0, 2 * Math.PI); }
            ctx.globalAlpha = b.alpha * b.fa; ctx.fillStyle = b.fill; ctx.fill();
            ctx.globalAlpha = b.alpha; ctx.strokeStyle = b.stroke; ctx.lineWidth = b.lw;
            ctx.setLineDash(b.dash ? [3, 2] : []); ctx.stroke();
        }
        ctx.setLineDash([]);
        batches.clear();
        // halos of saved papers, and a light running around the ones being read
        for (const [n, r, color, lw, alpha, scan] of rings) {
            ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = lw;
            if (scan) { const c = 2 * Math.PI * r; ctx.setLineDash([c / 4, (3 * c) / 4]); ctx.lineDashOffset = -c * ((now / 1400) % 1); }
            ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 2 * Math.PI); ctx.stroke();
            ctx.setLineDash([]); ctx.lineDashOffset = 0;
        }
        rings.length = 0;
    }

    // labels, in screen pixels: the paper itself, the hovered and selected ones, a lens's picks, the most
    // cited, then (zoomed in) any; one that would cover a label already placed is left out
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalAlpha = 1;
    const family = C.font;
    const want = k > 1.2 ? [...L.want, ...g.nodes.keys()] : L.want;
    const boxes = [], done = new Set();
    ctx.textAlign = 'center'; ctx.lineJoin = 'round'; ctx.lineWidth = 4; ctx.strokeStyle = C.surface; ctx.fillStyle = C.text;
    for (const id of want) {
        const n = id && g.nodes.get(id);
        if (!n || done.has(id) || !L.lit(id)) continue; // faded papers keep quiet
        const sx = n.x * k + v.x, sy = n.y * k + v.y;
        if (sx < -200 || sx > w + 200 || sy < -50 || sy > h + 50) continue;
        const text = L.label(n);
        ctx.font = (id === L.pid ? '700 ' : '500 ') + '12px ' + family;
        const bw = textWidth(ctx, text) + 6; // measured: an estimate let labels overlap
        const lx = Math.max(bw / 2 + 2, Math.min(w - bw / 2 - 2, sx)); // kept inside the canvas
        const ty = sy - nodeR(n, L, grow) * k - 6;
        const box = [lx - bw / 2, ty - 12, lx + bw / 2, ty + 3];
        const free = !boxes.some(b => b[0] < box[2] && box[0] < b[2] && b[1] < box[3] && box[1] < b[3]);
        if (!(free || id === L.hover || id === L.selected)) continue;
        done.add(id); boxes.push(box);
        ctx.strokeText(text, lx, ty); ctx.fillText(text, lx, ty);
        if (done.size > 40) break;
    }

    // the ruler of years
    ctx.globalAlpha = 0.85; ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, 24);
    ctx.globalAlpha = 1; ctx.fillStyle = C.muted; ctx.font = '11px ' + family;
    for (const [y, x] of rulerYears(g, v)) ctx.fillText(String(y), x, 16);
    return animating;
};

const LENSES = {
    first: ['Read first', 'What this paper builds on, most cited around here first: the foundations to know before reading it.'],
    next: ['Came after', 'Papers citing it, newest first, then newer papers alike in content that don\'t cite it (a recent paper has barely been cited yet).'],
    siblings: ['Siblings', 'Papers working on the same thing: sharing the most of its references, or close in content with no citation between them.'],
    all: ['All', 'The papers spread out on this graph (on a tag\'s graph also the tag\'s papers), the most cited here first.'], // user request
};
const LENS_MAX = 10;
const SPREAD_KEY = 'resanity-graph-spread';
const TABS_MAX = 12; // tabs of papers looked at, in the side panel
const OPEN_MAX = 100; // papers spread out that the address remembers

// the papers each lens picks, best first, each with why
const lensPicks = (lens, { g, pid, cited, out, ancestors, descendants, alike: alikeList, sim }) => {
    const center = g.nodes.get(pid);
    const alike = n => ({ n, why: Math.round(100 * sim.get(n.id)) + '% alike, not linked' });
    if (lens === 'first') {
        return [...ancestors].filter(id => id !== pid).map(id => g.nodes.get(id))
            .sort((a, b) => (cited.get(b.id) || 0) - (cited.get(a.id) || 0) || (a.year || 0) - (b.year || 0))
            .slice(0, LENS_MAX).map(n => ({ n, why: 'cited ' + (cited.get(n.id) || 0) + '× here' }));
    }
    if (lens === 'next') {
        const citing = [...descendants].filter(id => id !== pid).map(id => g.nodes.get(id))
            .sort((a, b) => (b.year || 0) - (a.year || 0) || (cited.get(b.id) || 0) - (cited.get(a.id) || 0))
            .map(n => ({ n, why: (out.get(n.id) || []).includes(pid) ? 'cites it' : 'builds on a paper citing it' }));
        const newer = alikeList.filter(n => center && n.year >= center.year).map(alike);
        return [...citing, ...newer].slice(0, LENS_MAX);
    }
    const mine = new Set(out.get(pid) || []);
    const sharing = [...g.nodes.values()].filter(n => !n.ghost && n.id !== pid)
        .map(n => ({ n, k: (out.get(n.id) || []).filter(x => mine.has(x)).length })).filter(x => x.k >= 2)
        .sort((a, b) => b.k - a.k).map(({ n, k }) => ({ n, why: 'shares ' + k + ' references' }));
    const seen = new Set(sharing.map(x => x.n.id));
    const content = alikeList.filter(n => !seen.has(n.id)).map(alike);
    return [...sharing.slice(0, LENS_MAX - Math.min(4, content.length)), ...content].slice(0, LENS_MAX);
};

// the papers the graph is made of: spread out (the graph's own paper too) or, on a tag's graph, the
// tag's; the most cited here first, then the newest (user: "only the expanded nodes")
const allPicks = (nodes, cited) => nodes.filter(n => n.expanded || n.intag).map(n => ({ n, c: cited.get(n.id) || 0 }))
    .sort((a, b) => b.c - a.c || (b.n.year || 0) - (a.n.year || 0))
    .map(({ n, c }) => ({ n, why: 'cited ' + c + '× here' }));

// what reach() finds from any of several papers
const reachAll = (g, starts, dir) => {
    if (starts.length === 1) return g.reach(starts[0], dir);
    const all = new Set();
    for (const s of starts) for (const x of g.reach(s, dir)) all.add(x);
    return all;
};

// a tag's graph with no paper selected: the lenses look at the tag's papers together
const TAG_LENSES = {
    all: LENSES.all[1],
    first: 'What the papers of this tag build on, cited by the most of them first: the common ground to know.',
    next: 'Papers citing the papers of this tag, newest first: what came of them.',
    siblings: 'Papers outside the tag sharing the most references with its papers: likely candidates for it.',
};
const TAG_EMPTY = 'Nothing yet: the references of the tag\'s papers haven\'t been read, or they don\'t link to the same papers. Click one of its papers to spread out its citations or have them read.';
const tagPicks = (lens, { g, inTag, out }) => {
    const outside = [...g.nodes.values()].filter(n => !n.ghost && !inTag.has(n.id));
    const count = f => outside.map(n => ({ n, k: f(n) })).filter(x => x.k > 0);
    let list;
    if (lens === 'first') {
        list = count(n => [...inTag].filter(t => (out.get(t) || []).includes(n.id)).length)
            .sort((a, b) => b.k - a.k || (a.n.year || 0) - (b.n.year || 0)).map(({ n, k }) => ({ n, why: 'cited by ' + k + ' of the tag' }));
    } else if (lens === 'next') {
        list = count(n => (out.get(n.id) || []).filter(x => inTag.has(x)).length)
            .sort((a, b) => (b.n.year || 0) - (a.n.year || 0) || b.k - a.k).map(({ n, k }) => ({ n, why: 'cites ' + k + ' of the tag' }));
    } else {
        const refs = new Set([...inTag].flatMap(t => out.get(t) || []));
        list = count(n => (out.get(n.id) || []).filter(x => refs.has(x)).length).filter(x => x.k >= 2)
            .sort((a, b) => b.k - a.k).map(({ n, k }) => ({ n, why: 'shares ' + k + ' references with the tag' }));
    }
    return list.slice(0, LENS_MAX);
};
// how much of a tag's graph is known: the papers shown, and those whose references aren't read yet
const tagNote = (res, n, nodes, canAsk) => {
    const unread = nodes.filter(x => x.intag && x.state !== 'analyzed').length;
    return (res.n_tag > n ? 'The newest ' + n + ' of its ' + res.n_tag + ' papers' : 'Its ' + n + ' papers') + ' and ' + (nodes.length - n) + ' linked to them'
        + (unread ? '; the references of ' + unread + ' of its papers haven\'t been read yet (hollow dots)' + (canAsk ? ': click one to have them read' : '') : '') + '.';
};

// the box at the top: a graph around another paper, by its id, a link, or words of its title
const OpenPaper = () => {
    const [err, setErr] = useState('');
    const [matches, setMatches] = useState(null);
    const [busy, setBusy] = useState(false);
    const open = id => { setMatches(null); navigate('/graph?pid=' + encodeURIComponent(id)); };
    const submit = e => {
        e.preventDefault();
        const form = e.target;
        setBusy(true);
        // the server knows every site's links (aslite/sources.py), and searches anything else
        api('/ui/paper_id?q=' + encodeURIComponent(form.elements.paper.value)).then(r => {
            setErr('');
            if (r.pid) { form.reset(); open(r.pid); } else setMatches(r.matches);
        }).catch(er => { setErr(er.message); setMatches(null); }).finally(() => setBusy(false));
    };
    return html`<form class="graph-open" onSubmit=${submit} title="open the citation graph of another paper: its id, a link to it, or words of its title">
        <input name="paper" type="text" placeholder="Another paper: title, id or link" aria-label="title words, id or link of another paper (arXiv, OpenReview, conference proceedings)"
            autocomplete="off" spellcheck=${false} onInput=${() => matches && setMatches(null)}
            onKeyDown=${e => { if (e.key === 'Escape') setMatches(null); }} />
        <button class="btn btn-small" type="submit" disabled=${busy}>${busy ? 'Looking…' : 'Open graph'}</button>
        ${err ? html`<span class="form-error small">${err}</span>` : null}
        ${matches ? html`<ul class="graph-matches card" role="listbox" aria-label="papers matching the words">
            <li class="muted small">Which one?</li>
            ${matches.map(x => html`<li key=${x.pid}><button type="button" class="linkbtn" onClick=${() => open(x.pid)}>
                <${MathText} text=${x.title} /></button><span class="muted small"> ${x.year}${x.authors ? ' · ' + x.authors : ''}</span></li>`)}
        </ul>` : null}
    </form>`;
};

const short = (t, n = 38) => (t.length > n ? t.slice(0, n - 1) + '…' : t);
const STATE_TEXT = {
    analyzed: 'References read',
    queued: 'Being read…',
    failed: "References couldn't be read",
    new: 'References not read yet',
};

export const GraphPage = () => {
    const url = location.use();
    const pid = url.searchParams.get('pid') || '';
    // a tag's graph (/graph?tag=, of a shared profile with u=): the tag's papers and what links them,
    // no paper in the middle
    const tag = pid ? '' : url.searchParams.get('tag') || '';
    const owner = url.searchParams.get('u') || '';
    const graphKey = pid || 'tag\n' + tag + '\n' + owner;
    const m = me.use();
    const gRef = useRef(null);
    const pageRef = useRef(null);
    const cvRef = useRef(null); // the canvas the graph is painted on
    const edgesRef = useRef(null); // the citations' canvas, under it
    const edgeLayer = useRef(null); // and what paints it
    useEffect(() => () => edgeLayer.current && edgeLayer.current.stop(), []);
    const look = useRef(null); // what the last render decided (lit, labeled, selected, ...), for painting
    const [, setFrame] = useState(0);
    const [res, setRes] = useState(null); // the first answer: the center, the queue, whether reading is on
    const [error, setError] = useState('');
    // what was spread out, the selected paper and the lens are kept in the address (open=, sel=, lens=),
    // so a reload or a copied link opens the same graph (user request)
    const [selected, setSelected] = useState(url.searchParams.get('sel') || pid);
    const opened = useRef([]); // papers spread out, in order
    // a tab in the side panel for every paper selected so far (tabs=), besides the graph's own (user request)
    const [tabs, setTabs] = useState(() => (url.searchParams.get('tabs') || '').split(',').filter(Boolean).slice(0, TABS_MAX));
    const tabsRef = useRef(tabs);
    tabsRef.current = tabs;
    // how far apart the papers are (user request: crowded graphs were hard to click), this browser's choice
    const [spread, setSpreadState] = useState(() => { try { return Number(localStorage.getItem(SPREAD_KEY)) || 1; } catch (e) { return 1; } });
    const changeSpread = x => {
        setSpreadState(x);
        try { localStorage.setItem(SPREAD_KEY, String(x)); } catch (e) { /* storage blocked: this page only */ }
        if (gRef.current) { gRef.current.setSpread(x); run(); }
    };
    const [hover, setHover] = useState(null);
    const [lens, setLens] = useState(LENSES[url.searchParams.get('lens')] ? url.searchParams.get('lens') : 'first');
    const alikeOf = useRef(new Map()); // pid -> the papers alike to it, from the server
    const [, setAlikeTick] = useState(0);
    const [busy, setBusy] = useState(false);
    const [actionError, setActionError] = useState('');
    // a visitor clicked a paper whose references only a logged-in user can have read: said over the graph
    // for a while (user request: it wasn't obvious why nothing happened)
    const [needLogin, setNeedLogin] = useState(null);
    const needLoginTimer = useRef(0);
    const view = useRef({ x: 0, y: 0, k: 1 }); // pan and zoom
    const drag = useRef(null);
    const pointers = useRef(new Map());
    const fitted = useRef(false); // fit the view to the graph until the user moves it
    // a render of the page (side panel, what is lit) when what is shown changes; moving papers, panning
    // and zooming only paint the canvas again, at most once a frame
    const redraw = () => setFrame(f => f + 1);
    const pendingPaint = useRef(false);
    const paint = () => {
        const cv = cvRef.current, g = gRef.current;
        if (!cv || !g || !look.current || !edgesRef.current) return;
        if (!edgeLayer.current || edgeLayer.current.canvas !== edgesRef.current) {
            if (edgeLayer.current) edgeLayer.current.stop();
            edgeLayer.current = new EdgeLayer(edgesRef.current);
        }
        if (drawGraph(cv, edgeLayer.current, g, view.current, look.current, pageRef.current)) paintSoon();
    };
    const paintSoon = () => {
        if (pendingPaint.current) return;
        pendingPaint.current = true;
        requestAnimationFrame(() => { pendingPaint.current = false; paint(); });
    };
    useEffect(() => paintSoon()); // after every render
    // another theme: painted again in its colors (a render, so the citations' layer is too)
    useEffect(() => {
        const mq = matchMedia('(prefers-color-scheme: dark)');
        window.addEventListener('resanity-theme', redraw);
        mq.addEventListener('change', redraw);
        return () => { window.removeEventListener('resanity-theme', redraw); mq.removeEventListener('change', redraw); };
    }, []);

    const fit = () => {
        const cv = cvRef.current, g = gRef.current;
        if (!cv || !g) return;
        const [x0, y0, x1, y1] = g.bounds();
        const w = cv.clientWidth, h = cv.clientHeight;
        // a margin in screen pixels, for the dots' size and their labels (in graph units it shrank to
        // nothing when zoomed out, and the big dots at the edges were cut off)
        // the height counts as it would be without the spacing slider: more spacing makes the graph taller
        // than the view (drag to see the rest) rather than smaller, which only made the dots grow (user report)
        const k = Math.min(1.6, (w - 160) / Math.max(x1 - x0, 1), (h - 24 - 110) / Math.max((y1 - y0) / g.spread, 1));
        view.current = { k, x: w / 2 - ((x0 + x1) / 2) * k, y: 20 + (h - 20) / 2 - ((y0 + y1) / 2) * k };
    };
    // a new size (window, side panel): fitted again if it was, painted at the new resolution
    useEffect(() => {
        const cv = cvRef.current;
        if (!cv || typeof ResizeObserver === 'undefined') return undefined;
        const ro = new ResizeObserver(() => { if (fitted.current) fit(); paintSoon(); });
        ro.observe(cv);
        return () => ro.disconnect();
    }, [res !== null]);

    // the layout runs while it moves, and stops when it has settled
    const running = useRef(false);
    const run = () => {
        if (running.current) return;
        running.current = true;
        const step = () => {
            const g = gRef.current;
            if (!g) { running.current = false; return; }
            const moved = g.tick(drag.current && drag.current.node, g.stats().cited);
            if (fitted.current) fit();
            paint(); // in a frame already
            if (moved || drag.current) requestAnimationFrame(step);
            else running.current = false;
        };
        requestAnimationFrame(step);
    };

    // the topic axis is the first paper's (root), so papers added later land on the same scale
    // (on a tag's graph, the tag's)
    const scope = () => (tag ? '&tag=' + encodeURIComponent(tag) + (owner ? '&u=' + encodeURIComponent(owner) : '') : '&root=' + encodeURIComponent(pid));
    const fetchAround = id => api('/ui/graph?pid=' + encodeURIComponent(id) + scope());

    // every answer is checked against the graph it was asked for: a response that arrives after
    // another paper's graph was opened (Back, "Start from here") must not be merged into that one
    const remember = id => {
        if (id !== pid && !opened.current.includes(id) && opened.current.length < OPEN_MAX) opened.current.push(id);
        keepAddress();
    };
    const expand = id => {
        const g = gRef.current;
        setBusy(true); setActionError('');
        return fetchAround(id).then(r => {
            if (!g || gRef.current !== g) return;
            g.merge(r, id);
            remember(id);
            setRes(x => ({ ...x, queue: r.queue }));
            run();
        }).catch(e => setActionError(e.message)).finally(() => setBusy(false));
    };

    const analyze = id => {
        setBusy(true); setActionError('');
        const g = gRef.current;
        api('/graph/analyze', { pid: id }).then(r => {
            const n = g && gRef.current === g && g.nodes.get(id);
            if (!n) return;
            if (r.same_as) { // on arXiv too: kept and read there, so this node stays as it is
                setActionError('This paper is here already, as ' + r.same_as + ': its references are read there. Open its graph with “Start from here” on that paper, or the box at the top.');
                return;
            }
            n.state = r.state;
            if (r.state === 'analyzed') expand(id);
            redraw();
        }).catch(e => setActionError(e.message)).finally(() => setBusy(false));
    };

    // the address says what the graph shows now (replaced, not a new history entry per click)
    const keepAddress = (sel = selectedRef.current, ln = lensRef.current) => {
        const u = new URL(window.location.href);
        const set = (k, v) => (v ? u.searchParams.set(k, v) : u.searchParams.delete(k));
        set('open', opened.current.join(','));
        set('sel', sel && sel !== pid ? sel : '');
        set('lens', ln !== 'first' ? ln : '');
        set('tabs', tabsRef.current.join(','));
        // a tag's graph names its owner, so the address works in another browser too (user request)
        if (tag && !u.searchParams.get('u') && me.get().user) u.searchParams.set('u', me.get().user);
        const href = u.href.replace(/%2C/g, ','); // the list of ids stays readable
        if (href !== window.location.href) history.replaceState(history.state, '', href);
    };
    const selectedRef = useRef(selected), lensRef = useRef(lens);
    selectedRef.current = selected; lensRef.current = lens;
    useEffect(() => { if (res) keepAddress(); }, [selected, lens, tabs, res !== null]);
    // a paper selected gets its tab (the oldest goes past TABS_MAX)
    useEffect(() => {
        const n = gRef.current && selected && gRef.current.nodes.get(selected);
        if (!n || n.ghost || selected === pid || tabs.includes(selected)) return;
        setTabs(t => [...t, selected].slice(-TABS_MAX));
    }, [selected, res !== null]);
    const closeTab = id => {
        setTabs(t => t.filter(x => x !== id));
        if (selected === id) setSelected(pid || null);
    };

    // a new center: a new graph, with the papers the address says were spread out (all fetched before the
    // layout starts, merged in their order, so the same address gives the same graph)
    useEffect(() => {
        const open = (url.searchParams.get('open') || '').split(',').filter(x => x && x !== pid).slice(0, OPEN_MAX);
        gRef.current = new Graph(pid, graphKey + '\n' + open.join(','));
        gRef.current.spread = spread;
        opened.current = [];
        setTabs((url.searchParams.get('tabs') || '').split(',').filter(Boolean).slice(0, TABS_MAX));
        fitted.current = true;
        setRes(null); setError(''); setSelected(url.searchParams.get('sel') || pid || null); setActionError('');
        if (!pid && !tag) return undefined;
        const g = gRef.current;
        const first = pid ? fetchAround(pid) : api('/ui/graph?' + scope().slice(1));
        const more = Promise.all(open.map(id => fetchAround(id).catch(() => null)));
        Promise.all([first, more]).then(([r, rest]) => {
            if (gRef.current !== g) return; // another paper's graph by now
            g.merge(r, pid);
            open.forEach((id, i) => { if (rest[i]) { g.merge(rest[i], id); opened.current.push(id); } });
            setRes(r);
            if (!pid) { alikeOf.current = new Map(); run(); return; }
            const c = g.nodes.get(pid);
            c.x = g.yearX(c.year); c.y = 0;
            alikeOf.current = new Map([[pid, r.ghosts || []]]);
            g.setGhosts(pid, r.ghosts || []);
            // the paper this graph is about: read it right away if it hasn't been yet
            if (c.state === 'new' && r.enrich_on && me.get().logged_in) analyze(pid);
            run();
        }).catch(e => { if (gRef.current === g) setError(e.message); });
        return () => { gRef.current = null; };
    }, [graphKey]);

    // the selected paper's alike papers float around it (asked for once per paper)
    useEffect(() => {
        const g = gRef.current;
        const id = selected || pid;
        const n = g && g.nodes.get(id);
        if (!n || n.ghost || !res) { if (g && !id && [...g.nodes.values()].some(x => x.ghost)) { g.setGhosts(null, []); run(); } return; }
        const show = () => { if (gRef.current === g) { g.setGhosts(id, alikeOf.current.get(id) || []); run(); setAlikeTick(t => t + 1); } };
        if (alikeOf.current.has(id)) { show(); return; }
        api('/ui/graph/alike?pid=' + encodeURIComponent(id) + scope())
            .then(r => { alikeOf.current.set(id, r.ghosts); show(); }).catch(() => {});
    }, [selected, res !== null]);

    // papers waiting to be read: looked at every few seconds, and spread out once they are
    useEffect(() => {
        const timer = setInterval(() => {
            const g = gRef.current;
            if (!g) return;
            for (const n of [...g.nodes.values()].filter(x => x.state === 'queued').slice(0, 5)) {
                fetchAround(n.id).then(r => {
                    if (gRef.current !== g) return;
                    const now = r.nodes.find(x => x.id === n.id);
                    setRes(x => (x ? { ...x, queue: r.queue } : x));
                    if (now && now.state !== 'queued') {
                        if (now.state === 'analyzed') { g.merge(r, n.id); remember(n.id); }
                        else Object.assign(n, now);
                        run();
                    }
                }).catch(() => {});
            }
        }, POLL);
        return () => clearInterval(timer);
    }, [graphKey]);

    // a click on a paper selects it, spreads out its citations if they are known, or asks for them
    const clickNode = n => {
        setSelected(n.id);
        if (n.ghost) { expand(n.id); return; } // onto the graph for real, with its citations
        if (n.state === 'analyzed' && !n.expanded) expand(n.id);
        else if (n.state === 'new' && res && res.enrich_on && m.logged_in) analyze(n.id);
        else if (n.state === 'new' && res && res.enrich_on && !m.logged_in) {
            setNeedLogin(n.id);
            clearTimeout(needLoginTimer.current);
            needLoginTimer.current = setTimeout(() => setNeedLogin(null), 9000);
        } else redraw();
    };

    // pointer handling: drag a paper, drag the background to pan, wheel or pinch to zoom
    const toGraph = e => {
        const r = cvRef.current.getBoundingClientRect(), v = view.current;
        return [(e.clientX - r.left - v.x) / v.k, (e.clientY - r.top - v.y) / v.k];
    };
    const zoomAt = (cx, cy, factor) => {
        const v = view.current;
        const k = Math.min(6, Math.max(0.1, v.k * factor));
        view.current = { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k };
        fitted.current = false;
        paintSoon();
    };
    // the wheel and pinches zoom the graph wherever they happen over it (its buttons, legend and tooltip
    // too), never the page: a trackpad pinch is a wheel event with ctrlKey in Chrome and Firefox, and
    // gesture events in Safari
    const boxRef = useRef(null);
    useEffect(() => {
        const box = boxRef.current, cv = cvRef.current;
        if (!box || !cv) return undefined;
        const at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
        const wheel = e => {
            e.preventDefault();
            const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1; // lines, pages
            zoomAt(...at(e), Math.exp(-e.deltaY * unit * (e.ctrlKey ? 0.01 : 0.0015)));
        };
        let scale = 1;
        const gstart = e => { e.preventDefault(); scale = 1; };
        const gchange = e => { e.preventDefault(); zoomAt(...at(e), e.scale / scale); scale = e.scale; };
        box.addEventListener('wheel', wheel, { passive: false });
        box.addEventListener('gesturestart', gstart);
        box.addEventListener('gesturechange', gchange);
        box.addEventListener('gestureend', gstart);
        return () => {
            box.removeEventListener('wheel', wheel);
            box.removeEventListener('gesturestart', gstart);
            box.removeEventListener('gesturechange', gchange);
            box.removeEventListener('gestureend', gstart);
        };
    }, [res !== null]);

    const hitAt = e => { const [x, y] = toGraph(e); return hitNode(gRef.current, look.current, x, y, view.current.k); };
    const down = e => {
        const node = pointers.current.size ? null : hitAt(e);
        try { cvRef.current.setPointerCapture(e.pointerId); } catch (err) { /* a pointer that is gone already */ }
        pointers.current.set(e.pointerId, [e.clientX, e.clientY]);
        if (pointers.current.size === 2) { drag.current = { pinch: true }; return; }
        drag.current = { node, x: e.clientX, y: e.clientY, moved: false, vx: view.current.x, vy: view.current.y };
    };
    const move = e => {
        const d = drag.current;
        if (!d) { // hovering: which paper is under the pointer
            const n = e.pointerType === 'mouse' ? hitAt(e) : null;
            cvRef.current.style.cursor = n ? 'pointer' : '';
            setHover(n ? n.id : null);
            return;
        }
        const before = pointers.current.get(e.pointerId);
        pointers.current.set(e.pointerId, [e.clientX, e.clientY]);
        if (d.pinch && pointers.current.size === 2 && before) {
            const [a, b] = [...pointers.current.values()];
            const other = [...pointers.current.entries()].find(([id]) => id !== e.pointerId)[1];
            const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
            const r = cvRef.current.getBoundingClientRect();
            zoomAt((a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top, dist([e.clientX, e.clientY], other) / (dist(before, other) || 1));
            return;
        }
        if (Math.abs(e.clientX - d.x) + Math.abs(e.clientY - d.y) > 4) d.moved = true;
        if (!d.moved) return;
        fitted.current = false;
        if (d.node) {
            const [x, y] = toGraph(e);
            d.node.x = x; d.node.y = y;
            gRef.current.alpha = Math.max(gRef.current.alpha, 0.3);
            run();
        } else {
            view.current = { ...view.current, x: d.vx + e.clientX - d.x, y: d.vy + e.clientY - d.y };
            paintSoon();
        }
    };
    const up = e => {
        pointers.current.delete(e.pointerId);
        const d = drag.current;
        drag.current = null;
        if (d && !d.moved && !d.pinch && d.node) clickNode(d.node);
        else if (d && !d.moved && !d.pinch && !d.node) setSelected(null);
    };

    if ((!pid && !tag) || error) {
        return html`<div class="page"><section class="card">
            <h1>Citation graph</h1>
            ${pid || tag ? html`<p class="form-error">${error}</p>` : html`<p class="muted">Which paper's graph should it show?</p>`}
            <${OpenPaper} />
        </section></div>`;
    }
    const g = gRef.current;
    const v = view.current;
    const center = g && g.nodes.get(pid);
    const { cited, out, inn } = g ? g.stats() : { cited: new Map(), out: new Map(), inn: new Map() };
    const all = g ? [...g.nodes.values()] : [];
    const nodes = all.filter(n => !n.ghost);
    // the lenses look at the selected paper (else this page's, or on a tag's graph the tag's papers):
    // what to read before it, after it, beside it
    const subject = g && selected && g.nodes.get(selected) && !g.nodes.get(selected).ghost ? selected : pid;
    const inTag = new Set(tag ? nodes.filter(n => n.intag).map(n => n.id) : []);
    const starts = subject ? [subject] : [...inTag];
    // which side of the center (the selected paper on a tag's graph, else the tag) a paper is on, for its color
    const ancestors = g ? reachAll(g, starts, 'out') : new Set(), descendants = g ? reachAll(g, starts, 'inn') : new Set();
    const isCenter = id => (tag && !subject ? inTag.has(id) : id === (tag ? subject : pid));
    const side = id => (isCenter(id) ? 'center' : ancestors.has(id) ? 'past' : descendants.has(id) ? 'future' : 'other');
    const sim = new Map((alikeOf.current.get(subject) || []).map(x => [x.id, x.similarity]));
    const alike = g ? [...sim.keys()].map(id => g.nodes.get(id)).filter(Boolean) : [];
    const ghostList = all.filter(n => n.ghost);
    const picks = !g ? [] : lens === 'all' ? allPicks(nodes, cited) : subject ? lensPicks(lens, { g, pid: subject, cited, out, ancestors: g.reach(subject, 'out'), descendants: g.reach(subject, 'inn'), alike, sim })
        : tagPicks(lens, { g, inTag, out });
    const rank = new Map(picks.map((p, i) => [p.n.id, i + 1]));
    const focus = hover;
    const up_ = focus && g ? g.reach(focus, 'out') : null;
    const down_ = focus && g ? g.reach(focus, 'inn') : null;
    const lit = id => (focus ? up_.has(id) || down_.has(id) : id === pid || id === subject || rank.has(id) || (!subject && inTag.has(id)));
    const top = nodes.filter(n => (cited.get(n.id) || 0) >= 2 && n.id !== pid).sort((a, b) => cited.get(b.id) - cited.get(a.id));
    // labels: the paper itself, the hovered and selected ones, the lens's picks, then the most cited
    // (drawGraph places them, and any other when zoomed in)
    const want = [pid, hover, selected, ...picks.map(p => p.n.id), ...top.map(n => n.id)];
    const sel = g && selected && g.nodes.get(selected);
    const hov = g && hover && g.nodes.get(hover);
    const queue = (res && res.queue) || [];
    const reading = nodes.filter(n => n.state === 'queued').length;
    const h = cvRef.current ? cvRef.current.clientHeight : 600;
    look.current = g ? {
        version: (look.current ? look.current.version : 0) + 1, // the citations' layer is painted again on a new one
        pid, side, lit, focus, up: up_, down: down_, selected, hover, subject, alike, cited, want,
        label: n => (rank.has(n.id) ? rank.get(n.id) + ' · ' : '') + short(n.title || n.id, n.id === pid ? 60 : 38),
    } : null;

    return html`
    <div class="graph-page" ref=${pageRef}>
        <section class="graph-head">
            <div class="graph-head-row"><div class="graph-kicker">Citation graph${tag ? ' of a tag' : ''}</div><${OpenPaper} /></div>
            ${tag ? html`<h1><a href=${'/?rank=saved&tags=' + encodeURIComponent(tag) + (owner ? '&u=' + encodeURIComponent(owner) : '')}
                title="the tag's saved papers, as a list">${tag === 'all' ? 'All tags' : tag}</a>${owner && owner !== m.user ? html` <span class="muted small">of @${owner}</span>` : null}</h1>`
            : html`<h1>${center ? html`<a href=${center.url}><${MathText} text=${center.title || pid} /></a>` : pid}</h1>`}
            ${tag && res ? html`<p class="muted small">${tagNote(res, inTag.size, nodes, res.enrich_on && m.logged_in)}</p>` : null}
            <p class="muted small">${tag ? 'How the papers of this tag hang together, what they build on in common, and what came of them.' : 'Where this paper comes from, where it went, and what stands next to it.'} Time runs left to right
                ${' '}(what a paper cites lies to its left, what cites it to its right), height is topic, from the papers' embeddings, except that the papers most cited here are pulled to the middle, as landmarks.
                ${' '}Pick a question (Read first, Came after, Siblings) to light up its answers; hover a paper to trace its lineage, click one to spread out its citations${res && res.enrich_on && m.logged_in
                ? ', or to have the server read its references if nobody has yet (about a minute)' : ''}.</p>
            <label class="graph-spread" title="how far apart the papers are up and down: the dots keep their size and the graph gets taller than the view (drag it to see the rest), so crowded parts are easier to click">
                <span>Spacing</span>
                <input type="range" min="0.6" max="3" step="0.1" value=${spread} aria-label="spacing between the papers"
                    onInput=${e => changeSpread(Number(e.currentTarget.value))} />
                <span class="muted small">${spread < 1 ? 'tight' : spread > 1.05 ? 'wide' : 'normal'}</span>
            </label>
        </section>
        <div class="graph-wrap">
            <div class="graph-canvas" ref=${boxRef}>
                ${!res ? html`<div class="graph-loading muted">Gathering citations…</div>` : null}
                <canvas ref=${edgesRef} class="graph-edges" aria-hidden="true" />
                <canvas ref=${cvRef} class="graph-cv" onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up}
                    onPointerLeave=${() => { if (!drag.current) setHover(null); }}
                    role="img" aria-label=${'citation graph: ' + nodes.length + ' papers, ' + (g ? g.edges.size : 0) + ' citations; the lists beside it name them'} />
                ${hov && !drag.current ? html`<div class="graph-tip" style=${{
                    left: Math.min(hov.x * v.k + v.x + 14, (cvRef.current ? cvRef.current.clientWidth : 600) - 260) + 'px',
                    top: Math.min(hov.y * v.k + v.y + 14, h - 90) + 'px' }}>
                    <b><${MathText} text=${hov.title || hov.id} /></b>
                    <div class="muted">${hov.year}${hov.authors ? ' · ' + hov.authors : ''} · ${STATE_TEXT[hov.state]}${hov.state === 'new' && !hov.ghost && res && res.enrich_on && !m.logged_in ? ' (log in to have them read)' : ''}</div>
                    <div class="muted">${hov.ghost ? Math.round(100 * (hov.similarity || 0)) + '% alike in content, but no citation links it here. Click to add it.'
                        : 'cited by ' + (cited.get(hov.id) || 0) + ' here' + ((out.get(hov.id) || []).length ? ' · cites ' + out.get(hov.id).length + ' here' : '')}</div>
                </div>` : null}
                ${needLogin && g && g.nodes.get(needLogin) ? html`<div class="graph-toast" role="status">
                    <b>${short(g.nodes.get(needLogin).title || needLogin, 60)}</b>: its references haven't been read yet, so its citations can't be spread out.
                    ${' '}Reading them (about a minute) is for logged-in users. <a href="/profile">Log in or sign up</a>, it's free.
                    <button type="button" class="linkbtn" aria-label="close" onClick=${() => setNeedLogin(null)}>×</button>
                </div>` : null}
                <div class="graph-zoom">
                    <button type="button" class="btn btn-small" title="zoom in" aria-label="zoom in"
                        onClick=${() => zoomAt(cvRef.current.clientWidth / 2, cvRef.current.clientHeight / 2, 1.3)}>+</button>
                    <button type="button" class="btn btn-small" title="zoom out" aria-label="zoom out"
                        onClick=${() => zoomAt(cvRef.current.clientWidth / 2, cvRef.current.clientHeight / 2, 1 / 1.3)}>−</button>
                    <button type="button" class="btn btn-small" title="show the whole graph" onClick=${() => { fitted.current = true; fit(); paintSoon(); }}>Fit</button>
                </div>
                ${g && res ? html`<div class="graph-count">
                    <span><i class="lg past"></i>built on</span><span><i class="lg center"></i>${tag ? (subject ? 'selected paper' : 'in the tag') : 'this paper'}</span><span><i class="lg future"></i>built on it</span>
                    <span><i class="lg hollow"></i>not read yet</span><span><i class="lg saved"></i>yours</span>
                    ${ghostList.length ? html`<span><i class="lg ghost"></i>alike, not linked</span>` : null}
                    <span class="muted">${nodes.length} papers · ${g.edges.size} citations${reading ? ' · ' + reading + ' being read' : ''}</span>
                </div>` : null}
            </div>
            ${res && g ? html`<aside class="graph-side">
                <div class="graph-tabs graph-papertabs" role="tablist" aria-label="the papers you looked at">
                    <button type="button" role="tab" aria-selected=${!selected || selected === pid}
                        title=${tag ? 'the tag as a whole' : 'the paper this graph is about'}
                        onClick=${() => setSelected(pid || null)}>${tag ? (tag === 'all' ? 'All tags' : tag) : short(center ? center.title || pid : pid, 26)}</button>
                    ${tabs.filter(id => g.nodes.has(id)).map(id => html`<span key=${id} class="graph-ptab">
                        <button type="button" role="tab" aria-selected=${selected === id} title=${g.nodes.get(id).title || id}
                            onClick=${() => setSelected(id)}>${short(g.nodes.get(id).title || id, 26)}</button>
                        <button type="button" class="graph-ptab-x" aria-label=${'close the tab of ' + (g.nodes.get(id).title || id)}
                            title="close this tab" onClick=${() => closeTab(id)}>×</button></span>`)}
                </div>
                ${sel ? html`<${Selected} n=${sel} res=${res} m=${m} queue=${queue} cited=${cited} out=${out} busy=${busy} error=${actionError}
                    onExpand=${expand} onAnalyze=${analyze} isCenter=${sel.id === pid} />` : null}
                <div class="card graph-top graph-lens">
                    <div class="graph-tabs" role="tablist" aria-label="questions about the selected paper">
                        ${Object.entries(LENSES).map(([key, [name, text]]) => html`<button key=${key} type="button" role="tab"
                            aria-selected=${lens === key} title=${text} onClick=${() => setLens(key)}>${name}</button>`)}
                    </div>
                    <p class="muted small">${subject ? LENSES[lens][1] : TAG_LENSES[lens]}</p>
                    ${picks.length ? html`<ol>${picks.map(({ n, why }) => html`<li key=${n.id} class=${n.ghost ? 'ghost' : ''}>
                        <button type="button" class="linkbtn" onClick=${() => clickNode(n)}
                            onPointerEnter=${() => setHover(n.id)} onPointerLeave=${() => setHover(null)}>${short(n.title || n.id, 70)}</button>
                        <div class="muted small">${n.year}${n.authors ? ' · ' + n.authors : ''} · ${why}${n.saved && n.saved.length ? ' · ★ yours' : ''}</div></li>`)}</ol>`
                    : html`<p class="muted small"><i>${!subject ? TAG_EMPTY : lens === 'next' ? 'Nothing here cites it yet, and no newer paper is close in content.'
                        : lens === 'first' ? 'Its references haven\'t been read yet.'
                        : 'No paper here shares its references yet: spread out a few of its references or citing papers to find some.'}</i></p>`}
                </div>
            </aside>` : null}
        </div>
    </div>`;
};

// the selected paper: what it is, and what can be done with it
const Selected = ({ n, res, m, queue, cited, out, busy, error, onExpand, onAnalyze, isCenter }) => {
    const pos = queue.indexOf(n.id);
    return html`
    <div class=${'card graph-panel ' + n.state}>
        <div class="graph-panel-head muted small">
            <span>${n.year}${n.authors ? ' · ' + n.authors : ''}</span>
            ${n.saved.length ? html`<span class="graph-saved" title="in your tags">★ ${n.saved.join(', ')}</span>` : null}
        </div>
        <h2 class="graph-title"><a href=${n.url}><${MathText} text=${n.title || n.id} /></a></h2>
        <p class="muted small">
            ${STATE_TEXT[n.state]}${n.state === 'analyzed' && !n.readable ? ', but no reference list was found in it' : ''}
            ${n.state === 'queued' && pos >= 0 ? ' (number ' + (pos + 1) + ' in line, about ' + Math.max(1, Math.round(((pos + 1) * SECONDS_PER_PAPER) / 60)) + ' min)' : ''}.
            ${' '}Here it is cited by ${cited.get(n.id) || 0}${(out.get(n.id) || []).length ? ' and cites ' + out.get(n.id).length : ''}.</p>
        <${Err} msg=${error} />
        <div class="graph-actions">
            ${n.state === 'analyzed' && !n.expanded ? html`<button type="button" class="btn btn-small btn-primary" disabled=${busy}
                onClick=${() => onExpand(n.id)} title="add the papers it cites and the ones citing it">Spread out its citations</button>` : null}
            ${n.state === 'new' && res.enrich_on && m.logged_in ? html`<button type="button" class="btn btn-small btn-primary" disabled=${busy}
                onClick=${() => onAnalyze(n.id)} title=${'the server reads its reference list from ' + n.source + ', about a minute'}>Read its references</button>` : null}
            ${n.state === 'new' && !m.logged_in && res.enrich_on ? html`<div class="graph-needs-login">Its references haven't been read yet, so its citations can't be spread out.
                ${' '}Having them read is for logged-in users: <a class="btn btn-small btn-primary" href="/profile">Log in or sign up</a></div>` : null}
            ${!isCenter ? html`<a class="btn btn-small" ...${costly('graph', n.id)} title="a new graph around this paper">Start from here</a>` : null}
            ${n.here ? html`<a class="btn btn-small" ...${costly('similar', n.id)} title="papers like it, by their text">Similar</a>` : null}
            <a class="btn btn-small" href=${n.pdf}>pdf</a>
        </div>
    </div>`;
};
