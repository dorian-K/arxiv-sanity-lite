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

const YEAR_GAP = 120; // graph units between two years that have papers
const TOPIC_GAP = 150; // graph units per standard deviation on the topic axis
const POLL = 6000; // ms between looks at papers waiting to be read
const SECONDS_PER_PAPER = 60; // enrich_daemon.py: up to three requests to arxiv.org, 20 s apart

// the graph's state outside Preact: positions change every frame
class Graph {
    constructor(root) {
        this.root = root;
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
        const self = this.nodes.get(res.pid);
        self.expanded = true;
        self.ghost = false;
        this.layoutYears();
        this.alpha = Math.max(this.alpha, 0.9);
    }

    place(n, origin, ghost) {
        const y = n.topic !== undefined ? n.topic * TOPIC_GAP : origin.y;
        this.nodes.set(n.id, { ...n, ghost, x: origin.x + (Math.random() - 0.5) * 60, y: y + (Math.random() - 0.5) * 30, vx: 0, vy: 0, born: performance.now() });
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
    // vertically, and citations pull related papers to similar heights
    // push apart any two papers whose dots overlap, whatever the forces say: no paper may hide another
    collide(ns, cited) {
        const rs = ns.map(n => (n.ghost ? 7 : radius(n.id, cited, n.id === this.root)) + 5); // once, not per pair
        for (let pass = 0; pass < 2; pass++) {
            for (let i = 0; i < ns.length; i++) {
                const a = ns[i], ra = rs[i];
                for (let j = i + 1; j < ns.length; j++) {
                    const b = ns[j], min = ra + rs[j];
                    let dx = a.x - b.x, dy = a.y - b.y;
                    if (Math.abs(dx) > min || Math.abs(dy) > min) continue;
                    let d = Math.hypot(dx, dy);
                    if (d >= min) continue;
                    if (d < 0.01) { dx = Math.random() - 0.5; dy = Math.random() - 0.5; d = Math.hypot(dx, dy); }
                    const push = (min - d) / d / 2; // half each, mostly sideways in time, a bit in topic
                    a.x += dx * push; a.y += dy * push * 0.7;
                    b.x -= dx * push; b.y -= dy * push * 0.7;
                }
            }
        }
    }

    tick(dragging, cited) {
        if (this.alpha < 0.005) return false;
        const ns = [...this.nodes.values()];
        const k = this.alpha;
        for (let i = 0; i < ns.length; i++) {
            const a = ns[i];
            for (let j = i + 1; j < ns.length; j++) {
                const b = ns[j];
                let dx = a.x - b.x;
                if (Math.abs(dx) > 1.5 * YEAR_GAP) continue;
                if (Math.abs(dx) < 0.5) dx = Math.random() - 0.5;
                let dy = a.y - b.y;
                if (Math.abs(dy) < 0.5) dy = Math.random() - 0.5;
                const d2 = dx * dx + dy * dy;
                if (d2 > 40000) continue;
                const f = (700 * k) / Math.max(d2, 30);
                // twice as hard sideways: a crowded year spreads out along time rather than into a tall column
                a.vx += 2 * dx * f; a.vy += dy * f;
                b.vx -= 2 * dx * f; b.vy -= dy * f;
            }
        }
        for (const [ia, ib] of this.edges.values()) {
            const a = this.nodes.get(ia), b = this.nodes.get(ib);
            const dy = b.y - a.y;
            a.vy += dy * 0.012 * k; b.vy -= dy * 0.012 * k;
        }
        for (const n of ns) {
            const yx = this.yearX(n.year);
            n.vx += (yx - n.x) * 0.006 * k; // the year is a suggestion: a gentle pull, so crowded years spread sideways
            if (n.topic !== undefined) n.vy += (n.topic * TOPIC_GAP - n.y) * 0.03 * k; // its topic's height
            else n.vy -= n.y * 0.004 * k;
            if (n === dragging) { n.vx = 0; n.vy = 0; continue; }
            n.vx *= 0.6; n.vy *= 0.6;
            n.x += n.vx; n.y += n.vy;
            const half = (this.yearW.get(n.year) || YEAR_GAP) / 2 + YEAR_GAP * 0.3; // but never far into the next year
            n.x = Math.max(yx - half, Math.min(yx + half, n.x));
        }
        this.collide(ns, cited);
        this.alpha *= 0.985;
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

// everything a paper builds on (following its references) or that builds on it, as far as known
const reach = (start, next) => {
    const seen = new Set([start]), todo = [start];
    while (todo.length) for (const x of next.get(todo.pop()) || []) if (!seen.has(x)) { seen.add(x); todo.push(x); }
    return seen;
};

const FRESH = 900; // ms a new paper or citation is drawn in (an animation)
const radius = (id, cited, center) => (center ? 13 : 6 + 3.2 * Math.sqrt(cited.get(id) || 0));
// the citations as a few paths, one per look (side, dim or lit): a path per citation made the browser
// restyle and repaint a thousand elements every frame. new ones are drawn in, each on its own until then
const edgePaths = (g, now, classOf) => {
    const groups = new Map(), out = [];
    for (const [key, [ia, ib, born]] of g.edges) {
        const a = g.nodes.get(ia), b = g.nodes.get(ib);
        if (!a || !b) continue;
        const mx = (a.x + b.x) / 2;
        const d = `M${a.x.toFixed(1)},${a.y.toFixed(1)}C${mx.toFixed(1)},${a.y.toFixed(1)} ${mx.toFixed(1)},${b.y.toFixed(1)} ${b.x.toFixed(1)},${b.y.toFixed(1)}`;
        const cls = classOf(ia, ib);
        if (now - born < FRESH) { out.push([key, cls + ' fresh', d]); continue; }
        if (!groups.has(cls)) groups.set(cls, []);
        groups.get(cls).push(d);
    }
    for (const [cls, ds] of groups) out.push([cls, cls, ds.join('')]);
    return out;
};

// the years on the ruler, in screen x, leaving out those that would overlap the one before
const rulerYears = (g, v) => {
    const out = [];
    for (const y of g.years) {
        const x = g.yearX(y) * v.k + v.x;
        if (!out.length || x - out[out.length - 1][1] >= 40) out.push([y, x]);
    }
    return out;
};
const LENSES = {
    first: ['Read first', 'What this paper builds on, most cited around here first: the foundations to know before reading it.'],
    next: ['Came after', 'Papers citing it, newest first, then newer papers alike in content that don\'t cite it (a recent paper has barely been cited yet).'],
    siblings: ['Siblings', 'Papers working on the same thing: sharing the most of its references, or close in content with no citation between them.'],
};
const LENS_MAX = 10;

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
        <input name="paper" type="text" placeholder="Another paper: title, id or link" aria-label="title words, id or link of another paper (arXiv, ACL Anthology, PMLR, JMLR, CVF, NeurIPS, ISCA)"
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
    const m = me.use();
    const gRef = useRef(null);
    const svgRef = useRef(null);
    const [, setFrame] = useState(0);
    const [res, setRes] = useState(null); // the first answer: the center, the queue, whether reading is on
    const [error, setError] = useState('');
    const [selected, setSelected] = useState(pid);
    const [hover, setHover] = useState(null);
    const [lens, setLens] = useState('first');
    const alikeOf = useRef(new Map()); // pid -> the papers alike to it, from the server
    const [, setAlikeTick] = useState(0);
    const [busy, setBusy] = useState(false);
    const [actionError, setActionError] = useState('');
    const view = useRef({ x: 0, y: 0, k: 1 }); // pan and zoom
    const drag = useRef(null);
    const pointers = useRef(new Map());
    const fitted = useRef(false); // fit the view to the graph until the user moves it
    // at most one render per frame: wheel and pointer events come faster than that, and every render
    // draws the whole graph
    const pendingDraw = useRef(false);
    const redraw = () => {
        if (pendingDraw.current) return;
        pendingDraw.current = true;
        requestAnimationFrame(() => { pendingDraw.current = false; setFrame(f => f + 1); });
    };

    const fit = now => {
        const svg = svgRef.current, g = gRef.current;
        if (!svg || !g) return;
        const [x0, y0, x1, y1] = g.bounds();
        const w = svg.clientWidth, h = svg.clientHeight;
        const k = Math.min(1.6, 0.92 * Math.min(w / (x1 - x0 + 180), (h - 40) / (y1 - y0 + 90)));
        view.current = { k, x: w / 2 - ((x0 + x1) / 2) * k, y: 20 + (h - 20) / 2 - ((y0 + y1) / 2) * k };
        if (now === true) setFrame(f => f + 1);
        else redraw();
    };

    // the layout runs while it moves, and stops when it has settled
    const running = useRef(false);
    const run = () => {
        if (running.current) return;
        running.current = true;
        const step = () => {
            const g = gRef.current;
            if (!g) { running.current = false; return; }
            const moved = g.tick(drag.current && drag.current.node, g.stats().cited);
            if (fitted.current) fit(true);
            else setFrame(f => f + 1); // in a frame already
            if (moved || drag.current) requestAnimationFrame(step);
            else running.current = false;
        };
        requestAnimationFrame(step);
    };

    // the topic axis is the first paper's (root), so papers added later land on the same scale
    const fetchAround = id => api('/ui/graph?pid=' + encodeURIComponent(id) + '&root=' + encodeURIComponent(pid));

    // every answer is checked against the graph it was asked for: a response that arrives after
    // another paper's graph was opened (Back, "Start from here") must not be merged into that one
    const expand = id => {
        const g = gRef.current;
        setBusy(true); setActionError('');
        return fetchAround(id).then(r => {
            if (!g || gRef.current !== g) return;
            g.merge(r, id);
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
                setActionError('This paper is on arXiv too, as ' + r.same_as + ': its references are read there. Open its graph with “Start from here” on that paper, or the box at the top.');
                return;
            }
            n.state = r.state;
            if (r.state === 'analyzed') expand(id);
            redraw();
        }).catch(e => setActionError(e.message)).finally(() => setBusy(false));
    };

    // a new center: a new graph
    useEffect(() => {
        gRef.current = new Graph(pid);
        fitted.current = true;
        setRes(null); setError(''); setSelected(pid); setActionError('');
        if (!pid) return undefined;
        const g = gRef.current;
        fetchAround(pid).then(r => {
            if (gRef.current !== g) return; // another paper's graph by now
            g.merge(r, pid);
            setRes(r);
            const c = g.nodes.get(pid);
            c.x = g.yearX(c.year); c.y = 0;
            alikeOf.current = new Map([[pid, r.ghosts || []]]);
            g.setGhosts(pid, r.ghosts || []);
            // the paper this graph is about: read it right away if it hasn't been yet
            if (c.state === 'new' && r.enrich_on && me.get().logged_in) analyze(pid);
            run();
        }).catch(e => { if (gRef.current === g) setError(e.message); });
        return () => { gRef.current = null; };
    }, [pid]);

    // the selected paper's alike papers float around it (asked for once per paper)
    useEffect(() => {
        const g = gRef.current;
        const id = selected || pid;
        const n = g && g.nodes.get(id);
        if (!n || n.ghost || !res) return;
        const show = () => { if (gRef.current === g) { g.setGhosts(id, alikeOf.current.get(id) || []); run(); setAlikeTick(t => t + 1); } };
        if (alikeOf.current.has(id)) { show(); return; }
        api('/ui/graph/alike?pid=' + encodeURIComponent(id) + '&root=' + encodeURIComponent(pid))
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
                        if (now.state === 'analyzed') g.merge(r, n.id);
                        else Object.assign(n, now);
                        run();
                    }
                }).catch(() => {});
            }
        }, POLL);
        return () => clearInterval(timer);
    }, [pid]);

    // a click on a paper selects it, spreads out its citations if they are known, or asks for them
    const clickNode = n => {
        setSelected(n.id);
        if (n.ghost) { expand(n.id); return; } // onto the graph for real, with its citations
        if (n.state === 'analyzed' && !n.expanded) expand(n.id);
        else if (n.state === 'new' && res && res.enrich_on && m.logged_in) analyze(n.id);
        else redraw();
    };

    // pointer handling: drag a paper, drag the background to pan, wheel or pinch to zoom
    const toGraph = e => {
        const r = svgRef.current.getBoundingClientRect(), v = view.current;
        return [(e.clientX - r.left - v.x) / v.k, (e.clientY - r.top - v.y) / v.k];
    };
    const zoomAt = (cx, cy, factor) => {
        const v = view.current;
        const k = Math.min(6, Math.max(0.1, v.k * factor));
        view.current = { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k };
        fitted.current = false;
        redraw();
    };
    // the wheel and pinches zoom the graph wherever they happen over it (its buttons, legend and tooltip
    // too), never the page: a trackpad pinch is a wheel event with ctrlKey in Chrome and Firefox, and
    // gesture events in Safari
    const canvasRef = useRef(null);
    useEffect(() => {
        const box = canvasRef.current, svg = svgRef.current;
        if (!box || !svg) return undefined;
        const at = e => { const r = svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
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

    const down = (e, node) => {
        e.stopPropagation();
        try { svgRef.current.setPointerCapture(e.pointerId); } catch (err) { /* a pointer that is gone already */ }
        pointers.current.set(e.pointerId, [e.clientX, e.clientY]);
        if (pointers.current.size === 2) { drag.current = { pinch: true }; return; }
        drag.current = { node, x: e.clientX, y: e.clientY, moved: false, vx: view.current.x, vy: view.current.y };
    };
    const move = e => {
        const d = drag.current;
        if (!d) return;
        const before = pointers.current.get(e.pointerId);
        pointers.current.set(e.pointerId, [e.clientX, e.clientY]);
        if (d.pinch && pointers.current.size === 2 && before) {
            const [a, b] = [...pointers.current.values()];
            const other = [...pointers.current.entries()].find(([id]) => id !== e.pointerId)[1];
            const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
            const r = svgRef.current.getBoundingClientRect();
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
            redraw();
        }
    };
    const up = e => {
        pointers.current.delete(e.pointerId);
        const d = drag.current;
        drag.current = null;
        if (d && !d.moved && !d.pinch && d.node) clickNode(d.node);
        else if (d && !d.moved && !d.pinch && !d.node) setSelected(null);
    };

    if (!pid || error) {
        return html`<div class="page"><section class="card">
            <h1>Citation graph</h1>
            ${pid ? html`<p class="form-error">${error}</p>` : html`<p class="muted">Which paper's graph should it show?</p>`}
            <${OpenPaper} />
        </section></div>`;
    }
    const g = gRef.current;
    const v = view.current;
    const center = g && g.nodes.get(pid);
    const { cited, out, inn } = g ? g.stats() : { cited: new Map(), out: new Map(), inn: new Map() };
    // which side of the center a paper is on, for its color
    const ancestors = g ? g.reach(pid, 'out') : new Set(), descendants = g ? g.reach(pid, 'inn') : new Set();
    const side = id => (id === pid ? 'center' : ancestors.has(id) ? 'past' : descendants.has(id) ? 'future' : 'other');
    const all = g ? [...g.nodes.values()] : [];
    const nodes = all.filter(n => !n.ghost);
    // the lenses look at the selected paper (else this page's): what to read before it, after it, beside it
    const subject = g && selected && g.nodes.get(selected) && !g.nodes.get(selected).ghost ? selected : pid;
    const sim = new Map((alikeOf.current.get(subject) || []).map(x => [x.id, x.similarity]));
    const alike = g ? [...sim.keys()].map(id => g.nodes.get(id)).filter(Boolean) : [];
    const ghostList = all.filter(n => n.ghost);
    const picks = g ? lensPicks(lens, { g, pid: subject, cited, out, ancestors: g.reach(subject, 'out'), descendants: g.reach(subject, 'inn'), alike, sim }) : [];
    const rank = new Map(picks.map((p, i) => [p.n.id, i + 1]));
    const focus = hover;
    const up_ = focus && g ? g.reach(focus, 'out') : null;
    const down_ = focus && g ? g.reach(focus, 'inn') : null;
    const lit = id => (focus ? up_.has(id) || down_.has(id) : id === pid || id === subject || rank.has(id));
    const top = nodes.filter(n => (cited.get(n.id) || 0) >= 2 && n.id !== pid).sort((a, b) => cited.get(b.id) - cited.get(a.id));
    // labels: the paper itself, the hovered and selected ones, then the most cited, then (zoomed in)
    // any; one is left out where it would cover a label already placed, so they never pile up
    const want = [pid, hover, selected, ...picks.map(p => p.n.id), ...top.map(n => n.id), ...(v.k > 1.2 ? nodes.map(n => n.id) : [])];
    const labeled = new Set(), boxes = [];
    for (const id of want) {
        const n = id && g && g.nodes.get(id);
        if (!n || labeled.has(id) || !lit(id)) continue; // faded papers keep quiet
        const w = (Math.min(n.title.length || 10, id === pid ? 60 : 38) + (rank.has(id) ? 3 : 0)) * 6.6, sx = n.x * v.k + v.x, sy = n.y * v.k + v.y - 18;
        const box = [sx - w / 2, sy - 8, sx + w / 2, sy + 8];
        const free = !boxes.some(b => b[0] < box[2] && box[0] < b[2] && b[1] < box[3] && box[1] < b[3]);
        if (free || id === hover || id === selected) { labeled.add(id); boxes.push(box); }
        if (labeled.size > 40) break;
    }
    const sel = g && selected && g.nodes.get(selected);
    const hov = g && hover && g.nodes.get(hover);
    const queue = (res && res.queue) || [];
    const reading = nodes.filter(n => n.state === 'queued').length;
    const now = performance.now();
    // papers keep a readable size when the view is zoomed out to fit a wide graph
    const grow = v.k < 1 ? Math.pow(1 / v.k, 0.65) : 1;
    const h = svgRef.current ? svgRef.current.clientHeight : 600;

    return html`
    <div class="graph-page">
        <section class="graph-head">
            <div class="graph-head-row"><div class="graph-kicker">Citation graph</div><${OpenPaper} /></div>
            <h1>${center ? html`<a href=${center.url}><${MathText} text=${center.title || pid} /></a>` : pid}</h1>
            <p class="muted small">Where this paper comes from, where it went, and what stands next to it. Time runs left to right
                ${' '}(what a paper cites lies to its left, what cites it to its right), height is topic, from the papers' embeddings.
                ${' '}Pick a question (Read first, Came after, Siblings) to light up its answers; hover a paper to trace its lineage, click one to spread out its citations${res && res.enrich_on && m.logged_in
                ? ', or to have the server read its references if nobody has yet (about a minute)' : ''}.</p>
        </section>
        <div class="graph-wrap">
            <div class="graph-canvas" ref=${canvasRef}>
                ${!res ? html`<div class="graph-loading muted">Gathering citations…</div>` : null}
                <svg ref=${svgRef} class="graph-svg" onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up}
                     onPointerDown=${e => down(e, null)} role="img" aria-label="citation graph">
                    <g transform=${`translate(${v.x},${v.y}) scale(${v.k})`}>
                        ${g ? g.years.map((y, i) => html`<rect key=${'b' + y} class=${'graph-band' + (i % 2 ? ' odd' : '')}
                            x=${g.yearX(y) - g.yearW.get(y) / 2} y="-20000" width=${g.yearW.get(y)} height="40000" />`) : null}
                        ${g ? edgePaths(g, now, (ia, ib) => {
                            const onPath = focus && lit(ia) && lit(ib) && (up_.has(ia) && up_.has(ib) || down_.has(ia) && down_.has(ib));
                            return 'graph-edge ' + side(ia === pid ? ib : ia) + (focus ? (onPath ? ' on' : ' dim') : lit(ia) && lit(ib) ? '' : ' dim');
                        }).map(([key, cls, d]) => html`<path key=${key} class=${cls} d=${d} pathLength="1" />`) : null}
                        ${g ? alike.map(n => {
                            const a = g.nodes.get(subject);
                            return a ? html`<line key=${'~' + n.id} class=${'graph-thread' + (lit(n.id) ? '' : ' dim')}
                                x1=${a.x} y1=${a.y} x2=${n.x} y2=${n.y} />` : null;
                        }) : null}
                        ${ghostList.map(n => html`<g key=${n.id} class=${'graph-node graph-ghost' + (lit(n.id) ? '' : ' dim') + (n.id === selected ? ' selected' : '')}
                                transform=${`translate(${n.x},${n.y})`} onPointerDown=${e => down(e, n)}
                                onPointerEnter=${() => setHover(n.id)} onPointerLeave=${() => setHover(x => (x === n.id ? null : x))}>
                            <circle class="graph-dot" r=${7 * grow} />
                            ${labeled.has(n.id) ? html`<text class="graph-label" y=${-7 * grow - 6 / v.k}
                                style=${{ fontSize: 12 / v.k + 'px' }}>${rank.has(n.id) ? rank.get(n.id) + ' · ' : ''}${short(n.title || n.id)}</text>` : null}
                        </g>`)}
                        ${nodes.map(n => {
                            const r = radius(n.id, cited, n.id === pid) * grow;
                            const cls = 'graph-node ' + side(n.id) + ' ' + n.state + (n.saved.length ? ' saved' : '') + (n.here ? '' : ' away')
                                + (n.id === selected ? ' selected' : '') + (lit(n.id) ? '' : ' dim') + (now - n.born < FRESH ? ' fresh' : '');
                            return html`<g key=${n.id} class=${cls} transform=${`translate(${n.x},${n.y})`}
                                    onPointerDown=${e => down(e, n)} onPointerEnter=${() => setHover(n.id)}
                                    onPointerLeave=${() => setHover(x => (x === n.id ? null : x))}>
                                ${n.saved.length ? html`<circle class="graph-halo" r=${r + 5} />` : null}
                                <circle class="graph-dot" r=${r} />
                                ${n.state === 'queued' ? html`<circle class="graph-scan" r=${r + 4} pathLength="1" />` : null}
                                ${labeled.has(n.id) ? html`<text class="graph-label" y=${-r - 6 / v.k} style=${{ fontSize: 12 / v.k + 'px' }}>
                                    ${rank.has(n.id) ? rank.get(n.id) + ' · ' : ''}${short(n.title || n.id, n.id === pid ? 60 : 38)}</text>` : null}
                            </g>`;
                        })}
                    </g>
                    ${g ? html`<g class="graph-years">
                        <rect x="0" y="0" width="100%" height="24" class="graph-ruler" />
                        ${rulerYears(g, v).map(([y, x]) => html`<text key=${y} x=${x} y="16">${y}</text>`)}
                    </g>` : null}
                </svg>
                ${hov && !drag.current ? html`<div class="graph-tip" style=${{
                    left: Math.min(hov.x * v.k + v.x + 14, (svgRef.current ? svgRef.current.clientWidth : 600) - 260) + 'px',
                    top: Math.min(hov.y * v.k + v.y + 14, h - 90) + 'px' }}>
                    <b><${MathText} text=${hov.title || hov.id} /></b>
                    <div class="muted">${hov.year}${hov.authors ? ' · ' + hov.authors : ''} · ${STATE_TEXT[hov.state]}</div>
                    <div class="muted">${hov.ghost ? Math.round(100 * (hov.similarity || 0)) + '% alike in content, but no citation links it here. Click to add it.'
                        : 'cited by ' + (cited.get(hov.id) || 0) + ' here' + ((out.get(hov.id) || []).length ? ' · cites ' + out.get(hov.id).length + ' here' : '')}</div>
                </div>` : null}
                <div class="graph-zoom">
                    <button type="button" class="btn btn-small" title="zoom in" aria-label="zoom in"
                        onClick=${() => zoomAt(svgRef.current.clientWidth / 2, svgRef.current.clientHeight / 2, 1.3)}>+</button>
                    <button type="button" class="btn btn-small" title="zoom out" aria-label="zoom out"
                        onClick=${() => zoomAt(svgRef.current.clientWidth / 2, svgRef.current.clientHeight / 2, 1 / 1.3)}>−</button>
                    <button type="button" class="btn btn-small" title="show the whole graph" onClick=${() => { fitted.current = true; fit(); }}>Fit</button>
                </div>
                ${g && res ? html`<div class="graph-count">
                    <span><i class="lg past"></i>built on</span><span><i class="lg center"></i>this paper</span><span><i class="lg future"></i>built on it</span>
                    <span><i class="lg hollow"></i>not read yet</span><span><i class="lg saved"></i>yours</span>
                    ${ghostList.length ? html`<span><i class="lg ghost"></i>alike, not linked</span>` : null}
                    <span class="muted">${nodes.length} papers · ${g.edges.size} citations${reading ? ' · ' + reading + ' being read' : ''}</span>
                </div>` : null}
            </div>
            ${res && g ? html`<aside class="graph-side">
                ${sel ? html`<${Selected} n=${sel} res=${res} m=${m} queue=${queue} cited=${cited} out=${out} busy=${busy} error=${actionError}
                    onExpand=${expand} onAnalyze=${analyze} isCenter=${sel.id === pid} />` : null}
                <div class="card graph-top graph-lens">
                    <div class="graph-lenses" role="tablist">
                        ${Object.entries(LENSES).map(([key, [name, text]]) => html`<button key=${key} type="button" role="tab"
                            aria-selected=${lens === key} class=${'btn btn-small' + (lens === key ? ' btn-primary' : '')} title=${text}
                            onClick=${() => setLens(key)}>${name}</button>`)}
                    </div>
                    <p class="muted small">${LENSES[lens][1]}</p>
                    ${picks.length ? html`<ol>${picks.map(({ n, why }) => html`<li key=${n.id} class=${n.ghost ? 'ghost' : ''}>
                        <button type="button" class="linkbtn" onClick=${() => clickNode(n)}
                            onPointerEnter=${() => setHover(n.id)} onPointerLeave=${() => setHover(null)}>${short(n.title || n.id, 70)}</button>
                        <div class="muted small">${n.year}${n.authors ? ' · ' + n.authors : ''} · ${why}${n.saved && n.saved.length ? ' · ★ yours' : ''}</div></li>`)}</ol>`
                    : html`<p class="muted small"><i>${lens === 'next' ? 'Nothing here cites it yet, and no newer paper is close in content.'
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
            ${n.state === 'new' && !m.logged_in ? html`<span class="muted small"><a href="/profile">Log in</a> to have its references read.</span>` : null}
            ${!isCenter ? html`<a class="btn btn-small" ...${costly('graph', n.id)} title="a new graph around this paper">Start from here</a>` : null}
            ${n.here ? html`<a class="btn btn-small" ...${costly('similar', n.id)} title="papers like it, by their text">Similar</a>` : null}
            <a class="btn btn-small" href=${n.pdf}>pdf</a>
        </div>
    </div>`;
};
