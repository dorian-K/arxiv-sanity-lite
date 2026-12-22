// the main page, / and its ?rank=...: a list of papers (recommendations, a tag's saved papers,
// search, newest, similar to a paper), with the user's tags, the tabs of a tag and the
// ranking's settings. every choice changes the address and fetches /ui/list with it
import { matcher } from 'app/highlight';
import { html, setShared, useState, useEffect, useRef, useContext, me, api, useData, load, refetch, navigate, withOwner, keepDraft, takeDraft, placeCursor, location, tagRequest, canEdit, Err, useAction, prefetchOnHover, costly } from 'app/lib';
import { Page, Reveal, PaperList, Skeleton, ViewSwitch, WordList, TagCheck, ViewBanner, tagUrl, FOR_YOU_DAYS, withMadeTags } from 'app/papers';

// a page address -> the address of its data
export const listPath = url => '/ui/list' + url.search;
// on hover, only lists that cost nothing to make: a hovered Recommended chip would train a model
// (and use up the user's rate limit) for a page they may never open
const CHEAP = ['saved', 'unread', 'down', 'cited', 'citing', 'references', 'time'];
prefetchOnHover(url => (url.pathname === '/' && CHEAP.includes(url.searchParams.get('rank')) && !url.searchParams.get('q') ? listPath(url) : null));

const TABS = ['saved', 'unread', 'down', 'cited'];
const SLOW_RANKS = ['tags', 'pid']; // they train a model: a skeleton of the list meanwhile

// a chip in the tag row switches the tag and keeps what is shown: the same tab, the same time window
const chipUrl = (g, tag) => (TABS.includes(g.rank)
    ? '/?rank=' + g.rank + '&tags=' + encodeURIComponent(tag)
    : tagUrl(tag, g.rank === 'tags' ? g.time_filter : FOR_YOU_DAYS)) + (g.published ? '&published=yes' : '');

const Tag = ({ tag: t, g }) => {
    const active = ['tags', ...TABS].includes(g.rank) && g.tags === t.name;
    return html`
        <span class=${'chip chip-tag chip-count' + (t.name === 'all' ? ' rel_utag_all' : '') + (active ? ' active' : '')}>
            <a href=${chipUrl(g, t.name)} data-prefetch>${t.name === 'all' ? 'All tags' : t.name}${t.n !== undefined ? html` <small>${t.n}</small>` : null}</a>
        </span>`;
};

const TagList = ({ tags, g, d }) => html`
    <section id="tagwrap"><div id="tagList">
        <span class="taglabel">${d.viewing ? '@' + d.owner + "'s tags" : 'Your tags'}</span>
        ${tags.map(t => html`<${Tag} key=${t.name} tag=${t} g=${g} />`)}
    </div></section>`;

// the page's address with one setting changed: the bare / with its defaults spells them out first,
// so only the one choice changes
const withSetting = (g, set) => {
    const q = new URLSearchParams(window.location.search);
    if (!q.has('rank')) {
        q.set('rank', g.rank); q.set('tags', g.tags); q.set('skip_have', g.skip_have);
        if (g.time_filter) q.set('time_filter', g.time_filter);
    }
    set(q);
    q.delete('page_number');
    return '/?' + q.toString();
};

const PubFilter = ({ g }) => html`
    <label class="pubfilter" title="Only papers whose authors say where they were accepted or published (a conference, journal or workshop), taken from the arXiv comment or journal reference. Not verified: authors fill these in themselves, and often only later, so recent papers and some published ones won't show up">
        <input type="checkbox" checked=${g.published}
               onChange=${e => navigate(withSetting(g, q => (e.target.checked ? q.set('published', 'yes') : q.delete('published'))))} /> accepted / published only
    </label>`;

const WINDOWS = [['7', 'last 7 days'], ['30', 'last 30 days'], ['365', 'last year'], ['', 'any time']];

// the page of one tag (or of all): what (tabs), over how long, and how it is shown
// (tail: the view switch, where no tools line follows to hold it)
const TagHead = ({ d, g, editable, tail }) => {
    const all = g.tags === 'all';
    const where = all ? '' : ' to ' + g.tags;
    const q = '&tags=' + encodeURIComponent(g.tags) + (g.published ? '&published=yes' : '');
    const tab = (rank, label, title, extra = '') => html`
        <a href=${'/?rank=' + rank + q + extra} class=${g.rank === rank ? 'active' : ''} title=${title} data-prefetch>${label}</a>`;
    const deleteTag = () => {
        if (!confirm("Delete the tag '" + g.tags + "'? Its saved papers and downvotes are forgotten (the papers stay in the database).")) return;
        tagRequest('/del/' + encodeURIComponent(g.tags)).then(() => navigate('/')).catch(() => {});
    };
    const windows = WINDOWS.some(([v]) => v === g.time_filter) ? WINDOWS : [...WINDOWS, [g.time_filter, 'last ' + g.time_filter + ' days']];
    const mine = editable;
    return html`
    <section id="taghead">
        <h1>${d.viewing ? html`<span class="muted">@${d.owner} /</span> ` : null}${all ? 'All tags' : g.tags}
            ${!all && mine ? html`<button type="button" class="linkbtn deltag" onClick=${deleteTag}>delete tag</button>` : null}</h1>
        <div class="tabrow">
            <nav class="tabs" aria-label=${g.tags}>
                ${tab('tags', 'Recommended', 'new papers that match ' + (all ? 'your tags' : 'this tag') + ', best first',
                      '&time_filter=' + (g.time_filter || d.for_you_days) + '&skip_have=yes' + (g.mix === 'turns' ? '&mix=turns' : ''))}
                ${tab('saved', 'Saved (' + d.n_saved + ')', 'the papers you saved' + where)}
                ${tab('unread', 'To read (' + d.n_unread + ')', "the papers you saved" + where + " that you haven't marked as read")}
                ${tab('down', "Doesn't fit (" + d.n_down + ')', "papers you rated 👎 doesn't fit for " + (all ? 'one of your tags' : 'this tag'))}
                ${tab('cited', 'Cited (' + d.n_cited + ')', 'papers that the papers you saved' + where + ' cite, the most cited first')}
            </nav>
            ${g.rank === 'tags' ? html`
            <label class="window" title="only papers that came out in this time">
                <select aria-label="time window" value=${g.time_filter}
                        onChange=${e => navigate(withSetting(g, x => (e.target.value ? x.set('time_filter', e.target.value) : x.delete('time_filter'))))}>
                    ${windows.map(([v, label]) => html`<option key=${v} value=${v}>${label}</option>`)}
                </select>
            </label>` : null}
        </div>
        <div class="headline"><p class="muted">
            ${g.rank === 'tags' ? (all && g.mix === 'turns' ? 'Each of your tags picks its best papers in turn; the label on a paper says which.'
                : all ? 'Ranked by how well they match all ' + d.n_saved + ' papers you saved.'
                : 'Ranked by how well they match the ' + d.n_saved + ' papers you saved here.' + (mine ? ' 👍 / 👎 teach it what you want.' : ''))
            : g.rank === 'unread' ? "Saved papers you haven't read yet, newest first." + (mine ? ' Tick "read" on one when you have; it stays until you reload.' : '')
            : g.rank === 'cited' ? 'Papers that the papers you saved' + where + ' cite, the ones most of them cite first; the ones you saved are left out.'
            : g.rank === 'down' ? "Rated 👎 doesn't fit for " + (all ? 'one of your tags' : 'this tag') + ': only that tag learns from them and leaves them out.' + (mine ? ' Click the tag on a card to change it.' : '')
            : 'Newest first.'}
        </p><${PubFilter} g=${g} />${tail}</div>
    </section>`;
};

// someone else's tag: take it over to vote on it and get its recommendations yourself
const CopyTag = ({ d, g }) => {
    const m = me.use();
    const [as, setAs] = useState(g.tags);
    const [state, run] = useAction();
    if (!m.user || m.readonly) {
        return html`<section class="copytag"><p class="muted"><a href="/profile">Log in</a> to copy this tag to your account and rate its papers yourself.</p></section>`;
    }
    const submit = e => {
        e.preventDefault();
        run(() => api('/copy_tag', { owner: d.owner, tag: g.tags, as }), 'Copying the tag…').then(r => r && navigate(r.url, { own: true }));
    };
    return html`
    <section class="copytag">
        <form onSubmit=${submit}>
            <label>Copy to my tags as
                <input class="form-control" value=${as} onInput=${e => setAs(e.target.value)} maxLength="100" required /></label>
            <button type="submit" class="btn btn-primary btn-small" disabled=${state.busy}>Copy</button>
            <span class="muted">its saved papers and downvotes, into your own tag of that name (merged if you have one)</span>
        </form>
        <${Err} msg=${state.error} />
    </section>`;
};

// how the model ranks; every option says what it does, as a tooltip and in a line below it. its button stays where
// it is and the form opens under the whole line (user: "Advanced" jumped, and didn't look like it opens a big menu)
const customRanking = g => Boolean(g.svm_c || g.feats !== 'auto' || g.model !== 'auto' || g.mix !== 'one');
const SettingsIcon = () => html`<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">
    <path d="M4 7h9M19 7h1M4 17h1M11 17h9" /><circle cx="16" cy="7" r="2.6" /><circle cx="8" cy="17" r="2.6" /></svg>`;
const RankingForm = ({ g, d }) => {
    const submit = e => {
        e.preventDefault();
        const q = new URLSearchParams(new FormData(e.target));
        if (d.viewing && d.owner) q.set('u', d.owner);
        navigate('/?' + q.toString());
    };
    const feats = g.has_emb ? ['auto', 'tfidf', 'emb', 'concat', 'fusion'] : ['tfidf'];
    return html`
        <form id="optgrid" onSubmit=${submit}>
            ${['rank', 'pid', 'time_filter', 'skip_have'].map(k => html`<input key=${k} type="hidden" name=${k} value=${g[k]} />`)}
            ${g.rank === 'tags' ? html`
            <label title="Which of the tags to rank by: one name, several separated by commas, or all">tags
                <input name="tags" type="text" value=${g.tags} placeholder="e.g. all, or rl,vision" />
                <small>one, several (a,b) or all</small>
            </label>
            <label title="How several tags (or all) are combined. One model: trained on the papers of all the tags together, one ranking (fast). Per tag, in turns: one model per tag, and the tags take turns picking their best paper, each labeled with its tag; better with unrelated topics, but takes a few seconds per tag">several tags
                <select name="mix" value=${g.mix}>
                    <option value="one">one model</option>
                    <option value="turns">per tag, in turns</option>
                </select>
                <small>per tag: better for unrelated topics, slower</small>
            </label>` : html`<input type="hidden" name="tags" value=${g.tags} />`}
            <label title="What a paper looks like to the model. tfidf: the words of its title and abstract. emb: a neural text embedding that also catches meaning without shared words. concat: both together (usually best). fusion: two separate models, scores averaged. auto picks the tuned default">features
                <select name="feats" value=${g.feats}>
                    ${feats.map(f => html`<option key=${f} value=${f}>${f}${f === 'auto' ? ' (' + g.eff_feats + ')' : ''}</option>`)}
                </select>
                <small>how papers are compared; auto is tuned</small>
            </label>
            <label title="The model that learns from your saved papers. svm: every other paper counts as a 'no' (the original arxiv-sanity). logreg: a random sample of papers counts as 'no', and your 'doesn't fit' papers more. lda: compares your papers' average with everyone else's, no training loop; much faster, slightly worse matches. auto picks the tuned default">model
                <select name="model" value=${g.model}>
                    ${['auto', 'svm', 'logreg', 'lda'].map(x => html`<option key=${x} value=${x}>${x}${x === 'auto' ? ' (' + g.eff_model + ')' : ''}</option>`)}
                </select>
                <small>what learns from your papers; auto is tuned</small>
            </label>
            <label title="How closely the model follows your saved papers. Lower: smoother, broader matches. Higher: sticks closer to exactly what you saved. Empty = tuned default">regularization C
                <input name="svm_c" type="text" value=${g.svm_c} placeholder=${'default: ' + g.default_c} />
                <small>${g.eff_feats} + ${g.eff_model} uses ${g.default_c}${g.eff_feats === 'fusion' ? ' (tfidf / emb)' : ''} by default; lower = broader matches</small>
            </label>
            <button type="submit" class="btn">Apply</button>
        </form>`;
};

// the tools of a ranking: why these papers, how well the tag hangs together, advanced settings
const Tools = ({ d, g, single, tail }) => {
    const [showWords, setShowWords] = useState(false);
    const custom = customRanking(g);
    const [settings, setSettings] = useState(custom);
    return html`
    <div class="tools">
        ${d.words.length ? html`<button type="button" class="linkbtn" aria-expanded=${showWords} onClick=${() => setShowWords(s => !s)}
            title="the words that count most for and against a paper in this ranking">why these papers?</button>` : null}
        ${single ? html`<${TagCheck} tag=${g.tags} />` : null}
        ${single || (g.rank === 'tags' && g.tags === 'all') ? html`<a ...${costly('taggraph', 'tag=' + encodeURIComponent(g.tags) + '&u=' + encodeURIComponent(d.viewing ? d.owner : me.get().user))}
            title="the saved papers on a citation graph: what they build on in common, and what came of them">citation graph of ${single ? 'this tag' : 'all tags'}</a>` : null}
        <button type="button" class=${'btn btn-small rank-settings' + (settings ? ' on' : '')} aria-expanded=${settings} aria-controls="rankform"
            onClick=${() => setSettings(s => !s)} title=${'how papers are ranked: features, model, how closely it follows you' + (custom ? ' (changed from the defaults here)' : '')}>
            <${SettingsIcon} /> Ranking settings${custom ? ' (changed)' : ''}<span class="chev" aria-hidden="true"></span></button>
        ${tail}
    </div>
    ${settings ? html`<${Reveal} key="settings" id="rankform" still=${custom}><${RankingForm} g=${g} d=${d} /></${Reveal}>` : null}
    ${showWords && d.words.length ? html`<${Reveal} key="words"><section id="wordwrap"><${WordList} words=${d.words} desc=${d.words_desc} /></section></${Reveal}>` : null}`;
};

const Welcome = ({ d, m }) => {
    if (d.viewing) return null;
    if (!m.user) {
        return html`<div id="log-fun-warn"><b>Arxiv Resanity</b> finds the new arXiv papers you care about: save a few you like into a tag,
            and it ranks every new paper against it, with a weekly digest. <a href="/profile">Log in or sign up</a> to start.</div>`;
    }
    if (m.readonly) return html`<div id="log-fun-warn">👁 Viewing <b>${m.user}</b>'s tags read-only. <a href="/profile">Log in</a> to make changes.</div>`;
    if (d.tags.length) return null;
    return html`
    <section class="card onboarding">
        <h1>Welcome! Three steps to your recommendations</h1>
        <ol>
            <li><b>Find a few papers you like</b>: search below, browse the <a href="/?rank=time">newest</a>, or paste arXiv links on the <a href="/import">add</a> page.</li>
            <li><b>Hit "Rate…"</b> on each and name a tag for it, like <i>diffusion</i> or <i>robot learning</i>. One tag per topic you follow; 👍 Fits saves a paper to it.</li>
            <li><b>Your tags then show up here</b>, each with the best new papers for it (this page opens on them from then on). 👎 Doesn't fit on a bad match makes that tag better, and every Sunday your <a href="/digest">digest</a> collects the week's best.</li>
        </ol>
    </section>`;
};

// search on its own: it doesn't take over the filters of the page it was typed on. it searches as you type
// (user: "super snappy"): after a short pause the results come in place, one request at a time per tab
// (the next one goes when the last is back, with what is typed by then), and the address follows without
// a new history entry per letter. Ctrl+K (⌘K) or / jumps to it, and coming back to the tab puts the
// cursor in it when it is on screen and nothing else is being typed into
const TYPE_PAUSE = 120; // ms without a key before a search goes out
const FINE = typeof matchMedia !== 'undefined' && matchMedia('(pointer: fine)').matches; // no touch keyboard to pop up
const MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
const typing = el => el && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName));
const onScreen = el => { const r = el.getBoundingClientRect(); return r.bottom > 0 && r.top < window.innerHeight && r.width > 0; };
const Search = ({ q, d }) => {
    const [value, setValue] = useState(q);
    const field = useRef(null);
    const live = useRef({ timer: 0, busy: false, next: null, own: new Set(), entered: 0 });
    // the query of the page shown, except when it is one this box searched as it was typed into: the box
    // has more letters by then (back and forward, links and Enter still set it)
    useEffect(() => { if (!live.current.own.has(q) || document.activeElement !== field.current) setValue(q); }, [q]);
    const grab = () => { const el = field.current; if (el) { el.focus({ preventScroll: true }); el.select(); } };
    useEffect(() => {
        // the box is ready to type into when the site opens (user request); never taken from a field in use
        if (FINE && !typing(document.activeElement)) field.current && field.current.focus({ preventScroll: true });
        const key = e => {
            if ((e.key === 'k' || e.key === 'K') && (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey) { e.preventDefault(); grab(); }
            else if (e.key === '/' && !e.ctrlKey && !e.metaKey && !e.altKey && !typing(document.activeElement)) { e.preventDefault(); grab(); }
        };
        // back from another tab or window: the cursor goes in the box, unless something else has it or
        // text is selected (someone copying from the page)
        const back = () => {
            const el = field.current, sel = window.getSelection && window.getSelection();
            if (!FINE || !el || document.visibilityState === 'hidden' || !onScreen(el)) return;
            if (typing(document.activeElement) && document.activeElement !== el) return;
            if (sel && !sel.isCollapsed && document.activeElement !== el) return;
            grab();
        };
        const vis = () => document.visibilityState === 'visible' && back();
        const pop = () => live.current.own.clear(); // back and forward: the box follows the page
        const d = takeDraft(); // typed in the box of the papers on the device, as the site came back
        if (d) { field.current.value = d.text; placeCursor(field.current, d); type(d.text); }
        window.addEventListener('popstate', pop);
        document.addEventListener('keydown', key);
        window.addEventListener('focus', back);
        document.addEventListener('visibilitychange', vis);
        return () => {
            document.removeEventListener('keydown', key);
            window.removeEventListener('focus', back);
            document.removeEventListener('visibilitychange', vis);
            window.removeEventListener('popstate', pop);
            keepDraft(field.current);
            clearTimeout(live.current.timer);
        };
    }, []);
    const target = text => {
        const p = new URLSearchParams({ q: text });
        if (d && d.viewing && d.owner) p.set('u', d.owner);
        return withOwner(new URL('/?' + p.toString(), window.location.href)).href;
    };
    // the address on screen, whoever's it says it is: app.js adds ?u= to a page just opened, which is no move
    const here = () => { const u = new URL(window.location.href); u.searchParams.delete('u'); return u.href; };
    // the results of what is typed replace each other in the history, and Enter replaces them too: back
    // goes to the page before the search, not to "transfo"
    const go = (to, enter) => {
        const L = live.current;
        const ours = here() === L.typedHref;
        navigate(to, { replace: ours || (!enter && Boolean(new URLSearchParams(window.location.search).get('q'))) });
        L.typedHref = enter ? null : here();
    };
    // one typed search at a time: when it is back, its page shows (from the data cache, at once), even with
    // more typed meanwhile (results keep coming while you type), and the newest text goes next
    const run = () => {
        const L = live.current;
        if (L.busy || L.next === null) return;
        const text = L.next;
        L.next = null;
        L.busy = true;
        const to = target(text);
        const from = here(), entered = L.entered; // only this box's own searches move the page while one is out
        load(listPath(new URL(to, window.location.href))).then(
            () => {
                // Enter, a link or back went elsewhere meanwhile: that page stays (Enter on "diffusion"
                // once showed the "dif" typed before it)
                if (here() !== from || L.entered !== entered) return; // (Enter on the page shown: same address)
                if (field.current && field.current.value.trim() === '') return; // cleared meanwhile
                L.own.add(text);
                go(to, false);
            },
            () => {}, // busy or limited: the results on screen stay, Enter says what went wrong
        ).finally(() => { L.busy = false; run(); });
    };
    const type = text => {
        setValue(text);
        const L = live.current;
        clearTimeout(L.timer);
        if (text.trim().length < 2) { L.next = null; return; } // one letter finds nothing worth showing
        L.timer = setTimeout(() => { L.next = text.trim(); run(); }, TYPE_PAUSE);
    };
    const submit = e => {
        e.preventDefault();
        const L = live.current, text = e.target.elements.q.value.trim();
        clearTimeout(L.timer);
        // at once, never behind a typed search still out: that one's answer is dropped when it comes, since
        // the page moved (a visitor's request may meet its slot still taken: api() asks again)
        L.next = null;
        L.entered++;
        L.own.add(text);
        go(target(text), true);
        refetch(listPath(new URL(window.location.href))).catch(() => {}); // the address as navigate() made it; errors show on the page
    };
    const keys = MAC ? '⌘K' : 'Ctrl K';
    return html`
    <form id="searchrow" onSubmit=${submit}>
        <span class="qbox">
            <input name="q" type="search" id="qfield" ref=${field} value=${value} onInput=${e => type(e.target.value)}
                   placeholder="Search, or paste a paper's link…" aria-label="search" autocomplete="off"
                   title=${FINE ? 'search titles, authors and abstracts, or author:"First Last" for one author; results come as you type (' + keys + ' or / to jump here)' : 'search titles, authors and abstracts, or author:"First Last" for one author'}
                   aria-keyshortcuts=${MAC ? 'Meta+K /' : 'Control+K /'} />
            ${FINE ? html`<kbd class="qkeys" aria-hidden="true" title=${'press ' + keys + ' (or /) anywhere on the page to jump to the search'}>${keys}</kbd>` : null}
        </span>
        <button type="submit" class="btn btn-primary">Search</button>
    </form>`;
};

// what the page waits for while a model is trained
const waitingFor = url => {
    const q = url.searchParams;
    if (q.get('q')) return 'Searching…';
    if (q.get('rank') === 'pid') return 'Finding similar papers…';
    const tags = q.get('tags');
    if (q.get('rank') === 'tags' && tags && tags !== 'all') return 'Ranking papers for "' + tags + '"…';
    if (q.get('rank') === 'tags' || !q.get('rank')) return 'Finding the best new papers for you…';
    return 'Loading…';
};

// a search for the link or id of a paper that isn't here: say so, link it, and offer to add it
// (POST /import, so it is fetched from its site and saved to a tag), then show it
const MissingPaper = ({ miss, editable, userTags }) => {
    const m = me.use();
    const [tag, setTag] = useState(userTags.length === 1 ? userTags[0] : '');
    const [state, run] = useAction();
    const [msg, setMsg] = useState('');
    const add = e => {
        e.preventDefault();
        const f = new FormData();
        f.set('text', miss.pid);
        f.set('tag', tag.trim());
        setMsg('');
        run(() => api('/import', f, { queue: false }), 'Fetching the paper from ' + miss.source + '…').then(r => {
            if (!r) return;
            const got = r.results[0];
            if (got && got.pid) navigate('/?q=' + encodeURIComponent(got.pid), { replace: true });
            else setMsg(got ? got.status : 'Nothing was added.');
        });
    };
    return html`
    <section class="card missing-paper">
        <p>That's a link to <a href=${miss.url}><code>${miss.pid}</code></a> on ${miss.source}, which isn't on Arxiv Resanity yet.</p>
        ${editable ? html`
        <form class="missing-add" onSubmit=${add}>
            <label for="missing-tag">Add it to tag</label>
            <input class="form-control" type="text" id="missing-tag" maxLength="100" value=${tag} required
                   onInput=${e => setTag(e.target.value)} placeholder="pick one of yours or type a new one"
                   autocapitalize="none" spellcheck="false" autocomplete="off" list="missing-tags" />
            <datalist id="missing-tags">${userTags.map(t => html`<option key=${t} value=${t} />`)}</datalist>
            <button type="submit" class="btn btn-primary" disabled=${state.busy}>Add paper</button>
        </form>
        <p class="muted small">It is fetched from ${miss.source} and saved to that tag; then it shows up here.</p>
        <${Err} msg=${state.error || msg} />` : m.user ? html`
        <p class="muted">You can add it on the <a href="/import">add papers</a> page.</p>` : html`
        <p class="muted"><a href="/profile">Log in</a> to add it: it is then fetched from ${miss.source} and saved to one of your tags.</p>`}
    </section>`;
};

// one paper, found by its link or id (user): below its card, what is around it. side by side as tabs, folded one
// under the other on phones; the related ones are open. each list is asked for when it is opened
const NARROW = window.matchMedia('(max-width: 720px)');
const AROUND = [
    ['pid', 'Related papers', 'the papers most like it, by a model trained on it'],
    ['references', 'References', 'the papers it cites that are on this site'],
    ['citing', 'Cited by', 'the papers here that cite it, newest first; only those whose references this site has read'],
];
const AroundList = ({ rank, pid }) => {
    const page = useContext(Page);
    const [s, setS] = useState({});
    const [round, setRound] = useState(0);
    const path = '/?rank=' + rank + '&pid=' + encodeURIComponent(pid);
    useEffect(() => {
        let live = true;
        setS({});
        load(listPath(withOwner(new URL(path, window.location.href), page.viewing ? page.owner : ''))).then(
            d => live && setS({ d }), e => live && setS({ error: e.message }));
        return () => { live = false; };
    }, [path, round]);
    if (s.error) return html`<div class="empty"><span class="form-error">${s.error}</span>
        ${' '}<button type="button" class="linkbtn" onClick=${() => setRound(n => n + 1)}>Try again</button></div>`;
    if (!s.d) return html`<${Skeleton} count=${3} caption=${rank === 'pid' ? 'Finding related papers…' : 'Loading…'} />`;
    const papers = s.d.papers.filter(p => p.id !== pid);
    return html`
        ${s.d.notice ? html`<div class="notice">${s.d.notice}
            ${rank === 'references' && !papers.length ? html` <a ...${costly('graph', pid)}>Open its graph</a>` : null}</div>` : null}
        ${papers.length || !s.d.notice ? html`<${Page.Provider} value=${{ ...page, rank, tags: '', hl: null }}><${PaperList} papers=${papers} /></${Page.Provider}>` : null}
        ${s.d.has_next ? html`<p class="around-more"><a href=${path + '&page_number=2'} rel="nofollow">More →</a></p>` : null}`;
};
const AroundPaper = ({ one }) => {
    const [narrow, setNarrow] = useState(NARROW.matches);
    const [tab, setTab] = useState('pid');
    const [open, setOpen] = useState(['pid']); // on phones, where each folds on its own
    useEffect(() => {
        const f = () => setNarrow(NARROW.matches);
        NARROW.addEventListener('change', f);
        return () => NARROW.removeEventListener('change', f);
    }, []);
    const label = (rank, name) => (rank === 'pid' || one[rank] === null ? name : `${name} (${one[rank]})`);
    if (narrow) return html`<div class="around">
        <${ViewSwitch} />
        ${AROUND.map(([rank, name, title]) => {
            const on = open.includes(rank);
            return html`<section key=${rank}>
                <h2><button type="button" class="around-fold" aria-expanded=${on} title=${title}
                    onClick=${() => setOpen(on ? open.filter(x => x !== rank) : [...open, rank])}>${on ? '▾' : '▸'} ${label(rank, name)}</button></h2>
                ${on ? html`<${AroundList} rank=${rank} pid=${one.pid} />` : null}
            </section>`;
        })}</div>`;
    return html`<div class="around">
        <div class="tabrow"><div class="tabs" role="tablist" aria-label="around this paper">
            ${AROUND.map(([rank, name, title]) => html`<button key=${rank} type="button" role="tab" aria-selected=${tab === rank} title=${title}
                class=${tab === rank ? 'active' : ''} onClick=${() => setTab(rank)}>${label(rank, name)}</button>`)}
        </div><${ViewSwitch} /></div>
        <div role="tabpanel"><${AroundList} key=${tab} rank=${tab} pid=${one.pid} /></div>
    </div>`;
};

const NO_PAGE = { rank: '', tags: '', viewing: false, owner: '', canEdit: false, userTags: [] };
export const ListPage = () => {
    const url = location.use();
    const m = me.use();
    const path = listPath(url);
    const { data: d, error, loading, reload, dataPath, kept } = useData(path, waitingFor(url));
    // the same tree with and without data: the search box stays the same element, so what is typed while the page
    // loads (or its kept copy gives way to the live one) stays in it (user), focus and cursor too
    if (!d) return html`
    <${Page.Provider} value=${NO_PAGE}>
        <${Search} key="search" q=${url.searchParams.get('q') || ''} />
        ${error ? html`<div class="page" key="error"><section class="card"><p class="form-error">${error}</p>
            <button type="button" class="btn" onClick=${reload}>Try again</button></section></div>`
        : html`<${Skeleton} key="skeleton" caption=${waitingFor(url)} />`}
    </${Page.Provider}>`;
    setShared(d, m);
    const g = d.gvars;
    const userTags = withMadeTags(d.tags.map(t => t.name).filter(n => n !== 'all'));
    const editable = canEdit(m, d);
    const page = { rank: g.rank, tags: g.tags, viewing: d.viewing, owner: d.owner, canEdit: editable, userTags, hl: matcher(g.highlight) };
    // the next page's data is on its way: a model to train shows a skeleton of the list, else the
    // current list stays (dimmed) until the new one is there
    const want = new URLSearchParams(url.search);
    // (the bare / is "For you", a model, for whoever has tags: likely if logged in or on a shared link)
    const wantRank = want.get('rank') || (m.user || want.get('u') ? 'tags' : 'time');
    const slow = loading && SLOW_RANKS.includes(wantRank) && !want.get('q');
    const single = g.rank === 'tags' && !g.tags.includes(',') && userTags.includes(g.tags);
    const exact = new URLSearchParams(url.search);
    exact.set('exact', 'yes');
    exact.delete('page_number');
    const pageNo = parseInt(g.page_number, 10);
    const tools = SLOW_RANKS.includes(g.rank);
    const views = html`<${ViewSwitch} />`;
    const goPage = n => {
        const q = new URLSearchParams(url.search);
        q.set('page_number', n);
        navigate('/?' + q.toString());
    };
    return html`
    <${Page.Provider} value=${page}>
        <${ViewBanner} info=${d} />
        <${Welcome} d=${d} m=${m} />
        <${Search} key="search" q=${g.search_query} d=${d} />
        ${d.tags.length ? html`<${TagList} tags=${d.tags} g=${g} d=${d} />` : null}
        ${d.tag_view ? html`<${TagHead} d=${d} g=${g} editable=${editable} tail=${tools ? null : views} />` : d.heading ? html`
        <section id="taghead"><h1>${d.heading}</h1>
            <div class="headline"><${PubFilter} g=${g} />${tools ? null : views}</div></section>` : null}
        ${d.tag_view && d.viewing && g.tags !== 'all' && userTags.includes(g.tags) ? html`<${CopyTag} d=${d} g=${g} key=${g.tags} />` : null}
        ${tools ? html`<${Tools} d=${d} g=${g} single=${single} tail=${views} key=${dataPath} />` : null}
        <section id="wrap" class=${loading && !slow ? 'stale' : ''}>
            ${slow ? html`<${Skeleton} caption=${waitingFor(url)} />` : html`
            ${error ? html`<div class="empty"><span class="form-error">${error}</span>
                ${' '}<button type="button" class="linkbtn" onClick=${reload}>Try again</button></div>` : null}
            ${g.corrected ? html`<div class="notice">Showing results for <b>${g.corrected}</b>.
                ${' '}<a href=${'/?' + exact.toString()}>Search for “${g.search_query}” instead</a></div>` : null}
            ${d.notice ? html`<div class="notice">${d.notice}</div>` : null}
            ${d.missing ? html`<${MissingPaper} miss=${d.missing} editable=${editable} userTags=${userTags} key=${d.missing.pid} />` : null}
            ${d.missing && !d.papers.length ? null : html`<${PaperList} papers=${d.papers} full=${Boolean(d.one)} key=${dataPath + ':' + kept} />`}
            ${d.one && d.papers.length ? html`<${AroundPaper} one=${d.one} key=${'around ' + d.one.pid} />` : null}`}
        </section>
        ${d.one ? null : html`<nav id="pagination" aria-label="pages">
            <button class="btn" disabled=${pageNo <= 1} onClick=${() => goPage(pageNo - 1)}>← prev</button>
            <span>page ${pageNo}</span>
            <button class="btn" disabled=${!d.has_next} onClick=${() => goPage(pageNo + 1)}>next →</button>
        </nav>`}
    </${Page.Provider}>`;
};
