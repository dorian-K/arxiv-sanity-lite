// paper cards and what goes with them: votes, tags, notes, the AI summary tabs, the digest's
// sections, the tag check and the model's words. used by the list, the digest and inspect
import { html, useState, useEffect, useRef, useContext, createContext, store, api, load, tagRequest, me, navigate, costly } from 'app/lib';
import { MathText } from 'app/math';
import { markdown, plainText } from 'app/markdown';
import { mark } from 'app/highlight';

// what the page around the cards is: its rank and tag, whose tags it shows (viewing someone's
// shared page) and whether this user can vote there. userTags grows when a card makes a new tag
export const Page = createContext({ rank: '', tags: '', viewing: false, owner: '', canEdit: false, userTags: [] });

// tags made in a card's picker since the page's data came: offered on every card until the next load
const madeTags = new Set();
export const withMadeTags = names => [...names, ...[...madeTags].filter(t => !names.includes(t))];

// a tag's page: its recommendations, minus the papers already saved (those are its "Saved" tab)
export const FOR_YOU_DAYS = 30; // as in serve.py
// venues are aslite.arxiv.venue() of what the authors wrote in the comment or journal reference
const VENUE_NOTE = 'parsed from the arXiv metadata (the authors\' comment or journal reference), not verified';
// the venue's tooltip: arXiv's needs the caveat in full, other sources (proceedings, OpenReview) publish the paper themselves
const venueNote = p => (p.source === 'arXiv' ? VENUE_NOTE : p.venue_note);
export const tagUrl = (tag, days = FOR_YOU_DAYS) => '/?rank=tags&tags=' + encodeURIComponent(tag)
    + (days ? '&time_filter=' + days : '') + '&skip_have=yes';

// a tag the paper is in: the name links to the tag's page, x takes the paper out of it
const UTag = ({ tag, onRemove }) => html`
    <span class="chip chip-tag chip-removable">
        <a href=${tagUrl(tag)}>${tag}</a>
        <button class="chip-x" title=${'remove from ' + tag} aria-label=${'remove from ' + tag} onClick=${onRemove}>×</button>
    </span>`;

// a tag the paper was marked "not for": x undoes that
const NTag = ({ tag, onUndo }) => html`
    <span class="chip chip-neg chip-removable" title=${'marked as not for ' + tag}>
        <span>not for ${tag}</span>
        <button class="chip-x" title="undo" aria-label=${'undo not for ' + tag} onClick=${onUndo}>×</button>
    </span>`;

// a tag the paper was marked neutral for (seen, no opinion): x undoes that
const STag = ({ tag, onUndo }) => html`
    <span class="chip chip-seen chip-removable" title=${'neutral for ' + tag + ": the tag's model isn't trained on it, and it won't come back in a digest"}>
        <span>😐 ${tag}</span>
        <button class="chip-x" title="undo" aria-label=${'undo neutral for ' + tag} onClick=${onUndo}>×</button>
    </span>`;

// picks the tag for "save" / "not for this tag" / "neutral": the user's tags as one-tap chips, or a new name
// (not for neutral: a tag made of one paper nobody has an opinion on would be empty)
const TagPicker = ({ mode, tags, onPick, onCancel }) => {
    const [value, setValue] = useState('');
    const input = useRef(null);
    useEffect(() => { if (tags.length === 0 && input.current) input.current.focus(); }, []);
    const submit = e => {
        e.preventDefault();
        const tag = value.trim();
        if (tag) onPick(tag);
    };
    const save = mode === 'add';
    const label = save ? 'Save to'
        : mode === 'seen' ? "Neutral for which tag? (seen, no opinion: that tag's model isn't trained on it, and it won't come back in a digest)"
        : 'Not for which tag? (only that tag learns from it)';
    return html`
        <div class=${'tag-picker tag-picker-' + mode}>
            <div class="tag-picker-label">${label}</div>
            ${tags.length ? html`
            <div class="tag-picker-tags">
                ${tags.map(t => html`<button key=${t} class="chip chip-pick" onClick=${() => onPick(t)}>${t}</button>`)}
            </div>` : mode === 'seen' ? html`<p class="muted">It is neutral for all your tags already, or you have none yet.</p>` : null}
            ${mode === 'seen' ? html`<button type="button" class="btn btn-small" onClick=${onCancel}>Cancel</button>` : html`
            <form class="tag-picker-new" onSubmit=${submit}>
                <input ref=${input} value=${value} onInput=${e => setValue(e.target.value)}
                       onKeyDown=${e => e.key === 'Escape' && onCancel()} maxLength="100"
                       placeholder=${tags.length ? 'or a new tag…' : 'name a tag, e.g. diffusion'} aria-label="new tag" />
                <button type="submit" class="btn btn-small btn-primary" disabled=${!value.trim()}>${save ? 'Save' : 'OK'}</button>
                <button type="button" class="btn btn-small" onClick=${onCancel}>Cancel</button>
            </form>`}
        </div>`;
};

// a card's thumbnail, enlarged: one <dialog> for the page, closed by Escape or any click. It opens
// with the card's image (already loaded) and swaps in the big one when that has arrived.
let imageView = null;
const openImage = (p, e) => {
    e.preventDefault();
    if (!imageView) {
        imageView = document.createElement('dialog');
        imageView.className = 'imgview';
        imageView.innerHTML = '<button class="imgview_close" aria-label="close" title="close (Esc)">×</button>'
            + '<img alt=""><p class="imgview_cap"><span></span> · image from the paper, <a></a></p>';
        imageView.addEventListener('click', ev => { if (!ev.target.closest('a')) imageView.close(); });
        document.body.appendChild(imageView);
    }
    const img = imageView.querySelector('img'), big = new Image(), src = p.thumb_url + '?size=big';
    img.src = p.thumb_url;
    big.onload = () => { if (imageView.open && img.dataset.want === src) img.src = src; };
    img.dataset.want = src;
    big.src = src;
    imageView.querySelector('.imgview_cap span').textContent = p.title;
    const a = imageView.querySelector('.imgview_cap a');
    a.href = p.thumb_license_url;
    a.textContent = p.thumb_license;
    imageView.showModal();
};

// the user's note on a paper (Markdown, see markdown.js): always shown under the abstract, a long
// one cut to a few lines with "show more"; edited in place (agents can write them too)
const NOTE_LINES_PX = 110; // a note taller than this is cut
const NoteView = ({ note, onEdit }) => {
    const ref = useRef(null);
    const { hl } = useContext(Page);
    useEffect(() => { mark(ref.current, hl); }, [note, hl]);
    const [long, setLong] = useState(false);
    const [open, setOpen] = useState(false);
    useEffect(() => {
        const elt = ref.current;
        if (elt) setLong(elt.scrollHeight > NOTE_LINES_PX + 20);
    }, [note]);
    const edit = e => {
        if (!onEdit || e.target.closest('a, button, .katex')) return;
        if (window.getSelection && String(window.getSelection())) return; // selecting text to copy
        onEdit();
    };
    return html`<div class=${'rel_note' + (long && !open ? ' clamped' : '') + (onEdit ? ' editable' : '')}
            title=${onEdit ? 'your note (only you see it); click to edit' : 'your note (only you see it)'} onClick=${edit}>
        <div class="rel_note_body" ref=${ref}>${markdown(note)}</div>
        ${long ? html`<button type="button" class="linkbtn note_toggle" aria-expanded=${open}
            onClick=${e => { e.stopPropagation(); setOpen(o => !o); }}>${open ? 'show less' : 'show more'}</button>` : null}
    </div>`;
};

const NoteBox = ({ pid, note, setNote, editing, setEditing }) => {
    const [text, setText] = useState(note);
    const [busy, setBusy] = useState(false);
    if (!editing) {
        return note ? html`<${NoteView} note=${note} onEdit=${setNote && (() => { setText(note); setEditing(true); })} />` : null;
    }
    const save = () => {
        setBusy(true);
        api('/note/' + pid, { text })
            .then(t => {
                if (!String(t).startsWith('ok')) throw new Error(t);
                setNote(text.trim()); setEditing(false);
            })
            .catch(e => alert(e.message))
            .finally(() => setBusy(false));
    };
    return html`<div class="rel_note_edit">
        <textarea class="form-control" rows="4" maxlength="5000" placeholder="Why you saved it, what to remember… (only you see it)"
                  value=${text} onInput=${e => setText(e.target.value)} ref=${e => e && !e.dataset.focused && (e.dataset.focused = '1', e.focus())}
                  onKeyDown=${e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) save(); if (e.key === 'Escape') setEditing(false); }} />
        <div><button class="btn btn-small btn-primary" disabled=${busy} onClick=${save}>Save note</button>
            <button class="btn btn-small" onClick=${() => setEditing(false)}>Cancel</button>
            <span class="hint">Markdown: **bold**, *italic*, \`code\`, [link](url), - lists, $math$. Ctrl+Enter saves</span></div>
    </div>`;
};

// AI summaries (aslite/summary.py): for logged-in users, cards that come without one ask /summaries for it, all the
// cards of a page in one request, so they are made together; the card shows a blanked copy
// meanwhile, and the page asks again until each is there (or gives up after ~2 minutes)
const aiSummaries = {}; // pid -> fields | 'pending' | 'none' | 'limited'
const aiListeners = new Set();
const aiShown = new Map(); // pid -> cards showing it now: only those are asked about again
const aiNoneAt = {}; // pid -> when it was given up on: asked again after NONE_RETRY_MS (a rate limit, a hiccup)
const NONE_RETRY_MS = 60000;
const SUMMARY_DWELL_MS = 1500;
let aiWanted = new Set();
let aiTimer = null;
const aiNotify = () => aiListeners.forEach(f => f());
const giveUp = p => { aiSummaries[p] = 'none'; aiNoneAt[p] = Date.now(); };
const askSummaries = (pids, round) => {
    api('/summaries', { pids: pids.join(',') }, { keep: true })
        .then(res => {
            Object.assign(aiSummaries, res.summaries);
            const pending = res.pending.filter(p => !res.summaries[p]);
            pids.forEach(p => { if (!res.summaries[p] && !pending.includes(p)) giveUp(p); });
            (res.limited || []).forEach(p => { aiSummaries[p] = 'limited'; }); // asked again after NONE_RETRY_MS too
            // cards left behind (another page by now) aren't polled for: asked again if they show again
            const still = pending.filter(p => aiShown.get(p) > 0);
            pending.filter(p => !still.includes(p)).forEach(p => { delete aiSummaries[p]; });
            if (still.length && round < 50) setTimeout(() => askSummaries(still, round + 1), 2500);
            else still.forEach(giveUp);
            aiNotify();
        })
        .catch(() => { pids.forEach(giveUp); aiNotify(); });
};
const wantSummary = pid => {
    const gaveUp = aiSummaries[pid] === 'none' || aiSummaries[pid] === 'limited';
    if (pid in aiSummaries && !(gaveUp && Date.now() - aiNoneAt[pid] > NONE_RETRY_MS)) return;
    aiSummaries[pid] = 'pending';
    aiWanted.add(pid);
    clearTimeout(aiTimer);
    aiTimer = setTimeout(() => {
        const all = [...aiWanted];
        aiWanted = new Set();
        for (let i = 0; i < all.length; i += 60) askSummaries(all.slice(i, i + 60), 0);
    }, 50); // the whole page's cards, in one request
};
const useAiSummary = p => {
    const m = me.get();
    const [, bump] = useState(0);
    useEffect(() => {
        const f = () => bump(x => x + 1);
        aiListeners.add(f);
        aiShown.set(p.id, (aiShown.get(p.id) || 0) + 1);
        // asked for once the card has stayed a moment: the pages of a search typed letter by letter come and go
        // within a fraction of a second, and asking for each of their cards used up the day's summaries (user)
        const ask = m.summaries_ask && !p.ai ? setTimeout(() => wantSummary(p.id), SUMMARY_DWELL_MS) : 0;
        return () => { clearTimeout(ask); aiListeners.delete(f); aiShown.set(p.id, aiShown.get(p.id) - 1); };
    }, [p.id]);
    if (!m.summaries_on) return null;
    // only logged-in users' pages ask for missing ones (each is a model call); others show what exists
    return p.ai || aiSummaries[p.id] || (m.summaries_ask ? 'pending' : 'login');
};
const AI_FIELDS = [['problem', 'Problem'], ['approach', 'Approach'], ['result', 'Result'], ['caveat', 'Caveat']];
const AiSummary = ({ s }) => {
    const { hl } = useContext(Page);
    const from = s.source === 'abstract' ? 'its abstract' : 'its full text';
    return html`<div class="rel_ai" role="tabpanel" title=${'written by an AI model (' + (s.model || '').split('/').pop() + ') from ' + from + '; it may contain errors'}>
        <ul>${AI_FIELDS.filter(([k]) => s[k]).map(([k, label]) => html`<li key=${k}><b>${label}:</b> <${MathText} text=${s[k]} hl=${hl} /></li>`)}</ul>
        <div class="rel_ai_note">AI summary from ${from}, may contain errors</div>
    </div>`;
};
// the AI summary and the abstract as two tabs: the card opens on the user's default, and while the
// summary is being written it shows the abstract, and the Summary tab is grayed out with a light
// sweeping across it. a visitor's (or a read-only viewer's) card for a paper without a summary: the
// tab is there but grayed out, and a popover on hover (or tap, which focuses it) says that nothing
// is being written
const LIMITED = "No summary yet: today's AI summaries are used up (the site's daily limit). Asked again in a minute; the abstract is here meanwhile.";
const noSummary = () => (!me.get().user
    ? 'No summary for this paper yet, and none is being generated: summaries are written only for logged-in users. Log in to get them.'
    : "No summary for this paper yet, and none is being generated: summaries are written only on your own account's pages.");
const AboutTabs = ({ ai, tab, setTab }) => html`
    <div class="rel_tabs" role="tablist">
        <button type="button" role="tab" aria-selected=${tab === 'summary'} disabled=${ai === 'pending'}
                class=${(tab === 'summary' ? 'on' : '') + (ai === 'pending' ? ' loading' : '') + (ai === 'login' || ai === 'limited' ? ' unavailable' : '')}
                onClick=${() => ai !== 'login' && ai !== 'limited' && setTab('summary')}
                aria-description=${ai === 'login' ? noSummary() : ai === 'limited' ? LIMITED : null}
                title=${ai === 'pending' ? 'an AI model is summarizing this paper, a few seconds'
                    : ai === 'login' || ai === 'limited' ? null : 'a short AI summary: problem, approach, result, caveat'}>
            <span class="ai-badge">AI</span><span class="tablabel">Summary</span>
            ${ai === 'login' || ai === 'limited' ? html`<span class="tabpop" role="tooltip">${ai === 'login' ? noSummary() : LIMITED}</span>` : null}</button>
        <button type="button" role="tab" aria-selected=${tab === 'abstract'} class=${tab === 'abstract' ? 'on' : ''}
                onClick=${() => setTab('abstract')} title="the authors' abstract">Abstract</button>
    </div>`;

const SHOW_SCORE = ['tags', 'pid']; // (search scores are raw text-match numbers, meaningless to read)

// a rank fraction as people read it: 0.0031 -> "top 0.3%"
export const fmtPct = x => 'top ' + (x < 0.001 ? '0.1' : x < 0.1 ? (100 * x).toFixed(1) : Math.round(100 * x)) + '%';

// held-out ranks of the current tag's papers, filled in by a tag check (see TagCheck)
const heldout = store({ tag: null, ranks: {}, misfit: 0.1 });

// cards (everything) or compact (one line per paper), chosen with the view buttons and
// remembered in this browser only (a display preference, nothing is sent anywhere)
const VIEW_KEY = 'resanity-view';
let initialView = 'cards';
try { initialView = localStorage.getItem(VIEW_KEY) === 'compact' ? 'compact' : 'cards'; } catch (e) { /* storage blocked */ }
export const view = store(initialView);
export function setView(mode) {
    view.set(mode);
    try { localStorage.setItem(VIEW_KEY, mode); } catch (e) { /* storage blocked: this page only */ }
}

// what cards with an AI summary open on: the summary or the abstract. a setting on the profile
// (this browser's choice for visitors); each card's tabs switch only that card, but whoever keeps
// switching to the other one is offered, on the card, to make it the default
const ABOUT_KEY = 'resanity-about';
const SWITCH_KEY = 'resanity-about-switches';
const SWITCHES_TO_ASK = 3;
export const about = store('summary');
// the default for this user (me.card_tab) or, for visitors, this browser's
export function initAbout(cardTab) {
    let tab = cardTab;
    if (!tab) try { tab = localStorage.getItem(ABOUT_KEY) === 'abstract' ? 'abstract' : 'summary'; } catch (e) { tab = 'summary'; }
    about.set(tab);
}
const switches = n => {
    try {
        if (n !== undefined) localStorage.setItem(SWITCH_KEY, String(n));
        return +(localStorage.getItem(SWITCH_KEY) || 0);
    } catch (e) { return 0; }
};
export function setAboutDefault(tab) {
    switches(0);
    if (me.get().logged_in) api('/card_tab', { tab }, { keep: true }).then(() => me.set({ ...me.get(), card_tab: tab })).catch(() => {});
    else try { localStorage.setItem(ABOUT_KEY, tab); } catch (e) { /* storage blocked: this page only */ }
    about.set(tab);
}

// one-click votes for a given tag (the digest page): like, neutral (seen, no opinion: hidden
// from later digests, not used for training) or downvote. one state per paper and tag,
// clicking the active one undoes it. score: what the tag's model gets from it (rank.py: a like is a
// positive example, a downvote a negative one weighing more than an unrated paper, neutral isn't trained on)
const VOTES = [
    { key: 'like', label: '👍 Like', on: '👍 Liked', add: '/add/', sub: '/sub/', score: '+1',
      why: "+1 for the tag's model: it learns to rank papers like this higher, and the paper is saved to the tag" },
    { key: 'seen', label: '😐 Neutral', on: '😐 Neutral', add: '/seen/', sub: '/unseen/', score: '0',
      why: "0 for the tag's model: it isn't trained on this paper; it just won't come back in a digest" },
    { key: 'down', label: '👎 Not for this tag', on: '👎 Not for this tag', add: '/addneg/', sub: '/subneg/', score: '−1',
      why: "−1 for the tag's model: it learns to rank papers like this lower (weighing more than a paper you never rated)" },
];
const QuickVote = ({ pid, tag, state, onChange, compact }) => {
    const enc = pid + '/' + encodeURIComponent(tag);
    const click = v => {  // shown at once, undone if the server says no
        onChange(state === v.key ? null : v.key);
        tagRequest((state === v.key ? v.sub : v.add) + enc).catch(() => onChange(state));
    };
    return html`
        <div class=${compact ? 'quickvote quickvote-compact' : 'quickvote'} title=${'for your tag ' + tag}>
            ${compact ? null : html`<span class="quickvote-tag">${tag}:</span>`}
            ${VOTES.map(v => html`
            <button key=${v.key} class=${'btn btn-small vote-' + v.key + (state === v.key ? ' on' : '')}
                    aria-pressed=${state === v.key} title=${(compact ? v.label.slice(3) + ': ' : '') + v.why}
                    aria-label=${compact ? v.label.slice(3) + ' (' + v.score + ')' : undefined}
                    onClick=${() => click(v)}>${compact ? v.label.slice(0, 2) : state === v.key ? v.on : v.label}${compact ? null : html` <span class="vote-score">(${v.score})</span>`}</button>`)}
        </div>`;
};

// the paper's link, to send to someone: the phone's share sheet where there is one, else the clipboard
const SHARES = typeof navigator !== 'undefined' && navigator.share && window.matchMedia('(pointer: coarse)').matches;
const ShareLink = ({ p }) => {
    const [done, setDone] = useState('');
    const say = msg => { setDone(msg); setTimeout(() => setDone(''), 2000); };
    const click = () => {
        const url = new URL(p.url, window.location.href).href;
        if (SHARES) { navigator.share({ title: p.title, url }).catch(() => {}); return; }
        if (navigator.clipboard) navigator.clipboard.writeText(url).then(() => say('✓ copied'), () => window.prompt('Copy this link:', url));
        else window.prompt('Copy this link:', url);
    };
    return html`<button type="button" class="linkbtn" onClick=${click}
        title=${SHARES ? "send the link to the paper's page (" + (p.source || 'arXiv') + ')' : "copy the link to the paper's page (" + (p.source || 'arXiv') + ')'}>
        ${done || (SHARES ? 'share' : 'copy link')}</button>`;
};

// where the paper stands on OpenReview (openreview_ingest.py): one line, the submission with reviews first (serve.py
// _review_order), the paper's other submissions after it with their own ratings
const REVIEW_STATUS = { review: 'Under review at', accepted: 'Accepted at', rejected: 'Rejected at', withdrawn: 'Withdrawn from', 'desk rejected': 'Desk rejected at' };
const avg = xs => (xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(1);
const checkedOn = r => new Date(r.t * 1000).toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
const Review = ({ r }) => {
    const [s, ...older] = r.matches;
    return html`<div class=${'rel_review st-' + s.status.replace(' ', '-')}>
        <a href=${s.url} title=${'on OpenReview: ' + (s.venue_full || s.venue) + (s.decision ? ' (' + s.decision + ')' : '') + ', checked ' + checkedOn(r)}>
            ${REVIEW_STATUS[s.status] || ''} ${s.venue}</a>
        ${s.ratings.length ? html` <span class="rel_ratings" title="the reviewers' ratings, as public on OpenReview (the venue's own scale; OpenReview, CC BY 4.0)">
            · ratings ${s.ratings.join(', ')} (avg ${avg(s.ratings)})</span>`
        : s.status === 'review' ? html` <span class="rel_ratings">· no reviews public yet</span>` : null}
        ${older.map(o => html` <span class="rel_ratings">· also <a href=${o.url} title=${'on OpenReview: ' + (o.venue_full || o.venue) + (o.decision ? ' (' + o.decision + ')' : '')}>${o.venue}</a>
            (${o.status}${o.ratings && o.ratings.length ? ', ratings ' + o.ratings.join(', ') : ''})</span>`)}
        </div>`;
};
export const Paper = ({ paper: p, quickTag, tagFit }) => {
    const page = useContext(Page);
    const canEdit = page.canEdit;
    const hl = page.hl || null; // where a search matched (highlight.js)
    const m = me.use();
    const [utags, setUtags] = useState(p.utags);
    const [ntags, setNtags] = useState(p.ntags);
    const [stags, setStags] = useState(p.stags || []);
    const [read, setRead] = useState(Boolean(p.read));
    const [note, setNote] = useState(p.note || '');
    const [editingNote, setEditingNote] = useState(false);
    const [picker, setPicker] = useState(null); // null | 'add' | 'neg'
    const [open, setOpen] = useState(false);
    const [expanded, setExpanded] = useState(false); // one paper opened in the compact view
    const compactView = view.use() === 'compact';
    const ai = useAiSummary(p);
    const found = p.review && p.review.matches.length ? p.review : null;
    const aboutTab = about.use();
    const [chosenTab, setChosenTab] = useState(null);
    const [askDefault, setAskDefault] = useState(false);
    const hasAi = ai && ai !== 'none';
    const tab = ai && typeof ai === 'object' ? chosenTab || aboutTab : 'abstract';
    const pickTab = t => {
        setChosenTab(t);
        if (t === aboutTab) return;
        const n = switches(switches() + 1);
        if (n >= SWITCHES_TO_ASK) setAskDefault(true);
    };

    const without = (list, tag) => list.filter(t => t !== tag);
    const withTag = (list, tag) => (list.includes(tag) ? list : [...list, tag]);

    const enc = tag => p.id + '/' + encodeURIComponent(tag);
    // shown at once, undone if the server says no
    const change = (path, apply) => {
        const before = [utags, ntags, stags];
        apply();
        tagRequest(path).catch(() => { setUtags(before[0]); setNtags(before[1]); setStags(before[2]); });
    };
    // mirror the server: saving and "not for" one tag exclude each other
    const save = tag => change('/add/' + enc(tag), () => {
        setUtags(u => withTag(u, tag)); setNtags(n => without(n, tag)); setStags(x => without(x, tag)); setPicker(null);
    });
    const notFor = tag => change('/addneg/' + enc(tag), () => {
        setNtags(n => withTag(n, tag)); setUtags(u => without(u, tag)); setStags(x => without(x, tag)); setPicker(null);
    });
    const neutral = tag => change('/seen/' + enc(tag), () => {  // replaces a like or "not for" of that tag, as on the server
        setStags(x => withTag(x, tag)); setUtags(u => without(u, tag)); setNtags(n => without(n, tag)); setPicker(null);
    });
    // shown at once, undone if the server says no
    const toggleRead = () => {
        const was = read;
        setRead(!was);
        tagRequest((was ? '/unread/' : '/read/') + p.id).catch(() => setRead(was));
    };
    // on saved papers (and any already marked): the To read tab is made of saved ones. where the card
    // has votes (the offline digest), unsaved ones show it grayed out, and a tap says to save it first
    const [readHint, setReadHint] = useState(false);
    const readBox = canEdit && (utags.length || read) ? html`
        <label class="rel_read" title="tick it once you've read the paper: it leaves your To read list">
            <input type="checkbox" checked=${read} onChange=${toggleRead} /> read</label>`
        : canEdit && quickTag ? html`
        <label class="rel_read rel_read_off" title="save it with 👍 first: read marks are for saved papers (they leave To read)"
                onClick=${() => setReadHint(true)}>
            <input type="checkbox" disabled /> read${readHint ? html` <span class="rel_read_hint">👍 it first</span>` : null}</label>` : null;
    const unsave = tag => change('/sub/' + enc(tag), () => setUtags(u => without(u, tag)));
    const undoNeg = tag => change('/subneg/' + enc(tag), () => setNtags(n => without(n, tag)));
    const undoSeen = tag => change('/unseen/' + enc(tag), () => setStags(x => without(x, tag)));
    const toggle = mode => setPicker(x => (x === mode ? null : mode));
    // offer the tags this paper isn't in yet; new tags typed here join the list for the next paper
    // (on a tag's own page, that tag has its 👍 / 👎 buttons: the pickers are for the others)
    const pickable = page.userTags.filter(t => t !== quickTag && !(picker === 'add' ? utags : picker === 'seen' ? stags : ntags).includes(t));
    const ho = heldout.use();
    const fit = ho.tag && utags.includes(ho.tag) ? ho.ranks[p.id] : undefined;
    const long = p.summary.length > 360;
    const showScore = SHOW_SCORE.includes(page.rank);
    const score = page.rank === 'cited'
        ? html`<span class="rel_score" title=${'cited by ' + p.weight + ' of the papers you saved here'}>cited ×${p.weight}</span>`
        : html`${p.pct !== undefined
        ? html`<span class="rel_score" title=${'rank among all papers (model score ' + p.weight.toFixed(2) + ')'}>${fmtPct(p.pct)}</span>`
        : showScore ? html`<span class="rel_score" title="search score">${p.weight.toFixed(2)}</span>`
        : html`<${FitScore} fit=${tagFit} id=${p.id} />`}${p.for_tag ? html`
        <a class="rel_for" href=${tagUrl(p.for_tag)} title=${'recommended for your tag ' + p.for_tag}>${p.for_tag}</a>` : null}`;
    const state = quickTag && (utags.includes(quickTag) ? 'like' : ntags.includes(quickTag) ? 'down' : stags.includes(quickTag) ? 'seen' : null);
    // the server keeps one state per paper and tag, so the others are gone now
    const onVote = v => {
        setUtags(u => (v === 'like' ? withTag(u, quickTag) : without(u, quickTag)));
        setNtags(n => (v === 'down' ? withTag(n, quickTag) : without(n, quickTag)));
        setStags(x => (v === 'seen' ? withTag(x, quickTag) : without(x, quickTag)));
    };

    if (compactView && !expanded) {
        return html`
        <article class=${'rel_paper rel_compact' + (state ? ' voted-' + state : '') + (utags.length ? ' saved' : '')}>
            <button class="rel_expand" aria-expanded="false" title="show everything" aria-label="show details"
                    onClick=${() => setExpanded(true)}>▸</button>
            ${score}
            <a class="rel_title_c" href=${p.url}><${MathText} text=${p.title} hl=${hl} /></a>
            ${utags.length ? html`<span class="rel_saved" title=${'saved to ' + utags.join(', ')}>★</span>` : null}
            ${note ? html`<span class="rel_note_c" title=${'your note: ' + plainText(note)}>✎ ${plainText(note)}</span>` : null}
            ${p.venue ? html`<span class="rel_venue_c" title=${p.venue + ' (' + venueNote(p) + ')'}>✓</span>` : null}
            ${found ? html`<span class="rel_venue_c" title=${(REVIEW_STATUS[found.matches[0].status] || '') + ' ' + found.matches[0].venue + ' (OpenReview)'}>📝</span>` : null}
            <span class="rel_time">${p.time}</span>
            ${readBox}
            ${canEdit && quickTag ? html`<${QuickVote} pid=${p.id} tag=${quickTag} state=${state} onChange=${onVote} compact />` : null}
        </article>`;
    }

    return html`
    <article class="rel_paper">
        ${p.thumb_url ? html`<figure class="rel_img"><a href=${p.thumb_url + '?size=big'} title="click to enlarge"
                onClick=${e => openImage(p, e)}><img src=${p.thumb_url} alt="" loading="lazy" /></a>
            <figcaption><a href=${p.thumb_license_url} title="this image is from the paper, under this license">${p.thumb_license}</a></figcaption></figure>` : null}
        <div class="rel_head">
            ${compactView ? html`<button class="rel_expand" aria-expanded="true" title="back to one line"
                    aria-label="hide details" onClick=${() => setExpanded(false)}>▾</button>` : null}
            ${score}
            <h2 class="rel_title"><a href=${p.url}><${MathText} text=${p.title} hl=${hl} /></a></h2>
        </div>
        ${fit !== undefined ? html`
        <div class=${'rel_fit' + (fit > ho.misfit ? ' misfit' : '')}
             title="where this paper lands when the tag's other papers rank it (it isn't used to train that model)">
            ${fit > ho.misfit ? "doesn't fit " + ho.tag + ' well: ' : 'fits ' + ho.tag + ': '}${fmtPct(fit)} when held out
        </div>` : null}
        <div class="rel_authors" ref=${el => mark(el, hl)}>${p.authors}</div>
        <div class="rel_meta">
            <span class="rel_time">${p.time}</span>
            <span class="rel_tags">${p.tags}</span>
        </div>
        ${p.venue ? html`<div class="rel_venue" title=${venueNote(p)[0].toUpperCase() + venueNote(p).slice(1)}>✓ ${p.venue} <span class="rel_venue_note">(${p.venue_note})</span></div>` : null}
        ${found ? html`<${Review} r=${found} />` : null}
        ${canEdit && quickTag ? html`
        <${QuickVote} pid=${p.id} tag=${quickTag} state=${state} onChange=${onVote} />` : null}
        ${canEdit ? html`
        <div class="rel_utags">
            <button class=${'btn btn-small rel_utag_add' + (picker === 'add' ? ' on' : '')} onClick=${() => toggle('add')}
                    title="save it to one of your tags, or a new one">${quickTag ? '+ Save to another tag' : '+ Save to…'}</button>
            <button class=${'btn btn-small rel_utag_neg' + (picker === 'neg' ? ' on' : '')} onClick=${() => toggle('neg')}
                    title="not what one of your tags is about: that tag learns from it, the others don't">✗ Not for…</button>
            <button class=${'btn btn-small rel_utag_seen' + (picker === 'seen' ? ' on' : '')} onClick=${() => toggle('seen')}
                    title="seen it, no opinion for one of your tags: that tag's model isn't trained on it, and it won't come back in its digest">😐 Neutral…</button>
            ${utags.filter(t => t !== quickTag).map(t => html`<${UTag} key=${'u' + t} tag=${t} onRemove=${() => unsave(t)} />`)}
            ${ntags.filter(t => t !== quickTag).map(t => html`<${NTag} key=${'n' + t} tag=${t} onUndo=${() => undoNeg(t)} />`)}
            ${stags.filter(t => t !== quickTag).map(t => html`<${STag} key=${'s' + t} tag=${t} onUndo=${() => undoSeen(t)} />`)}
        </div>` : null}
        ${picker ? html`<${TagPicker} mode=${picker} tags=${pickable}
            onPick=${t => { madeTags.add(t); if (!page.userTags.includes(t)) page.userTags.push(t); (picker === 'add' ? save : picker === 'seen' ? neutral : notFor)(t); }}
            onCancel=${() => setPicker(null)} />` : null}
        ${hasAi ? html`<${AboutTabs} ai=${ai} tab=${tab} setTab=${pickTab} />` : null}
        ${askDefault && tab !== aboutTab ? html`<div class="rel_tabhint" role="note">
            <span aria-hidden="true">💡</span>
            <button class="linkbtn" onClick=${() => { setAboutDefault(tab); setAskDefault(false); setChosenTab(null); }}
                    title=${m.logged_in ? 'every card opens on it from now on; saved in your settings (profile), where you can change it back' : 'every card opens on it from now on; remembered in this browser'}>
                Show ${tab === 'abstract' ? 'abstract' : 'summary'} by default</button>
            <span class="muted">or</span>
            <button class="linkbtn" onClick=${() => { switches(-2 * SWITCHES_TO_ASK); setAskDefault(false); }}
                    title="keep the current default">no thanks</button>
        </div>` : null}
        ${tab === 'summary' ? html`<${AiSummary} s=${ai} />` : html`
        <div class=${'rel_abs' + (long && !open ? ' clamped' : '')} onClick=${() => long && !open && setOpen(true)}>
            <${MathText} text=${p.summary} hl=${hl} />
            ${long ? html`<button type="button" class=${'linkbtn abs_toggle' + (open ? '' : ' over')} aria-expanded=${open}
                    onClick=${e => { e.stopPropagation(); setOpen(o => !o); }}>${open ? ' show less' : html`<span class="abs_dots">… </span>reveal more`}</button>` : null}
        </div>`}
        ${canEdit || note ? html`<${NoteBox} pid=${p.id} note=${note} setNote=${canEdit ? setNote : null}
            editing=${canEdit && editingNote} setEditing=${setEditingNote} />` : null}
        <div class="rel_links">
            <a href=${p.pdf}>pdf</a>
            ${p.source_url ? html`<a href=${p.source_url} title="the paper's page on its site (needs a network)">${p.source || 'arXiv'}</a>` : null}
            <a class="rel_more" ...${costly('similar', p.id)}>similar</a>
            <a class="crawl" href=${'/p/' + p.id} tabindex="-1" aria-hidden="true">${p.title}</a>
            <a ...${costly('graph', p.id)} title="what it cites and what cites it, as a graph to explore">graph</a>
            <${ShareLink} p=${p} />
            ${p.cites ? html`<a class="rel_cites" ...${costly('citing', p.id)}
                title=${`cited by at least ${p.cites} ${p.cites === 1 ? 'paper' : 'papers'}: only those whose references this site has read, so a lower bound; click for the list`}>❝ ${p.cites}+</a>` : null}
            ${canEdit && !note && !editingNote ? html`<button class="linkbtn" title="a note for yourself on this paper (only you see it)"
                onClick=${() => setEditingNote(true)}>+ note</button>` : null}
            ${readBox}
            ${open || !long ? html`<a class="rel_inspect" href=${'/inspect?pid=' + p.id} title="the words this paper is indexed by">words</a>` : null}
        </div>
    </article>`;
};

const EMPTY = {
    saved: 'No papers saved here yet. Hit "+ Save" on a paper, or paste links on the add page.',
    down: 'Nothing marked as not for this tag.',
    tags: 'Nothing new to recommend here. Try a longer time window, or save a few more papers.',
    search: 'No papers match this search.',
    citing: 'No paper here cites it yet, of those whose references this site has read.',
};

// search results: how well each fits the tags (/ui/fit), asked for once the results show.
// undefined: not on this page; null: on its way; {pid: {pct, tag}} (papers that fit no tag are left out)
function useFit(papers, page) {
    const want = page.rank === 'search' && page.userTags.length > 0 && papers.length > 0;
    const [fit, setFit] = useState(want ? null : undefined);
    useEffect(() => {
        if (!want) return undefined;
        let live = true;
        const path = '/ui/fit?pids=' + papers.map(p => encodeURIComponent(p.id)).join(',')
            + (page.viewing ? '&u=' + encodeURIComponent(page.owner) : '');
        load(path).then(d => { if (live) setFit(d.fit); }, () => { if (live) setFit(undefined); });
        return () => { live = false; };
    }, []); // the list is keyed by its data: new results mount a new one
    return fit;
}

// a search result's best tag and its rank there, as on "For you" (the tag links to its page)
const FitScore = ({ fit, id }) => {
    if (fit === undefined) return null;
    if (fit === null) return html`<span class="sk sk-fit" title="checking how well this paper fits your tags"></span>`;
    const f = fit[id];
    if (!f) return null;
    // one bubble: the tag it fits best, and where it would rank among all papers for that tag
    return html`<a class="rel_for" href=${tagUrl(f.tag)}
        title=${'fits your tag ' + f.tag + ' best: it would rank in the ' + fmtPct(f.pct) + ' of all papers for it'}>${f.tag}${' '}<span class="rel_for_pct">${fmtPct(f.pct)}</span></a>`;
};

export const PaperList = ({ papers }) => {
    const page = useContext(Page);
    const fit = useFit(papers, page);
    if (papers.length === 0) {
        return html`<div class="empty">${EMPTY[page.rank] || 'No papers here. Try another search or a longer time window.'}</div>`;
    }
    // on a single tag's recommendations, 👍 / – / 👎 vote for that tag directly
    const quickTag = page.canEdit && page.rank === 'tags' && page.userTags.includes(page.tags) ? page.tags : null;
    // on "For you", each paper was picked by one tag: its votes go to that tag
    const voteTag = p => (page.canEdit && p.for_tag ? p.for_tag : quickTag);
    return html`<div id="paperList" class="rel_papers">${papers.map(p => html`<${Paper} key=${p.id} paper=${p} quickTag=${voteTag(p)} tagFit=${fit} />`)}</div>`;
};

// what the list will look like, blanked, while the results are on their way: cards or lines
// in the current view, so nothing jumps when they arrive. widths vary like real titles do
const SKELETON_WIDTHS = [92, 74, 86, 65, 80, 70, 88, 60, 78, 84, 68, 90];
export const Skeleton = ({ count, caption }) => {
    const compact = view.use() === 'compact';
    const w = i => ({ width: SKELETON_WIDTHS[i % SKELETON_WIDTHS.length] + '%' });
    const rows = Array.from({ length: count || (compact ? 12 : 5) }, (_, i) => i);
    return html`<div class="rel_papers skeleton" role="status" aria-busy="true" aria-live="polite">
        <div class="skel-caption">${caption}</div>
        ${rows.map(i => compact ? html`
        <div key=${i} class="rel_paper rel_compact skel" aria-hidden="true">
            <span class="sk sk-score"></span><span class="sk sk-line" style=${w(i)}></span>
        </div>` : html`
        <div key=${i} class="rel_paper skel" aria-hidden="true">
            <div class="rel_head"><span class="sk sk-score"></span><span class="sk sk-title" style=${w(i)}></span></div>
            <span class="sk sk-line" style=${{ width: '45%' }}></span>
            <span class="sk sk-line sk-small" style=${{ width: '25%' }}></span>
            <div class="sk-pills"><span class="sk sk-pill"></span><span class="sk sk-pill"></span></div>
            <span class="sk sk-line"></span><span class="sk sk-line"></span><span class="sk sk-line" style=${w(i + 3)}></span>
        </div>`)}
    </div>`;
};

// cards with everything, or one line per paper (remembered in this browser); Share copies a link
// to the page that others can open, if the profile is public
export const ViewSwitch = ({ share }) => {
    const mode = view.use();
    const [copied, setCopied] = useState(false);
    const page = useContext(Page);
    const m = me.use();
    const doShare = () => {
        if (!page.viewing && !m.sharing) {
            if (confirm('Your profile is private, so a link to your pages shows nothing to others. Make it public in your profile?')) {
                navigate('/profile#sharing', { own: true });
            }
            return;
        }
        const url = new URL(window.location.href);
        if (!url.searchParams.has('u')) url.searchParams.set('u', page.viewing ? page.owner : m.user);
        const done = () => { setCopied(true); setTimeout(() => setCopied(false), 2000); };
        if (navigator.clipboard) navigator.clipboard.writeText(url.href).then(done, () => window.prompt('Copy this link:', url.href));
        else window.prompt('Copy this link:', url.href);
    };
    return html`
    <div id="viewswitch" role="group" aria-label="view">
        ${share ? html`<button type="button" class="btn btn-small" onClick=${doShare}
                title="copy a link to this page that others can open">${copied ? '✓ Link copied' : '🔗 Share'}</button>` : null}
        <button type="button" class="btn btn-small" aria-pressed=${mode === 'cards'} onClick=${() => setView('cards')}
                title="Title, authors, abstract and buttons">Cards</button>
        <button type="button" class="btn btn-small" aria-pressed=${mode === 'compact'} onClick=${() => setView('compact')}
                title="One line per paper; ▸ opens one">Titles only</button>
    </div>`;
};

// the most positive / negative tfidf words of the ranking model
const Word = ({ word: w }) => html`
    <span class=${'rel_word ' + (w.weight >= 0 ? 'pos' : 'neg')} title=${'weight ' + w.weight.toFixed(3)}>
        <span class="rel_word_txt">${w.word}</span>
        <span class="rel_word_weight">${w.weight.toFixed(2)}</span>
    </span>`;

export const WordList = ({ words, desc }) => html`
    <div class="card">
        <p class="muted">${desc}</p>
        <div id="wordList" class="rel_words">${words.map((w, ix) => html`<${Word} key=${ix} word=${w} />`)}</div>
    </div>`;

// the digest page: one section per tag, with quick votes for that tag. a click on a tag's
// heading folds it away; which tags are folded is remembered in this browser. "load more"
// fetches the tag's next best papers of the same days (/digest/more)
const FOLDED_KEY = 'digest-folded';
const DigestSection = ({ s, open, onToggle }) => {
    const page = useContext(Page);
    const [extra, setExtra] = useState([]);
    const [state, setState] = useState('idle'); // idle | loading | done | error message
    const papers = s.papers.concat(extra);
    const more = () => {
        setState('loading');
        const q = new URLSearchParams({ tag: s.tag, skip: extra.map(p => p.id).join(',') });
        if (page.viewing) q.set('u', page.owner);
        if (page.digestAt) q.set('at', page.digestAt);  // an older digest: more of its days
        api('/digest/more?' + q).then(res => {
            setExtra(x => x.concat(res.papers));
            setState(res.more ? 'idle' : 'done');
        }).catch(e => setState(e.message || 'loading failed, try again'));
    };
    return html`
    <section class=${'digest-section' + (open ? '' : ' folded')}>
        <h2 class="digest-tag">
            <button type="button" class="digest-fold" aria-expanded=${open} onClick=${onToggle}
                    title=${open ? 'collapse this tag' : 'show its papers again'}>
                <span class="fold-mark" aria-hidden="true">${open ? '▾' : '▸'}</span>
                ${s.tag}
                <span class="muted digest-count">${papers.length} paper${papers.length === 1 ? '' : 's'}${open ? '' : ', collapsed'}</span>
            </button>
            <a href=${tagUrl(s.tag)} class="digest-open" title=${'all recommendations for ' + s.tag}>open tag →</a>
        </h2>
        ${open ? html`
        <div class="rel_papers">${papers.map(p => html`<${Paper} key=${p.id} paper=${p} quickTag=${s.tag} />`)}</div>
        ${state === 'loading' ? html`<${Skeleton} count=${3} caption=${'Finding more papers for "' + s.tag + '"…'} />` : null}
        <div class="digest-more">
            ${state === 'done' ? html`<span class="muted">That's all for "${s.tag}" in these days.</span>`
            : state === 'loading' ? null : html`
            <button type="button" class="btn btn-small" onClick=${more}
                    title="the next best papers for this tag from the same days">Load more</button>
            <span class="muted">the next best papers of the same days</span>
            ${state !== 'idle' ? html`<span class="form-error">${state}</span>` : null}`}
        </div>` : null}
    </section>`;
};
export const DigestSections = ({ sections }) => {
    const [folded, setFolded] = useState(() => {
        try { return JSON.parse(localStorage.getItem(FOLDED_KEY)) || []; } catch (e) { return []; }
    });
    const toggle = tag => {
        const next = folded.includes(tag) ? folded.filter(t => t !== tag) : [...folded, tag];
        setFolded(next);
        try { localStorage.setItem(FOLDED_KEY, JSON.stringify(next)); } catch (e) { /* storage blocked: this page only */ }
    };
    return html`<div id="digestwrap">${sections.map(s => html`
        <${DigestSection} key=${s.tag} s=${s} open=${!folded.includes(s.tag)} onToggle=${() => toggle(s.tag)} />`)}</div>`;
};

// "check this tag": how well the tag's papers predict each other, and which don't fit
export const TagCheck = ({ tag }) => {
    const page = useContext(Page);
    const [state, setState] = useState(null); // null | 'loading' | result | {error}
    useEffect(() => { setState(null); heldout.set({ tag: null, ranks: {}, misfit: 0.1 }); }, [tag]);
    const run = () => {
        setState('loading');
        api('/tag_check?tag=' + encodeURIComponent(tag) + (page.viewing ? '&u=' + encodeURIComponent(page.owner) : '')).then(res => {
            setState(res);
            if (res.ranks) heldout.set({ tag, ranks: res.ranks, misfit: res.misfit_threshold });
        }).catch(e => setState({ error: e.message || 'the check failed, try again' }));
    };
    if (state === null || state === 'loading') {
        return html`<div class="tagcheck">
            <button class="linkbtn" onClick=${run} disabled=${state === 'loading'}
                    title="ranks each saved paper with a model trained on the others, to find the ones that don't fit">
                ${state === 'loading' ? 'Checking…' : 'does this tag hang together?'}</button></div>`;
    }
    if (state.error) return html`<div class="tagcheck"><span class="form-error">${state.error}</span></div>`;
    if (!state.median) {
        return html`<div class="tagcheck muted">Save at least ${state.min_papers} papers to "${tag}" to check it.</div>`;
    }
    const m = state.misfits;
    return html`
        <div class="tagcheck card">
            <p>
                Each of your ${state.n} papers in <b>${tag}</b> was ranked by a model trained on the others.
                A typical one lands in the <b>${fmtPct(state.median)}</b> of all papers, 90% of them within
                the ${fmtPct(state.p90)}. ${m.length === 0 ? 'They all fit together well.' : ''}
            </p>
            ${m.length ? html`
            <p>${m.length === 1 ? "This paper doesn't" : 'These ' + m.length + " papers don't"} fit with the rest
                (outside the ${fmtPct(state.misfit_threshold)}):</p>
            <ul class="misfits">${m.map(x => html`<li key=${x.id}>
                <a ...${costly('similar', x.id)}><${MathText} text=${x.title} /></a>
                <span class="muted"> · ${fmtPct(x.rank)}</span></li>`)}</ul>
            <p class="muted">
                ${m.length >= 3
                    ? "If they're about another topic, give them a tag of their own: a side topic in a shared tag gets crowded out of the top of the list, and on its own it gets its own list."
                    : m.length === 1 ? 'Maybe it belongs in another tag, or it is a one-off.' : 'Maybe they belong in another tag, or are one-offs.'}
                ${' '}Remove a paper from a tag with the × on its tag.
            </p>` : null}
        </div>`;
};

// someone else's shared page, or a link to a profile that isn't public
export const ViewBanner = ({ info }) => {
    const m = me.use();
    if (info.not_shared) return html`<div id="log-fun-warn">@${info.not_shared}'s profile isn't public (or there is no such user).</div>`;
    if (!info.viewing) return null;
    return html`<div id="log-fun-warn">👁 You're viewing <b>@${info.owner}</b>'s tags, read-only.
        ${' '}${m.user && !m.readonly ? html`To vote or change something, copy a tag to your own account from its page.
        ${' '}<a href=${'/?u=' + encodeURIComponent(m.user)}>Back to your own tags</a>` : html`<a href="/profile">Log in</a> to copy a tag to your own account.`}</div>`;
};
