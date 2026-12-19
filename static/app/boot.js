// the first requests, sent as soon as the html is read, while the modules still load (they take a
// few round trips on a cold start): who is logged in (/ui/me), the page's data, and the modules of a
// page app.js loads only when opened (its lazy pages). a plain script in <head> after the import map
// (a deferred one waited behind the modules), run before app.js; lib.js api() takes these answers once
// (takeEarly) instead of asking again. the paths must be the ones the pages ask for (list.js listPath,
// pages.js, account.js, graph.js): a path no page asks for is only a request nobody uses. those with
// the user's name in them guess it from the last visit (lib.js lastMe)
(function () {
    var here = window.location, q = here.search, args = new URLSearchParams(q), user = '';
    try { user = (JSON.parse(localStorage.getItem('resanity-me')) || {}).user || ''; } catch (e) { /* none */ }
    var enc = encodeURIComponent, pid = args.get('pid') || '', tag = args.get('tag') || '', owner = args.get('u') || '';
    var data = {
        '/': '/ui/list' + q,
        '/digest': '/ui/digest' + q,
        '/inspect': '/ui/inspect' + q,
        '/stats': '/ui/stats',
        '/agents': '/ui/agents?' + user,
        '/import': '/ui/import?' + user,
        '/graph': pid ? '/ui/graph?pid=' + enc(pid) + '&root=' + enc(pid) : tag ? '/ui/graph?tag=' + enc(tag) + (owner ? '&u=' + enc(owner) : '') : null,
        '/about': '/ui/page/about',
        '/privacy': '/ui/page/privacy',
        '/imprint': '/ui/page/imprint',
    }[here.pathname];
    var early = {};
    var ask = function (path) {
        // a failed request is left to api(), which asks again and says what went wrong
        early[path] = fetch(path, { headers: { Accept: 'application/json' } });
        early[path].catch(function () {});
    };
    ask('/ui/me');
    if (data) ask(data);
    window.resanityEarly = early;
    // as app.js lazy(): the page's module and what it imports
    var lazy = { '/graph': ['app/graph', 'app/graph-edges'], '/offline': ['app/offline'], '/read': ['app/reader', 'app/offline'] }[here.pathname];
    try {
        var map = JSON.parse(document.querySelector('script[type="importmap"]').textContent).imports;
        (lazy || []).forEach(function (spec) {
            var l = document.createElement('link');
            l.rel = 'modulepreload';
            l.href = map[spec];
            document.head.appendChild(l);
        });
    } catch (e) { /* app.js asks for them */ }
})();
