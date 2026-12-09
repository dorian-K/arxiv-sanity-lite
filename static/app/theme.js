// light or dark, chosen with the header's toggle (app.js ThemeToggle) and kept in this browser only;
// without a choice the system's. a plain script in <head>, run before the page is drawn, so a chosen
// theme never flashes the other one first. style.css's colors switch on <html data-theme>
(function () {
    try {
        var t = localStorage.getItem('resanity-theme');
        if (t === 'light' || t === 'dark') document.documentElement.dataset.theme = t;
    } catch (e) { /* storage blocked: the system's */ }
})();
