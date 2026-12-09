// the citation graph's citations, painted off the page's thread (user: "I want steady 60fps").
// thousands of long translucent curves are what costs the most to paint, and a canvas defers its painting
// to when the frame is shown, so on the page's thread a slow paint dropped frames however it was timed.
// as a module worker (graph.js starts it) it paints each job onto an OffscreenCanvas and sends the
// picture back as an ImageBitmap, which the page shows on a bitmaprenderer canvas under the papers,
// while the page goes on at full speed. graph.js imports paintEdges too, for browsers without workers
// that can paint offscreen.

// a job: the canvas size in device pixels, dpr, the view {x, y, k}, and groups of citations in the order
// they are painted, each {color, alpha, width (graph units), pts: Float32Array of ax, ay, bx, by, ...}
export const paintEdges = (ctx, job) => {
    const { w, h, dpr, view: v, groups } = job;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.setTransform(dpr * v.k, 0, 0, dpr * v.k, dpr * v.x, dpr * v.y);
    for (const gr of groups) {
        ctx.strokeStyle = gr.color; ctx.globalAlpha = gr.alpha; ctx.lineWidth = gr.width;
        const p = gr.pts;
        ctx.beginPath();
        for (let i = 0; i < p.length; i += 4) {
            const mx = (p[i] + p[i + 2]) / 2;
            ctx.moveTo(p[i], p[i + 1]);
            ctx.bezierCurveTo(mx, p[i + 1], mx, p[i + 3], p[i + 2], p[i + 3]);
        }
        ctx.stroke();
    }
};

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
    let canvas = null;
    self.onmessage = e => {
        const job = e.data;
        try {
            if (!canvas) canvas = new OffscreenCanvas(job.w, job.h);
            if (canvas.width !== job.w || canvas.height !== job.h) { canvas.width = job.w; canvas.height = job.h; }
            paintEdges(canvas.getContext('2d'), job);
            const bitmap = canvas.transferToImageBitmap();
            self.postMessage({ id: job.id, bitmap }, [bitmap]);
        } catch (err) {
            self.postMessage({ id: job.id, error: String(err) });
        }
    };
}
