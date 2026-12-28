(() => {
  // Faults a player sees at once and no error tells: NaN on the screen, words over words, words cut off, a playfield that does not fit the window.
  const bad = /NaN(?![a-z])|\bundefined\b|\[object \w+\]/, seen = new Map(); let on = false, words = [];
  const me = +(String(new Error().stack).match(/:(\d+):\d+\)?$/m) || [])[1];
  const line = () => [...String(new Error().stack).matchAll(/:(\d+):\d+\)?$/gm)].map(x => +x[1]).filter(n => n !== me).slice(0, 3);
  const P = CanvasRenderingContext2D.prototype;
  for (const name of ['fillText', 'strokeText']) { const old = P[name]; P[name] = function (...a) {
    try { const s = String(a[0]); if (bad.test(s)) { const at = line(), k = 'nan' + at[0], x = seen.get(k); if (x) x.times++; else if (seen.size < 40) seen.set(k, { kind: 'nan', what: s.slice(0, 60), at, times: 1 }); }
      if (on && s.trim() && this.canvas.isConnected && this.globalAlpha > .3 && words.length < 400) { const m = this.getTransform(); if (Math.abs(m.b) < .01 && Math.abs(m.c) < .01) {
        const t = this.measureText(s), x0 = a[1] - t.actualBoundingBoxLeft, x1 = a[1] + t.actualBoundingBoxRight, y0 = a[2] - t.actualBoundingBoxAscent, y1 = a[2] + t.actualBoundingBoxDescent;
        words.push({ s: s.slice(0, 40), c: this.canvas, b: [m.a * x0 + m.e, m.d * y0 + m.f, m.a * x1 + m.e, m.d * y1 + m.f], at: line() }); } } } catch (e) {}
    return old.apply(this, a); }; }
  const over = (p, q) => { const w = Math.min(p[2], q[2]) - Math.max(p[0], q[0]), h = Math.min(p[3], q[3]) - Math.max(p[1], q[1]); return w > 2 && h > 2 ? w * h / Math.max(1, Math.min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1]))) : 0; };
  const frame = () => new Promise(done => { const end = setTimeout(() => done([]), 1500); requestAnimationFrame(() => { words = []; on = true; requestAnimationFrame(() => { on = false; clearTimeout(end); done(words); }); }); });
  const box = b => b.map(Math.round), say = b => { const q = box(b); return `x ${q[0]}..${q[2]} y ${q[1]}..${q[3]}`; };
  const canvas = w => { const out = new Map(); w.forEach((p, i) => { const W = p.c.width, H = p.c.height, a = (p.b[2] - p.b[0]) * (p.b[3] - p.b[1]), inside = Math.max(0, Math.min(W, p.b[2]) - Math.max(0, p.b[0])) * Math.max(0, Math.min(H, p.b[3]) - Math.max(0, p.b[1]));
      if (a > 0 && inside > 0 && inside < .85 * a) out.set('cut' + p.s, { kind: 'cut', what: `"${p.s}" at ${say(p.b)}, the canvas is ${W} x ${H}`, at: p.at, times: 1 });
      for (const q of w.slice(i + 1)) if (q.c === p.c && q.s !== p.s && !q.s.startsWith(p.s) && !p.s.startsWith(q.s) && over(p.b, q.b) > .3) out.set('words' + p.at[0] + q.at[0], { kind: 'words', what: `"${p.s}" at ${say(p.b)} and "${q.s}" at ${say(q.b)}`, at: [...new Set([p.at[0], q.at[0]])], times: 1 }); }); return out; };
  const name = e => e.tagName.toLowerCase() + (e.id ? '#' + e.id : typeof e.className === 'string' && e.className.trim() ? '.' + e.className.trim().split(/\s+/)[0] : '');
  const page = () => { const out = new Map(), T = []; const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); let n, k = 0;
    while ((n = walk.nextNode()) && ++k < 1500) { const e = n.parentElement, s = n.data.trim(); if (!s || !e || /^(SCRIPT|STYLE|NOSCRIPT|OPTION|TEMPLATE)$/.test(e.tagName)) continue; if (!e.checkVisibility || !e.checkVisibility({ opacityProperty: true, visibilityProperty: true })) continue;
      const r = document.createRange(); r.selectNodeContents(n); const q = r.getBoundingClientRect(); if (q.width < 3 || q.height < 3) continue; const mx = (q.left + q.right) / 2, my = (q.top + q.bottom) / 2;
      if (bad.test(s)) out.set('nan' + name(e), { kind: 'nan', what: `"${s.slice(0, 60)}" in ${name(e)}`, at: [], times: 1 });
      if (mx < 0 || my < 0 || mx > innerWidth || my > innerHeight) continue; const top = document.elementFromPoint(mx, my); T.push({ e, s: s.slice(0, 40), b: [q.left, q.top, q.right, q.bottom], top }); }
    T.forEach((p, i) => T.slice(i + 1).forEach(q => { if (p.e === q.e || p.e.contains(q.e) || q.e.contains(p.e) || out.size > 12) return; if (over(p.b, q.b) > .3) { const solid = [p, q].some(z => { for (let e = z.e; e && e !== document.body; e = e.parentElement) { const m = getComputedStyle(e).backgroundColor.match(/[\d.]+/g); if (m && (m.length < 4 || +m[3] > .9) && !e.contains(z === p ? q.e : p.e)) return true; } return false; });
      if (!solid || [p, q].every(z => z.top && (z.top === z.e || z.e.contains(z.top) || z.top.contains(z.e)))) out.set('words' + name(p.e) + name(q.e), { kind: 'words', what: `"${p.s}" in ${name(p.e)} at ${say(p.b)} and "${q.s}" in ${name(q.e)} at ${say(q.b)}`, at: [], times: 1 }); } }));
    const blank = [...document.querySelectorAll('canvas')].filter(c => { const q = c.getBoundingClientRect(); if (q.width < 8 || q.height < 8 || q.width > 220 || q.height > 220 || !c.checkVisibility() || c.width * c.height > 100000 || !c.width || !c.height) return false; try { const x = document.createElement('canvas').getContext('2d'); x.canvas.width = c.width; x.canvas.height = c.height; x.drawImage(c, 0, 0); return !x.getImageData(0, 0, c.width, c.height).data.some((v, i) => i % 4 === 3 && v); } catch (e) { return false; } });
    if (blank.length) out.set('empty', { kind: 'empty', what: `${blank.length} small <canvas> on the page (${name(blank[0])} in ${name(blank[0].parentElement)}), nothing was ever drawn on ${blank.length > 1 ? 'them' : 'it'}; size ${blank[0].width} x ${blank[0].height}`, at: [], times: 1, count: 1 });
    const big = [...document.querySelectorAll('canvas')].map(c => [c, c.getBoundingClientRect()]).sort((a, b) => b[1].width * b[1].height - a[1].width * a[1].height)[0];
    if (big && big[1].width > 200 && (big[1].bottom > innerHeight + 12 || big[1].right > innerWidth + 12 || big[1].left < -12 || big[1].top < -12)) out.set('window', { kind: 'window', what: `the canvas stands at ${say([big[1].left, big[1].top, big[1].right, big[1].bottom])}, the window is ${innerWidth} x ${innerHeight}`, at: [], times: 1 });
    if (!out.has('window') && scrollY > 8) out.set('window', { kind: 'window', what: `the page is ${document.documentElement.scrollHeight} high, the window ${innerHeight}: Space and the arrow keys scroll the page, the top ${Math.round(scrollY)} pixels are out of sight`, at: [], times: 1 });
    if (big && big[1].width > 200 && Math.min(innerWidth / big[1].width, innerHeight / big[1].height) > 1.55) out.set('small', { kind: 'small', what: `the canvas is shown ${Math.round(big[1].width)} x ${Math.round(big[1].height)} in a window of ${innerWidth} x ${innerHeight}`, at: [], times: 1 });
    return out; };
  const both = (a, b) => [...a].filter(([k]) => b.has(k)).map(([, v]) => v);
  Object.defineProperty(window, '__tg_look', { value: async () => { const a = canvas(await frame()), p = page(); await new Promise(r => setTimeout(r, 450)); const b = canvas(await frame()), q = page(); return [...seen.values(), ...both(a, b), ...both(p, q)].slice(0, 20); } });
})();
