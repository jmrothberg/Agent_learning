(() => {
  // Faults a player sees at once and no error tells: NaN on the screen, words over words, words cut off, a playfield that does not fit the window.
  const bad = /NaN(?![a-z])|\bundefined\b|\[object \w+\]/, seen = new Map(); let on = false, words = [], texts = [];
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
  const frame = () => new Promise(done => {
    let id, expired = false;
    const end = setTimeout(() => {
      expired = true;
      on = false; words = [];
      done(words);
      // A page may supply its own animation scheduler. Ignore late callbacks even if cancellation fails.
      try { if (id != null) window.cancelAnimationFrame(id); } catch {}
    }, 1500);
    id = requestAnimationFrame(() => {
      if (expired) return;
      words = []; on = true;
      id = requestAnimationFrame(() => {
        if (expired) return;
        on = false; clearTimeout(end); done(words);
      });
    });
  });
  const box = b => b.map(Math.round), say = b => { const q = box(b); return `x ${q[0]}..${q[2]} y ${q[1]}..${q[3]}`; };
  const canvas = w => { const out = new Map(); w.forEach((p, i) => { const W = p.c.width, H = p.c.height, a = (p.b[2] - p.b[0]) * (p.b[3] - p.b[1]), inside = Math.max(0, Math.min(W, p.b[2]) - Math.max(0, p.b[0])) * Math.max(0, Math.min(H, p.b[3]) - Math.max(0, p.b[1]));
      if (a > 0 && inside > 0 && inside < .85 * a) out.set('cut' + p.s, { kind: 'cut', what: `"${p.s}" at ${say(p.b)}, the canvas is ${W} x ${H}`, at: p.at, times: 1 });
      for (const q of w.slice(i + 1)) if (q.c === p.c && q.s !== p.s && !q.s.startsWith(p.s) && !p.s.startsWith(q.s) && over(p.b, q.b) > .3) out.set('words' + p.at[0] + q.at[0], { kind: 'words', what: `"${p.s}" at ${say(p.b)} and "${q.s}" at ${say(q.b)}`, at: [...new Set([p.at[0], q.at[0]])], times: 1 }); }); return out; };
  const name = e => e.tagName.toLowerCase() + (e.id ? '#' + e.id : typeof e.className === 'string' && e.className.trim() ? '.' + e.className.trim().split(/\s+/)[0] : '');
  const page = () => { texts = []; const out = new Map(), T = [], all = []; const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); let n, k = 0;
    while ((n = walk.nextNode()) && ++k < 1500) { const e = n.parentElement, s = n.data.trim(); if (!s || !e || /^(SCRIPT|STYLE|NOSCRIPT|OPTION|TEMPLATE)$/.test(e.tagName)) continue; if (!e.checkVisibility || !e.checkVisibility({ opacityProperty: true, visibilityProperty: true })) continue;
      const r = document.createRange(); r.selectNodeContents(n); const q = r.getBoundingClientRect(); if (q.width < 3 || q.height < 3) continue; const mx = (q.left + q.right) / 2, my = (q.top + q.bottom) / 2;
      if (bad.test(s)) out.set('nan' + name(e), { kind: 'nan', what: `"${s.slice(0, 60)}" in ${name(e)}`, at: [], times: 1 });
      all.push(q); if (mx < 0 || my < 0 || mx > innerWidth || my > innerHeight) continue; const top = document.elementFromPoint(mx, my); texts.push(s); T.push({ e, s: s.slice(0, 40), b: [q.left, q.top, q.right, q.bottom], top }); }
    T.forEach((p, i) => T.slice(i + 1).forEach(q => { if (p.e === q.e || p.e.contains(q.e) || q.e.contains(p.e) || out.size > 12 || Math.min([...p.s].length, [...q.s].length) < 3) return;
      if (over(p.b, q.b) > .3) { const solid = [p, q].some(z => { for (let e = z.e; e && e !== document.body; e = e.parentElement) { const m = getComputedStyle(e).backgroundColor.match(/[\d.]+/g); if (m && (m.length < 4 || +m[3] > .9) && !e.contains(z === p ? q.e : p.e)) return true; } return false; });
      if (!solid || [p, q].every(z => z.top && (z.top === z.e || z.e.contains(z.top) || z.top.contains(z.e)))) out.set('words' + name(p.e) + name(q.e), { kind: 'words', what: `"${p.s}" in ${name(p.e)} at ${say(p.b)} and "${q.s}" in ${name(q.e)} at ${say(q.b)}`, at: [], times: 1 }); } }));
    const blank = [...document.querySelectorAll('canvas')].filter(c => { const q = c.getBoundingClientRect(); if (q.width < 8 || q.height < 8 || q.width > 220 || q.height > 220 || !c.checkVisibility() || c.width * c.height > 100000 || !c.width || !c.height) return false; try { const x = document.createElement('canvas').getContext('2d'); x.canvas.width = c.width; x.canvas.height = c.height; x.drawImage(c, 0, 0); return !x.getImageData(0, 0, c.width, c.height).data.some((v, i) => i % 4 === 3 && v); } catch (e) { return false; } });
    if (blank.length) out.set('empty', { kind: 'empty', what: `${blank.length} small <canvas> on the page (${name(blank[0])} in ${name(blank[0].parentElement)}), nothing was ever drawn on ${blank.length > 1 ? 'them' : 'it'}; size ${blank[0].width} x ${blank[0].height}`, at: [], times: 1, count: 1 });
    const big = [...document.querySelectorAll('canvas')].map(c => [c, c.getBoundingClientRect()]).sort((a, b) => b[1].width * b[1].height - a[1].width * a[1].height)[0];
    // what stands above and below the playfield, and the room that is left for it
    const g = big && big[1], beside = big ? all.filter(q => q.right > g.left && q.left < g.right) : [], up = beside.filter(q => q.bottom <= g.top + 4).map(q => q.top), down = beside.filter(q => q.top >= g.bottom - 4).map(q => q.bottom);
    const free = g ? innerHeight - (up.length ? g.top - Math.min(...up) + 12 : 12) - (down.length ? Math.max(...down) - g.bottom + 12 : 12) : 0, fit = g ? Math.min(1, free / g.height, (innerWidth - 16) / g.width) : 1;
    if (big && big[1].width > 200 && (big[1].bottom > innerHeight + 12 || big[1].right > innerWidth + 12 || big[1].left < -12 || big[1].top < -12)) out.set('window', { kind: 'window', what: `the canvas stands at ${say([big[1].left, big[1].top, big[1].right, big[1].bottom])}, the window is ${innerWidth} x ${innerHeight}` + (fit < .98 && fit > .35 ? `. Only the size at which the page shows it is wrong. Leave the canvas' own width and height, the tiles and every coordinate as they are, and give it a smaller CSS size where the page or the script sets that now: here at most ${Math.floor(g.width * fit)} x ${Math.floor(g.height * fit)}, worked out from innerWidth and innerHeight minus the ${Math.round(innerHeight - free)} pixels that the rest of the page needs` : ''), at: [], times: 1 });
    // what stands above the top edge cannot be reached by scrolling either: a centered column that is too high
    const above = big && big[1].width > 200 && !out.has('window') && scrollY < 2 && beside.filter(q => q.bottom < 2 || q.top < -6).length > 1 && Math.min(...up); if (above && above < -6) out.set('window', { kind: 'window', what: `texts above the canvas are out of sight: they begin at y ${Math.round(above)}, above the top of the window. With the canvas (${Math.round(g.width)} x ${Math.round(g.height)} on the page) the whole column is higher than the window, ${innerHeight}` + (fit < .98 && fit > .35 ? `. Leave the canvas' own width and height and every coordinate as they are, and give it a smaller CSS size: here at most ${Math.floor(g.width * fit)} x ${Math.floor(g.height * fit)}, worked out from innerWidth and innerHeight minus what the rest of the page needs` : ''), at: [], times: 1 });
    if (!out.has('window') && scrollY > 8) out.set('window', { kind: 'window', what: `the page is ${document.documentElement.scrollHeight} high, the window ${innerHeight}: Space and the arrow keys scroll the page, the top ${Math.round(scrollY)} pixels are out of sight`, at: [], times: 1 });
    // an empty gap to a line at the edge of the window is room, too
    const tall = g ? (up.length ? Math.max(...beside.filter(q => q.bottom <= g.top + 4).map(q => q.bottom)) - Math.min(...up) + 16 : 12) + (down.length ? Math.max(...down) - Math.min(...beside.filter(q => q.top >= g.bottom - 4).map(q => q.top)) + 16 : 12) : 0;
    if (big && big[1].width > 200 && Math.min(innerWidth / big[1].width, (innerHeight - tall) / big[1].height) > 1.55) out.set('small', { kind: 'small', what: `the canvas is shown ${Math.round(big[1].width)} x ${Math.round(big[1].height)} in a window of ${innerWidth} x ${innerHeight}`, at: [], times: 1 });
    return out; };
  const both = (a, b) => [...a].filter(([k]) => b.has(k)).map(([, v]) => v);
  // a canvas made larger than what is ever painted on it
  const blank = () => { const c = [...document.querySelectorAll('canvas')].filter(c => { const r = c.getBoundingClientRect(); return c.width > 200 && c.height > 200 && r.width * r.height > innerWidth * innerHeight * .15; })[0]; if (!c) return []; const k = document.createElement('canvas'); k.width = k.height = 40; const x = k.getContext('2d'); let d; try { x.drawImage(c, 0, 0, 40, 40); d = x.getImageData(0, 0, 40, 40).data; } catch (e) { return []; }
    let w = 0, h = 0; for (let i = 0; i < 1600; i++) if (d[i * 4 + 3] > 8) { w = Math.max(w, i % 40 + 1); h = Math.max(h, Math.floor(i / 40) + 1); } if (w < 8 || h < 8) return []; const low = h < 31, side = w < 31;
    return low || side ? [{ kind: 'wide', what: `the canvas is ${c.width} x ${c.height}, but nothing is ever painted ${low ? `below y ${Math.round(h * c.height / 40)}` : ''}${low && side ? ' or ' : ''}${side ? `right of x ${Math.round(w * c.width / 40)}` : ''}, so a large part of it stays empty. Make the canvas as large as what is painted, then show it as large as the window allows`, at: [], times: 1, count: 2 }] : []; };
  // a canvas pulled wider or higher than it is drawn: circles become eggs
  const bent = () => { const c = [...document.querySelectorAll('canvas')].map(c => [c, c.getBoundingClientRect()]).filter(([c, r]) => c.width && c.height && r.width * r.height > innerWidth * innerHeight * .15 && !/contain|cover|none/.test(getComputedStyle(c).objectFit)).find(([c, r]) => { const k = r.width / c.width / (r.height / c.height); return k > 1.15 || k < .87; });
    return c ? [{ kind: 'wide', what: `the canvas is ${c[0].width} x ${c[0].height}, but it is shown at ${Math.round(c[1].width)} x ${Math.round(c[1].height)} on the page, so all in it is pulled ${c[1].width / c[0].width > c[1].height / c[0].height ? 'wide' : 'high'}. Give both the same proportion: the largest size with ${c[0].width} : ${c[0].height} that fits, or a canvas made in the size it is shown in`, at: [], times: 1, count: 2 }] : []; };
  // a walk through a 3D world, or all lives and balls, lost while one still looks around; a bird that falls or a snake may end that soon
  const lost = said => { const s = typeof THREE === 'undefined' && !said.some(x => /\b(lives|balls|ships)\b/i.test(x)) ? '' : said.find(x => x.length < 32 && /\bgame over\b|\bdefeat(ed)?\b|\byou (died|are dead|were killed|lose|lost)\b|\bwasted\b|\bmission failed\b/i.test(x)); return s ? [{ kind: 'over', what: `"${s.trim()}" is on the screen ${Math.round(performance.now() / 1000)} seconds after the page was opened`, at: [], times: 1, count: 3 }] : []; };
  Object.defineProperty(window, '__tg_look', { value: async () => { const a = canvas(await frame()), p = page(); await new Promise(r => setTimeout(r, 450)); const b = canvas(await frame()), q = page(); return [...seen.values(), ...both(a, b), ...both(p, q), ...lost([...words.map(w => w.s), ...texts]), ...bent(), ...blank()].slice(0, 20); } });
})();
