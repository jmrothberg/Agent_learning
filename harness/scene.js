(() => {
  // One frame in numbers: which function paints what, and where on the canvas. __tg_layout counts what hangs in the air, stands off the canvas or lies under a panel.
  let on = false, rows = [], last = null;
  const names = () => String(new Error().stack).split('\n').slice(1).map(l => (l.match(/at (?:Object\.|Array\.)?([\w$.]+) \(/) || [])[1]).filter(n => n && !/^(names|add|CanvasRendering|new|Array|HTML|Object|eval)/.test(n)).slice(0, 12);
  const add = (c, x0, y0, x1, y1, what, solid) => { if (!c.canvas.isConnected) return; const m = c.getTransform(), p = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]].map(([x, y]) => [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f]), X = p.map(q => q[0]), Y = p.map(q => q[1]); rows.push([names(), Math.min(...X), Math.min(...Y), Math.max(...X), Math.max(...Y), what, c.canvas, solid, rows.length]); };
  const P = CanvasRenderingContext2D.prototype, wrap = (n, f) => { const old = P[n]; P[n] = function (...a) { if (on) try { f(this, a); } catch (e) {} return old.apply(this, a); }; };
  const path = new WeakMap(), grow = (c, x, y) => { const b = path.get(c) || path.set(c, [1e9, 1e9, -1e9, -1e9]).get(c); b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y); };
  wrap('fillRect', (c, a) => add(c, a[0], a[1], a[0] + a[2], a[1] + a[3], undefined, c.globalAlpha > .9 && typeof c.fillStyle === 'string' && c.fillStyle[0] === '#')); wrap('strokeRect', (c, a) => add(c, a[0], a[1], a[0] + a[2], a[1] + a[3]));
  wrap('drawImage', (c, a) => { const n = a.length, w = n > 5 ? a[7] : n > 3 ? a[3] : a[0].width, h = n > 5 ? a[8] : n > 3 ? a[4] : a[0].height, x = n > 5 ? a[5] : a[1], y = n > 5 ? a[6] : a[2]; add(c, x, y, x + w, y + h); });
  wrap('beginPath', c => path.delete(c)); wrap('moveTo', (c, a) => grow(c, a[0], a[1])); wrap('lineTo', (c, a) => grow(c, a[0], a[1])); wrap('rect', (c, a) => { grow(c, a[0], a[1]); grow(c, a[0] + a[2], a[1] + a[3]); });
  wrap('arc', (c, a) => { grow(c, a[0] - a[2], a[1] - a[2]); grow(c, a[0] + a[2], a[1] + a[2]); });
  for (const n of ['fill', 'stroke']) wrap(n, c => { const b = path.get(c); if (b && b[2] > b[0] - 1) add(c, ...b); });
  wrap('fillText', (c, a) => { const w = c.measureText(a[0]).width, h = parseFloat((c.font.match(/([\d.]+)px/) || [0, 10])[1]), x = a[1] - ({ center: w / 2, right: w, end: w }[c.textAlign] || 0), y = a[2] - ({ top: 0, middle: h / 2 }[c.textBaseline] ?? h); add(c, x, y, x + w, y + h, String(a[0]).slice(0, 30)); });
  const frame = () => new Promise(done => { const end = setTimeout(() => done([]), 1500); requestAnimationFrame(() => { rows = []; on = true; requestAnimationFrame(() => { on = false; clearTimeout(end); done(rows); }); }); });
  window.__tg_scene = async () => { rows = await frame(); return tell(); };
  window.__tg_layout = async () => { rows = await frame(); const text = tell(), a = last; await new Promise(r => setTimeout(r, 450)); rows = await frame(); tell(); return { text, faults: a && last ? faults(a, last) : [] }; };
  const faults = (a, z) => { const { W, H } = a, out = [], still = a.things.filter(t => z.things.some(u => u.n === t.n && u.b.every((v, i) => Math.abs(v - t.b[i]) <= 1))), say = b => `x ${b[0]}..${b[2]} y ${b[1]}..${b[3]}`;
    const small = t => t.b[2] - t.b[0] < W * .3 && t.b[3] - t.b[1] < H * .45, size = t => (t.b[2] - t.b[0]) * (t.b[3] - t.b[1]), touch = (p, q) => p.b[0] <= q.b[2] + 4 && p.b[2] >= q.b[0] - 4 && p.b[1] <= q.b[3] + 4 && p.b[3] >= q.b[1] - 4;
    const by = new Map(); still.forEach(t => (by.get(t.n) || by.set(t.n, []).get(t.n)).push(t));
    for (const [n, g] of by) { if (g.length < 4 || g.length > 40 || g.some(t => t.words.length)) continue; let best = null; for (const [m, h] of by) { if (m === n || h.length > 40 || !h.some(u => Math.max(u.b[2] - u.b[0], u.b[3] - u.b[1]) > 3 * Math.max(...g.map(t => Math.min(t.b[2] - t.b[0], t.b[3] - t.b[1])))) || h.some(t => t.words.length) || h.some(t => size(t) > W * H * .3)) continue; const on = g.filter(t => h.some(u => touch(t, u))); if (on.length >= g.length * .4 && on.length < g.length && (!best || on.length > best.on.length)) best = { m, h, on }; }
      if (best) { const off = g.filter(t => !best.on.includes(t) && small(t) && size(t) > 60 && ![...by].some(([m, h]) => m !== n && h.some(u => size(u) < W * H * .3 && touch(t, u)))); if (off.length) out.push({ kind: 'loose', what: `${best.on.length} of ${g.length} things painted by ${n} touch what ${best.m} paints, but ${off.length === 1 ? 'this one touches' : 'these touch'} nothing: ${off.slice(0, 5).map(t => say(t.b)).join('; ')}. ${best.m} paints: ${best.h.slice(0, 8).map(t => say(t.b)).join('; ')}`, count: off.length }); } }
    for (const t of still) if (small(t) && !t.words.length && size(t) > 60) { const w = Math.max(0, Math.min(W, t.b[2]) - Math.max(0, t.b[0])) * Math.max(0, Math.min(H, t.b[3]) - Math.max(0, t.b[1])) / size(t); if (w > .05 && w < .8 && by.get(t.n).length < 3) out.push({ kind: 'off', what: `${t.n} paints a thing that stands still at ${say(t.b)}, partly off the canvas (${W} x ${H})`, count: 1 }); }
    const bars = a.mine.filter(r => r[7] && r[3] - r[1] >= W * .9 && r[4] - r[2] < H * .3 && r[4] - r[2] > 12);
    for (const t of still) if (small(t) && !t.words.length && size(t) > 60 && by.get(t.n).length < 4) { const c = bars.find(r => r[8] > t.from && r[0].every(f => f !== t.n)); if (!c) continue; const h = Math.max(0, Math.min(t.b[3], c[4]) - Math.max(t.b[1], c[2])) / (t.b[3] - t.b[1]); if (h > .3 && h < 1) out.push({ kind: 'covered', what: `${t.n} stands at ${say(t.b)}, but ${c[0][0] === 'px' ? c[0][1] : c[0].slice(-3)[0] || c[0][0]} paints a panel over it at ${say([1, 2, 3, 4].map(i => Math.round(c[i])))}`, count: 1 }); }
    const all = new Map(); a.things.forEach(t => (all.get(t.n) || all.set(t.n, []).get(t.n)).push(t)); const out4 = t => t.b[0] < -4 || t.b[1] < -4 || t.b[2] > W + 4 || t.b[3] > H + 4, wide = [...all].filter(([, g]) => g.some(out4));
    if (wide.length === 1) { const [n, g] = wide[0]; if (g.length > 3 && g.every(out4) && g.every(t => small(t) && size(t) > 60 && !t.words.length) && z.things.filter(t => t.n === n).length > 3 && z.things.every(t => t.n !== n || out4(t))) out.push({ kind: 'off', what: `not one of the ${g.length} things painted by ${n} lies inside the canvas (${W} x ${H}): they are at ${g.slice(0, 5).map(t => say(t.b)).join('; ')}. The places are worked out in other units, or a transform counts twice`, count: Math.min(6, g.length) }); }
    if (a.things.length < 3 && z.things.length < 3 && W * H > 2e5 && a.canvas === z.canvas) {
      const big = a.canvas, r = big.getBoundingClientRect();
      if (r.width * r.height > innerWidth * innerHeight * .25 && document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2) === big) {
        const s = document.createElement('canvas'); s.width = 64; s.height = 40;
        const x = s.getContext('2d'), pixels = [];
        x.drawImage(big, 0, 0, s.width, s.height);
        try {
          const d = x.getImageData(0, 0, s.width, s.height).data;
          for (let i = 0; i < d.length; i += 4) pixels.push([d[i], d[i + 1], d[i + 2]]);
        } catch (e) {
          // Cross-origin images can be displayed even when pixel reads are forbidden.
          if (e.name !== 'SecurityError') throw e;
        }
        if (pixels.length) {
          const mid = pixels.sort((p, q) => p[0] + p[1] + p[2] - q[0] - q[1] - q[2])[pixels.length / 2];
          const even = pixels.filter(p => p.every((v, k) => Math.abs(v - mid[k]) < 13)).length / pixels.length;
          if (even > .985) out.push({ kind: 'bare', what: `the playfield is empty: ${Math.round(even * 100)}% of the ${W} x ${H} canvas has the background's color, and only ${a.things.length} thing${a.things.length === 1 ? ' is' : 's are'} painted on it. Find out why the world around the player is not painted`, count: 6 });
        }
      }
    }
    const same = (r, rs) => rs.some(q => q[5] === r[5] && [1, 2, 3, 4].every(i => Math.abs(q[i] - r[i]) <= 1)), hit = new Set();
    a.mine.forEach((t, i) => { const w = t[3] - t[1], h = t[4] - t[2]; if (!t[5] || !String(t[5]).trim() || w < 14 || h < 7 || hit.size > 3 || t[1] < 0 || t[3] > W || !same(t, z.mine)) return;
      const c = a.mine.find((r, k) => k > i && !r[5] && r[3] - r[1] > 14 && r[4] - r[2] > 14 && (r[3] - r[1]) * (r[4] - r[2]) < W * H * .12 && Math.min(r[4], t[4]) - Math.max(r[2], t[2]) > h * .6 && [r[1], r[3]].some(x => x > t[1] + w * .15 && x < t[3] - w * .15) && same(r, z.mine));
      if (c && !hit.has(t[5])) { hit.add(t[5]); out.push({ kind: 'covered', what: `the word "${t[5]}" at x ${Math.round(t[1])}..${Math.round(t[3])} y ${Math.round(t[2])}..${Math.round(t[4])} is cut by a box that ${c[0][0] || 'the script'} paints over it at x ${Math.round(c[1])}..${Math.round(c[3])} y ${Math.round(c[2])}..${Math.round(c[4])}`, count: 1 }); } });
    return out.slice(0, 8); };
  const tell = () => { if (!rows.length) return ''; const big = rows.map(r => r[6]).sort((a, b) => b.width * b.height - a.width * a.height)[0], W = big.width, H = big.height, mine = rows.filter(r => r[6] === big), chains = mine.map(r => [...r[0]].reverse()); let k = 0; const first = chains.reduce((x, y) => y.length > x.length ? y : x, []); while (k < first.length - 1 && chains.every(c => c.length <= k || c[k] === first[k])) k++;
    const groups = new Map(); last = { W, H, things: [], mine, canvas: big }; mine.forEach((r, i) => { const n = chains[i][k] || chains[i].at(-1) || 'main'; if (r[3] - r[1] >= W * .98 && r[4] - r[2] >= H * .98) return; (groups.get(n) || groups.set(n, []).get(n)).push(r); });
    const out = [`canvas ${W} wide, ${H} high; x grows to the right, y grows down`];
    for (const [n, g] of groups) { const boxes = []; for (const r of g) { let b = r.slice(1, 5), words = r[5] ? [r[5]] : []; for (let i = 0; i < boxes.length; i++) { const o = boxes[i]; if (b[0] <= o.b[2] + 3 && b[2] >= o.b[0] - 3 && b[1] <= o.b[3] + 3 && b[3] >= o.b[1] - 3) { b = [Math.min(b[0], o.b[0]), Math.min(b[1], o.b[1]), Math.max(b[2], o.b[2]), Math.max(b[3], o.b[3])]; words = [...o.words, ...words]; boxes.splice(i, 1); i = -1; } } boxes.push({ b, words, from: r[8], cover: r[7] }); }
      for (const x of boxes) last.things.push({ n, b: x.b.map(Math.round), words: x.words, from: x.from });
      out.push(`${n}: ` + boxes.slice(0, 14).map(({ b, words }) => { const q = b.map(Math.round); return `x ${q[0]}..${q[2]} y ${q[1]}..${q[3]}` + (words.length ? ` "${[...new Set(words)].join(' ').slice(0, 60)}"` : '') + (q[0] < 0 || q[1] < 0 || q[2] > W || q[3] > H ? ' (partly off the canvas)' : ''); }).join('; ') + (boxes.length > 14 ? `; and ${boxes.length - 14} more` : '')); }
    return out.join('\n'); };
})();
