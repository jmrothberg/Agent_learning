(() => {
  // What a canvas swallows without a word: numbers that are none, colours that are none, pictures with nothing in them.
  // An error deep in a library still shows the page's own line.
  Error.stackTraceLimit = 60;
  // The browser may date the first frame before the script's own performance.now(). It does so now and then; here always.
  const raf = window.requestAnimationFrame, clock = performance.now.bind(performance); let read = 0, first = 0, early = 0;
  performance.now = () => { const t = clock(); if (!first) read = t; return t; };
  window.requestAnimationFrame = f => { if (typeof f !== 'function') return raf.call(window, f); read ||= clock(); return raf.call(window, t => { if (!first) { first = t; early = Math.min(t, read - 5); } return f(t === first ? early : t); }); };
  const found = new Map(), colours = new Map(), looked = new WeakSet(); let pictures = 0, empty = 0;
  const me = +(String(new Error().stack).match(/:(\d+):\d+\)?$/m) || [])[1];
  const line = () => [...String(new Error().stack).matchAll(/:(\d+):\d+\)?$/gm)].map(x => +x[1]).filter(n => n !== me).slice(0, 3);
  const note = (kind, what) => { if (found.size > 200) return; const at = line(), key = kind + at[0]; const x = found.get(key); if (x) x.times++; else { found.set(key, { kind, what, at, times: 1 }); if (window.__tg_stop && (kind === 'number' || /NaN|undefined/.test(what))) debugger; } };
  const show = v => v === undefined ? 'undefined' : typeof v === 'number' || typeof v === 'string' ? JSON.stringify(v) ?? String(v) : v === null ? 'null' : Object.prototype.toString.call(v).slice(8, -1);
  const said = (name, a) => name + '(' + [...a].map(v => Number.isNaN(v) ? 'NaN' : show(v)).join(', ').slice(0, 120) + ')';
  // a picture made beforehand whose drawing lies beside its own canvas: the figure is painted around 0, 0 and nobody moved it into the middle (Street Fighter 20261229)
  const room = new WeakMap(); let large = 0;
  const grown = (g, name, a) => { let b = room.get(g); if (b === null) return; if (!b) { if (!g.canvas || g.canvas.isConnected) { room.set(g, null); return; } room.set(g, b = { n: 0, x0: 1e9, y0: 1e9, x1: -1e9, y1: -1e9 }); } if (b.n++ > 4000) return;
    const m = g.getTransform(), box = /Rect|rect/.test(name) ? [a[0], a[1], a[0] + a[2], a[1] + a[3]] : name === 'arc' ? [a[0] - a[2], a[1] - a[2], a[0] + a[2], a[1] + a[2]] : name === 'ellipse' ? [a[0] - a[2], a[1] - a[3], a[0] + a[2], a[1] + a[3]] : [a[a.length - 2], a[a.length - 1], a[a.length - 2], a[a.length - 1]]; if (!box.every(Number.isFinite)) return;
    for (const [x, y] of [[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]]) { const X = m.a * x + m.c * y + m.e, Y = m.b * x + m.d * y + m.f; b.x0 = Math.min(b.x0, X); b.x1 = Math.max(b.x1, X); b.y0 = Math.min(b.y0, Y); b.y1 = Math.max(b.y1, Y); } };
  const beside = (c, d) => { const b = room.get(c.getContext('2d')); if (!b || b.n < 4) return; const w = b.x1 - b.x0, h = b.y1 - b.y0; if (w < 12 || h < 12) return;
    const part = Math.max(0, Math.min(b.x1, c.width) - Math.max(b.x0, 0)) * Math.max(0, Math.min(b.y1, c.height) - Math.max(b.y0, 0)) / (w * h); if (part > .35) return; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 20) n++; if (n > d.length / 4 * .2) return;
    note('beside', `the picture is ${c.width} x ${c.height} dots, but what is painted into it lies at x ${Math.round(b.x0)}..${Math.round(b.x1)}, y ${Math.round(b.y0)}..${Math.round(b.y1)} (its transform counted in): only ${Math.round(100 * part)}% of it is inside`); return true; };
  // trees that stand on black squares: a see-through picture with no ground painted under it (Zelda 20261230)
  const clear = new Map();
  const put = (g, a) => { const s = clear.get(a[0]); if (s.at.size > 400) for (const [k, p] of s.at) if (clock() - p.t > 400) s.at.delete(k); if (s.at.size > 400) return; const m = g.getTransform(), w = a[3] ?? a[0].width, h = a[4] ?? a[0].height, to = (u, v) => { const x = a[1] + u * w, y = a[2] + v * h; return [Math.round(m.a * x + m.c * y + m.e), Math.round(m.b * x + m.d * y + m.f)]; };
    const p = to(0, 0), key = p.join(), old = s.at.get(key); if (old) { old.n++; old.t = clock(); return; } s.lines = s.lines || line(); s.canvas = g.canvas; s.at.set(key, { n: 1, t: clock(), corners: s.q.map(([u, v]) => to(u, v)), round: [to(-.12, .85), to(1.12, .85), to(.5, 1.12)] }); };
  const holes = () => { try { const big = [...clear.values()].map(s => s.canvas).filter(Boolean).sort((a, b) => b.width * b.height - a.width * a.height)[0]; if (!big) return []; const W = big.width, H = big.height, d = big.getContext('2d').getImageData(0, 0, W, H).data, black = ([x, y]) => { if (x < 0 || y < 0 || x >= W || y >= H) return true; const i = (y * W + x) * 4; return d[i + 3] < 30 || d[i] + d[i + 1] + d[i + 2] < 60; };
      let lit = 0; for (let i = 0; i < 40; i++) for (let j = 0; j < 24; j++) if (!black([Math.floor((i + .5) * W / 40), Math.floor((j + .5) * H / 24)])) lit++; if (lit < .7 * 960) return []; const by = new Map();
      for (const s of clear.values()) if (s.canvas === big) for (const [key, p] of s.at) { if (p.n < 3 || clock() - p.t > 400) continue; const g = by.get(s.lines[0]) || by.set(s.lines[0], { all: 0, bad: [], at: s.lines, near: new Map() }).get(s.lines[0]); g.all++; if (p.corners.every(black) && p.round.filter(q => !black(q)).length > 1) g.bad.push(key), p.round.filter(q => !black(q)).forEach(([x, y]) => { const i = (y * W + x) * 4, k = [d[i], d[i + 1], d[i + 2]].map(v => v >> 4).join(); (g.near.get(k) || g.near.set(k, [0, `${d[i]}, ${d[i + 1]}, ${d[i + 2]}`]).get(k))[0]++; }); }
      return [...by.values()].filter(g => g.bad.length > 4).slice(0, 2).map(g => ({ kind: 'hole', what: `${g.bad.length} of the ${g.all} pictures painted by this line stand on a black square, for example at (${g.bad.slice(0, 3).join('), (')}), while the ground right beside them has the color rgb(${[...g.near.values()].sort((a, b) => b[0] - a[0])[0][1]}). That same ground belongs under them, no other floor`, at: g.at, times: 9, count: 2 })); } catch (e) { return []; } };
  // a whole game painted into a canvas that nobody sees: the one drawImage at the end of the frame is missing (Donkey Kong 20261230)
  const paint = new Map(), shown = new WeakSet(), used = c => { if (c && typeof c === 'object') shown.add(c); };
  const painted = c => { let s = paint.get(c); if (!s) { if (paint.size > 600) return; paint.set(c, s = { all: 0, last: 0, now: 0, t: clock(), at: null }); } s.all++; const t = clock(); if (t - s.t > 500) { s.last = t - s.t < 1500 ? s.now : 0; s.now = 0; s.t = t; } if (++s.now === 20 && !s.at) s.at = line(); };
  for (const [K, names] of [[window.CanvasRenderingContext2D, ['createPattern']], [window.OffscreenCanvasRenderingContext2D, ['createPattern']], [window.WebGLRenderingContext, ['texImage2D', 'texSubImage2D']], [window.WebGL2RenderingContext, ['texImage2D', 'texSubImage2D', 'texSubImage3D', 'texImage3D']]]) for (const n of K ? names : []) { const old = K.prototype[n]; K.prototype[n] = function (...a) { a.forEach(used); return old.apply(this, a); }; }
  for (const [K, names] of [[window.CanvasRenderingContext2D, ['getImageData']], [window.OffscreenCanvasRenderingContext2D, ['getImageData']], [window.HTMLCanvasElement, ['toDataURL', 'toBlob', 'captureStream']], [window.OffscreenCanvas, ['transferToImageBitmap', 'convertToBlob']]]) for (const n of K ? names : []) { const old = K.prototype[n]; if (old) K.prototype[n] = function (...a) { used(this.canvas || this); return old.apply(this, a); }; }
  const bitmap = window.createImageBitmap; if (bitmap) window.createImageBitmap = function (...a) { used(a[0]); return bitmap.apply(window, a); };
  const hidden = () => { const seen = [...document.querySelectorAll('canvas')].filter(c => c.getClientRects().length).sort((a, b) => b.width * b.height - a.width * a.height)[0]; if (!seen) return []; const s = paint.get(seen);
    return [...paint].filter(([c, p]) => !c.isConnected && !shown.has(c) && Math.max(p.now, p.last) >= 20 && clock() - p.t < 1000 && c.width * c.height >= .2 * seen.width * seen.height).slice(0, 1).map(([c, p]) => ({ kind: 'hidden', what: `${p.all} strokes so far went into a canvas of ${c.width} x ${c.height} that is not in the page, and no drawImage ever takes it from there. The canvas that the player sees${seen.id ? ' (#' + seen.id + ')' : ''} is ${seen.width} x ${seen.height} and got ${s ? s.all : 0}. At the end of every frame the seen canvas needs one drawImage of the hidden one, stretched over its whole size`, at: p.at || [], times: 1, count: 12 })); };
  // pictures that are painted 0 wide each time: the size was multiplied by a 0 that the caller hands over (checkers 20261230: no piece on the board)
  const sizes = new Map(), nought = (c, a) => { if (a.length < 5) return; const w = a.length > 5 ? a[7] : a[3], h = a.length > 5 ? a[8] : a[4], s = sizes.get(a[0]) || sizes.size < 900 && sizes.set(a[0], { none: 0, some: 0, at: null }).get(a[0]); if (!s) return; if (w === 0 || h === 0) { s.none++; if (!s.at) s.at = { at: line(), w, h, a: [a[a.length > 5 ? 5 : 1], a[a.length > 5 ? 6 : 2]] }; } else s.some++; };
  const none = () => { const by = new Map(); for (const s of sizes.values()) if (s.none > 40 && !s.some) { const g = by.get(s.at.at[0]) || by.set(s.at.at[0], { ...s.at, n: 0, pics: 0 }).get(s.at.at[0]); g.n += s.none; g.pics++; }
    return [...by.values()].slice(0, 2).map(g => ({ kind: 'zero', what: `this drawImage ran ${g.n} times for ${g.pics} different pictures, each time ${g.w} wide and ${g.h} high (first at x ${Math.round(g.a[0])} y ${Math.round(g.a[1])}), so nobody sees them. A factor in that size is 0. Look at the numbers that the caller hands over`, at: g.at, times: 9, count: 6 })); };
  // a canvas in a sum: the letter c was the canvas there and not the column
  for (const K of [window.HTMLCanvasElement, window.CanvasRenderingContext2D, window.HTMLImageElement]) if (K && !K.prototype[Symbol.toPrimitive]) Object.defineProperty(K.prototype, Symbol.toPrimitive, { configurable: true, value(hint) { if (hint !== 'string') for (let i = 0; i < 5; i++) note('mixed', `in a calculation on this line one name holds ${K === window.HTMLCanvasElement ? 'a canvas' : K === window.HTMLImageElement ? 'a picture' : 'a canvas context'} instead of a number, so the result is always the same. Two things have the same or nearly the same name there`); return hint === 'number' ? NaN : '[object ' + K.name + ']'; } });
  for (const K of [window.CanvasRenderingContext2D, window.OffscreenCanvasRenderingContext2D]) if (K) {
    const P = K.prototype;
    for (const [name, from, to] of [['fillRect', 0, 4], ['strokeRect', 0, 4], ['rect', 0, 4], ['arc', 0, 5], ['ellipse', 0, 7], ['moveTo', 0, 2], ['lineTo', 0, 2], ['quadraticCurveTo', 0, 4], ['bezierCurveTo', 0, 6], ['roundRect', 0, 4], ['fillText', 1, 3], ['translate', 0, 2], ['scale', 0, 2], ['drawImage', 1, 9]]) {
      const old = P[name]; if (!old) continue;
      P[name] = function (...a) {
        for (let i = from; i < to && i < a.length; i++) if (typeof a[i] !== 'number' ? !Number.isFinite(Number(a[i])) || a[i] === undefined : !Number.isFinite(a[i])) { note('number', said(name, a)); break; }
        if (from === 0 && to < 8 && name !== 'translate' && name !== 'scale') grown(this, name, a);
        if (name === 'drawImage' && a[0] && typeof a[0].getContext === 'function' && !looked.has(a[0])) {
          const c = a[0]; looked.add(c);
          if (c.width && c.height && (c.width * c.height <= 40000 && pictures < 400 || c.width * c.height <= 400000 && large++ < 80)) try {
            const x = c.getContext('2d'); if (x) { const d = x.getImageData(0, 0, c.width, c.height).data; let any = false; for (let i = 3; i < d.length; i += 4) if (d[i]) { any = true; break; } pictures++; const q = [[.04, .96], [.96, .96]].filter(([u, v]) => d[(Math.floor(v * c.height) * c.width + Math.floor(u * c.width)) * 4 + 3] < 20); if (q.length > 1 && any && c.width < 200 && c.height < 200) clear.set(c, { q, at: new Map(), lines: null }); if (beside(c, d)) {} else if (!any) { empty++; note('empty', c.width + ' x ' + c.height); } }
          } catch (e) {}
        }
        if (name === 'drawImage') { used(a[0]); if (this.canvas.isConnected) nought(this, a); } painted(this.canvas);
        if (name === 'drawImage' && clear.has(a[0]) && a.length < 6 && this.canvas.isConnected) put(this, a);
        return old.apply(this, a);
      };
    }
    for (const name of ['fillStyle', 'strokeStyle']) {
      const d = Object.getOwnPropertyDescriptor(P, name); if (!d) continue;
      Object.defineProperty(P, name, { configurable: true, enumerable: true, get: d.get, set(v) {
        if (typeof v === 'string') { let ok = colours.get(v); if (ok === undefined) { ok = CSS.supports('color', v.trim()); if (colours.size < 5000) colours.set(v, ok); } if (!ok) note('colour', name + ' = ' + show(v)); }
        else if (!(v instanceof CanvasGradient) && !(v instanceof CanvasPattern)) note('colour', name + ' = ' + show(v));
        d.set.call(this, v);
      } });
    }
  }
  // one line in numbers: the player and the thing nearest to him. __tg_ev reads the names of the page, glance.py puts it into update()
  const plain = o => ['x', 'y', 'z', 'vx', 'vy', 'vz', 'w', 'h', 'r', 'onGround', 'grounded', 'state', 'kind', 'type'].filter(k => ['number', 'string', 'boolean'].includes(typeof o[k])).map(k => `${k} ${typeof o[k] === 'number' ? +o[k].toFixed(1) : o[k]}`).join(', ');
  const spot = o => o && typeof o === 'object' && Number.isFinite(o.x) && (Number.isFinite(o.y) || Number.isFinite(o.z)), get = s => { try { return window.__tg_ev(s); } catch (e) {} };
  window.__tg_row = now => { try { if (!window.__tg_ev) return ''; const names = window.__tg_names || [], held = [], seen = new Set(); let me = null, mine = '';
    const visit = (o, path, deep) => { if (!o || typeof o !== 'object' || o instanceof Node || ArrayBuffer.isView(o) || seen.has(o)) return; seen.add(o); if (Array.isArray(o)) { o.slice(0, 60).forEach((e, i) => { if (spot(e)) held.push([`${path}[${i}]`, e]); }); return; }
      if (!me && spot(o) && /(^|\.)(player|hero|mario|ship|me|pl|p|jumpman|knight|plane|car|tank|frog|clown|pilot|cannon)$/i.test(path)) { me = o; mine = path; } if (deep < 2) for (const k of Object.keys(o).slice(0, 60)) visit(o[k], `${path}.${k}`, deep + 1); };
    for (const n of names) visit(get(n), n, 0);
    if (!me) return ''; const away = o => Math.hypot(o.x - me.x, (o.y || 0) - (me.y || 0), (o.z || 0) - (me.z || 0)); let near = held.filter(([, o]) => o !== me && !o.dead).sort((a, b) => away(a[1]) - away(b[1])).filter(([n]) => !/part|spark|star|cloud|deco|float|trail|dust|tile|smoke|tree|bush|hill|plat|ground|floor|rock|pad|wall|coin|ladder/i.test(n)).slice(0, 2);
    return `${mine}: ${plain(me)}` + near.map(([n, o]) => `; near him ${n}: ${plain(o)}`).join(''); } catch (e) { return ''; } };
  // Return the object for property updates, or the original expression result for a scalar counter.
  const hurts = []; window.__tg_hurt = (o, k, name, result = o) => { if (hurts.length < 40) hurts.push({ o, k, name, was: o ? o[k] : 1, t: performance.now(), at: (new Error().stack || '').split('\n').slice(2, 6).map(l => +(l.match(/:(\d+):\d+\)?$/) || [])[1]).filter(Boolean), row: __tg_row(performance.now()) }); return result; };
  window.__tg_hurts = from => { const h = hurts.find(h => h.t >= from && (!h.o || h.k !== 'hp' && h.k !== 'health' || h.o[h.k] <= .9 * h.was)); return h ? { name: h.name, seconds: (h.t - from) / 1000, at: h.at, row: h.row } : null; };
  Object.defineProperty(window, '__quiet', { value: () => ({ pictures, empty, found: [...hidden(), ...none(), ...holes(), ...[...found.values()].sort((a, b) => b.times - a.times).slice(0, 40)] }) });
})();
