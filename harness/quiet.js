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
            const x = c.getContext('2d'); if (x) { const d = x.getImageData(0, 0, c.width, c.height).data; let any = false; for (let i = 3; i < d.length; i += 4) if (d[i]) { any = true; break; } pictures++; if (beside(c, d)) {} else if (!any) { empty++; note('empty', c.width + ' x ' + c.height); } }
          } catch (e) {}
        }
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
  // who hurts the player, and when: glance.py puts this in front of each place where lives or health go down
  const hurts = []; window.__tg_hurt = (o, k, name) => { if (hurts.length < 40) hurts.push({ o, k, name, was: o ? o[k] : 1, t: performance.now(), at: (new Error().stack || '').split('\n').slice(2, 6).map(l => +(l.match(/:(\d+):\d+\)?$/) || [])[1]).filter(Boolean), row: __tg_row(performance.now()) }); return o; };
  window.__tg_hurts = from => { const h = hurts.find(h => h.t >= from && (!h.o || h.k !== 'hp' && h.k !== 'health' || h.o[h.k] <= .9 * h.was)); return h ? { name: h.name, seconds: (h.t - from) / 1000, at: h.at, row: h.row } : null; };
  Object.defineProperty(window, '__quiet', { value: () => ({ pictures, empty, found: [...found.values()].sort((a, b) => b.times - a.times).slice(0, 40) }) });
})();
