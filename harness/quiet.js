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
  for (const K of [window.CanvasRenderingContext2D, window.OffscreenCanvasRenderingContext2D]) if (K) {
    const P = K.prototype;
    for (const [name, from, to] of [['fillRect', 0, 4], ['strokeRect', 0, 4], ['rect', 0, 4], ['arc', 0, 5], ['ellipse', 0, 7], ['moveTo', 0, 2], ['lineTo', 0, 2], ['quadraticCurveTo', 0, 4], ['bezierCurveTo', 0, 6], ['roundRect', 0, 4], ['fillText', 1, 3], ['translate', 0, 2], ['scale', 0, 2], ['drawImage', 1, 9]]) {
      const old = P[name]; if (!old) continue;
      P[name] = function (...a) {
        for (let i = from; i < to && i < a.length; i++) if (typeof a[i] !== 'number' ? !Number.isFinite(Number(a[i])) || a[i] === undefined : !Number.isFinite(a[i])) { note('number', said(name, a)); break; }
        if (name === 'drawImage' && a[0] && typeof a[0].getContext === 'function' && !looked.has(a[0])) {
          const c = a[0]; looked.add(c);
          if (c.width && c.height && c.width * c.height <= 40000 && pictures < 400) try {
            const x = c.getContext('2d'); if (x) { const d = x.getImageData(0, 0, c.width, c.height).data; let any = false; for (let i = 3; i < d.length; i += 4) if (d[i]) { any = true; break; } pictures++; if (!any) { empty++; note('empty', c.width + ' x ' + c.height); } }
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
  Object.defineProperty(window, '__quiet', { value: () => ({ pictures, empty, found: [...found.values()].sort((a, b) => b.times - a.times).slice(0, 40) }) });
})();
