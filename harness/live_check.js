// Looks at a page while the model is still writing it. Reads one JSON line per message on stdin:
//   {"keep": bytes of the page that stand, "text": what follows, one character per byte, "end": true at the end of the answer}
//   {"mute": true}   say nothing more about the script that is open now
// and answers each with {"safe": n, "bad": {"cut": n, "msg": "...", "line": n} or absent}.
// safe: everything before byte n may be shown. cut: the byte where the wrong piece begins.
// Looks only at pages in <html_file>, not at prose, thoughts or patches.
// Only faults that no continuation can cure are reported, and only inside <script> with JavaScript in it.
// acorn finds them; Node's own V8, the engine of the browser, has to agree.
'use strict';
const vm = require('node:vm');
const acorn = require(process.argv[2]);
const Parser = acorn.Parser.extend(P => class extends P {
  raise(pos, message) { const e = new SyntaxError(message); e.pos = pos; e.reached = this.pos; e.token = this.start; e.word = !!(this.type.keyword || this.type === acorn.tokTypes.name); throw e; }
  raiseRecoverable(pos, message) { this.raise(pos, message); }       // a name declared twice, and the like
});
const RAW = /^(script|style|textarea|title|iframe|xmp|noembed|noframes|noscript)$/;
const FIXED = ['window', 'document', 'location', 'top'];           // a page cannot declare these with let, const or class
let text = '', at = 0, open = null, names = null, page = -1;       // at: read as HTML up to here; open: the element whose raw text we are in; page: where the page in <html_file> begins

function restart() { text = ''; at = 0; open = null; page = -1; names = { let: new Set(), var: new Set(FIXED) }; }
restart();

function tag(from) {                                               // the tag that begins at from, or null if it is not finished
  const re = /[^\s"'>/=]*(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'>]+))|[^\s"'>/=]+|[\s/]+|["'=]|>/y, out = { name: '', at: {} };
  const m = /^<\/?([a-zA-Z][^\s/>]*)/.exec(text.slice(from, from + 40));
  out.name = m[1].toLowerCase(); re.lastIndex = from + m[0].length;
  for (let x; (x = re.exec(text));) {
    if (x[0] === '>') { out.end = re.lastIndex; return out; }
    const a = /^([^\s=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|(.*)))?$/s.exec(x[0]);
    if (a) out.at[a[1].toLowerCase()] = a[2] ?? a[3] ?? a[4] ?? '';
  }
  return null;
}

function kind(at) {                                                // of a <script>, or '' if there is nothing to check in it
  const t = (at.type || '').trim().toLowerCase();
  if ('src' in at) return '';
  return t === 'module' ? 'module' : /^(|(text|application)\/(java|ecma)script)$/.test(t) ? 'script' : '';
}

function html() {                                                  // reads on as a browser would; stops inside an open script
  for (;;) {
    if (open) {
      const re = new RegExp('</' + open.name + '(?=[\\s/>])', 'ig'); re.lastIndex = Math.max(open.from, at - 12);
      const m = re.exec(text);
      if (!m) { at = text.length; return; }
      open.to = m.index;
      if (open.kind && !open.mute && !open.done) return;           // look() comes first, then done
      at = m.index; const t = tag(at);
      if (!t) return;
      at = t.end; open = null; continue;
    }
    if (page < 0) {
      const m = /<html_file[^>]*>\s*(?=<(?:!doctype|html|head|body)\b)/i.exec(text.slice(at));
      if (!m) { at = Math.max(at, text.length - 80); return; }     // the tag may be half there
      at += m.index + m[0].length; page = at;
    }
    const i = text.indexOf('<', at);
    if (i < 0) { at = text.length; return; }
    if (text.startsWith('<!--', i)) { const e = text.indexOf('-->', i + 4); if (e < 0) { at = i; return; } at = e + 3; continue; }
    if (!/^<\/?[a-zA-Z]/.test(text.slice(i, i + 3))) { if (text.length - i < 4) { at = i; return; } at = i + 1; continue; }
    const t = tag(i);
    if (!t) { at = i; return; }
    at = t.end;
    if (t.name === 'html_file') { page = -1; continue; }
    if (text[i + 1] !== '/' && RAW.test(t.name)) open = { name: t.name, from: at, good: 0, kind: t.name === 'script' ? kind(t.at) : '' };
  }
}

const plain = s => s.replace(/[\x80-\xff]/g, '\xaa');              // a letter for every byte beyond ASCII: same length, valid in names
const real = s => Buffer.from(s, 'latin1').toString('utf8');

function v8agrees(src, module, whole) {
  try { if (module) new vm.SourceTextModule(real(src)); else new vm.Script(real(src)); return false; }
  catch (e) { return e instanceof SyntaxError && (whole || !/end of input/.test(e.message)); }
}

function look(src, k, whole) {                                     // -> null, or the fault with its place in src
  const head = k === 'script' ? `let ${[...names.let].join()};var ${[...names.var].join()};`.replace('let ;', '') : '', n = head.length;
  let e;
  try { const tree = Parser.parse(head + plain(src), { ecmaVersion: 'latest', sourceType: k }); return whole && k === 'script' ? (learn(tree), null) : null; }
  catch (x) { if (typeof x.reached !== 'number') return null; e = x; }
  const pos = e.pos - n, reached = e.reached - n, last = src.length;
  if (!whole) {
    if (reached >= last || /Unterminated (comment|template)/.test(e.message)) return null;     // the rest may still come
    if (e.word && !src.slice(reached).trim()) return null;         // the next word may still change what this one is
  }
  const again = /^Identifier '(.*)' has already been declared/.exec(e.message);
  if (again && again[1].includes('\xaa')) return null;
  const outside = again && (names.let.has(again[1]) || names.var.has(again[1]));
  // V8 tells of a name declared twice only once the block is closed, and of other scripts nothing here
  if (!(again && !whole) && !outside && !v8agrees(src, k === 'module', whole)) return null;
  let cut = pos;
  if (whole && (reached >= last || /Unterminated (comment|template)/.test(e.message))) cut = last;   // it was closed too early
  else if (/^Unterminated/.test(e.message)) cut = reached;                                            // at the end of the line
  else if (/rvalue|left-hand/.test(e.message)) cut = e.token - n;                                     // the "=", not what stands before it
  if (src.startsWith('</', cut)) cut += 2;                                                           // "</body>" where "</script>" is meant
  return { cut, msg: e.message, line: text.slice(page, open.from + pos).split('\n').length };
}

function learn(tree) {                                             // what this script leaves behind for the next ones
  for (const s of tree.body) {
    if (s.start < 0) continue;
    const add = (set, p) => { if (!p) return; if (p.type === 'Identifier') set.add(p.name); else if (p.type === 'ObjectPattern') p.properties.forEach(q => add(set, q.value || q.argument)); else if (p.type === 'ArrayPattern') p.elements.forEach(q => add(set, q)); else add(set, p.left || p.argument); };
    if (s.type === 'VariableDeclaration') s.declarations.forEach(d => add(s.kind === 'var' ? names.var : names.let, d.id));
    else if (s.type === 'ClassDeclaration') names.let.add(s.id.name);
    else if (s.type === 'FunctionDeclaration') names.var.add(s.id.name);
  }
  for (const x of names.let) names.var.delete(x);
}

function feed(m) {
  if (m.mute) { if (open) open.mute = true; }
  else {
    if (m.keep < text.length) {                                    // some of it was taken back
      const s = text.slice(0, m.keep);
      if (open && m.keep >= open.from) { text = s; at = m.keep; open.to = undefined; open.done = false; if (open.from + open.good > m.keep) open.good = 0; }
      else { const was = open; restart(); text = s; html(); if (was && was.mute && open && open.from === was.from) open.mute = true; }
    }
    text += m.text;
  }
  for (;;) {
    html();
    if (!open || !open.kind || open.mute) return { safe: text.length };
    const closed = open.to !== undefined, end = closed ? open.to : m.end ? text.length : text.lastIndexOf('\n') + 1;
    const src = text.slice(open.from, Math.max(open.from, end));
    if (/<!--/.test(src)) { open.mute = true; continue; }          // old comment signs have rules of their own
    if (closed || src.length > open.good) {
      const bad = look(src, open.kind, closed);
      if (bad) { bad.cut += open.from; return { safe: open.from + open.good, bad }; }
      open.good = src.length;
    }
    if (!closed) return { safe: m.end ? text.length : open.from + open.good };
    open.done = true;
  }
}

let rest = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', d => {
  rest += d;
  for (let i; (i = rest.indexOf('\n')) >= 0;) {
    const line = rest.slice(0, i); rest = rest.slice(i + 1);
    let m = JSON.parse(line), r;
    if (m.new) restart();
    try { r = feed({ keep: text.length, text: '', ...m }); } catch (e) { r = { safe: text.length, lost: String(e && e.stack).slice(0, 300) }; }
    process.stdout.write(JSON.stringify(r) + '\n');
  }
});
process.stdin.on('end', () => process.exit(0));
