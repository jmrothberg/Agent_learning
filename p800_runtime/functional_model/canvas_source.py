"""Select native Canvas drawing paths for KU5P game scripts."""

import re

from .compiler import _TOKEN

# Matches the ordinary canvas acquisition used by board programs. A lookahead
# on tokens keeps literal strings and comments out of the source rewrites.
def lower_stroke_rect(source):
    if "strokeRect" not in source:
        return source
    tokens = [m for m in _TOKEN.finditer(source) if m.lastgroup not in ("WS", "LINE_COMMENT", "BLOCK_COMMENT")]
    words = [m.group() for m in tokens]
    contexts = set()
    for i, word in enumerate(words):
        if word != "getContext" or words[i+1:i+3] not in (["(", "'2d'"], ["(", '"2d"']):
            continue
        j = i - 1
        while j >= 0 and words[j] not in (";", "{", "}", "="):
            j -= 1
        if j > 0 and words[j] == "=" and tokens[j-1].lastgroup == "ID":
            contexts.add(words[j-1])
    edits = [(tokens[i].start(), tokens[i+3].end(), "_ku_strokeRect(" + name + ",")
             for i, name in enumerate(words) if name in contexts and words[i+1:i+4] == [".", "strokeRect", "("]
             and (i == 0 or words[i-1] != ".")]
    if not edits:
        return source
    for start, end, replacement in reversed(edits):
        source = source[:start] + replacement + source[end:]
    return STROKE_RECT + source


STROKE_RECT = """
function _ku_strokeRect(c,x,y,w,h) {
    if (!isFinite(x) || !isFinite(y) || !isFinite(w) || !isFinite(h) || (w===0 && h===0)) return;
    var width=c.lineWidth;
    if (!(width>0) || !isFinite(width)) width=1;
    if (w<0) {x+=w;w=-w;}
    if (h<0) {y+=h;h=-h;}
    var fill=c.fillStyle, stroke=c.strokeStyle;
    c.fillStyle=stroke===undefined ? 0 : stroke;
    var lo=Math.floor(width/2), hi=width-lo;
    if (w===0 || h===0) {
        if (w===0) c.fillRect(x-lo,y,width,h);
        else c.fillRect(x,y-lo,w,width);
    } else if(w<=width || h<=width) {
        c.fillRect(x-lo,y-lo,w+width,h+width);
    } else {
        c.fillRect(x-lo,y-lo,w+width,width);
        c.fillRect(x-lo,y+h-lo,w+width,width);
        c.fillRect(x-lo,y+hi,width,h-width);
        c.fillRect(x+w-lo,y+hi,width,h-width);
    }
    c.fillStyle=fill===undefined ? 0 : fill;
}
"""

CANVAS_CALLS = {
    "setTransform": "matrix", "transform": "transform", "resetTransform": "resetMatrix",
    "translate": "translate", "scale": "scale", "rotate": "rotate", "save": "save", "restore": "restore",
    "fillRect": "fillRect", "strokeRect": "strokeBox", "clearRect": "clearRect",
    "beginPath": "begin", "moveTo": "move", "lineTo": "line", "closePath": "close",
    "rect": "pathRect", "arc": "arc", "arcTo": "arcTo", "ellipse": "ellipse", "quadraticCurveTo": "quad",
    "bezierCurveTo": "bezier", "stroke": "stroke", "fill": "fill", "drawImage": "image",
    "fillText": "textPaint", "createLinearGradient": "gradient", "createRadialGradient": "radial",
}


def _rgb_assignment(expression):
    """Lower direct rgb() concatenation without interning partial CSS strings."""
    import esprima
    try:
        node = esprima.parseScript(expression, range=True).body[0].expression
    except (esprima.Error, RecursionError):
        return None
    parts = []
    while node.type == "BinaryExpression" and node.operator == "+":
        parts.append(node.right)
        node = node.left
    if node.type != "Literal" or not isinstance(node.value, str):
        return None
    pattern, values = node.value, []
    for part in reversed(parts):
        if part.type == "Literal" and isinstance(part.value, str):
            pattern += part.value
        else:
            pattern += "@"
            values.append("(" + expression[part.range[0]:part.range[1]] + ")")
    match = re.fullmatch(r"rgb\(\s*(@|[0-9]+)\s*,\s*(@|[0-9]+)\s*,\s*(@|[0-9]+)\s*\)", pattern)
    helper = "_ku_rgb"
    if not match:
        number = r"(@|[+-]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+))"
        fields = r"\s*,\s*".join((number, number + "%", number + "%"))
        alpha = pattern.startswith("hsla(")
        if alpha:
            fields += r"\s*,\s*" + number
        match = re.fullmatch(("hsla" if alpha else "hsl") + r"\(\s*" + fields + r"\s*\)", pattern)
        helper = "_ku_hsl"
    if not match or pattern.count("@") != len(values):
        return None
    args = [values.pop(0) if v == "@" else v for v in match.groups()]
    if helper == "_ku_hsl" and len(args) == 3:
        args.append("1")
    return helper + "(" + ",".join(args) + ")"



_PATH_BUILDERS = {"beginPath", "moveTo", "lineTo", "closePath", "rect", "arc", "arcTo",
                  "ellipse", "quadraticCurveTo", "bezierCurveTo"}


def _palette_colors(source, contexts):
    """Pack computed RGB entries only for tables read exclusively as canvas ink."""
    import esprima
    if not re.search(r"""\]\s*=\s*["']rgb\(""", source):
        return []
    try:
        tree = esprima.parseScript(source, range=True)
    except (esprima.Error, RecursionError):
        return []
    parents, refs = {}, {}
    pending = [tree]
    while pending:
        node = pending.pop()
        if node.type == "Identifier":
            refs.setdefault(node.name, []).append(node)
        for item in vars(node).values():
            for child in item if isinstance(item, list) else (item,):
                if isinstance(child, esprima.nodes.Node):
                    parents[id(child)] = node
                    pending.append(child)
    edits = []
    def empty_table(node):
        return (node is not None and
                (node.type == "ArrayExpression" and not node.elements
                 or node.type == "ObjectExpression" and not node.properties))

    for uses in refs.values():
        writes, declarations, reads = [], 0, 0
        for node in uses:
            parent = parents[id(node)]
            if parent.type == "VariableDeclarator" and parent.id is node:
                if not empty_table(parent.init):
                    break
                declarations += 1
                continue
            while parent.type == "MemberExpression" and parent.object is node and parent.computed:
                node = parent
                parent = parents[id(node)]
            if node.type != "MemberExpression" or parent.type != "AssignmentExpression" or parent.operator != "=":
                break
            if parents[id(parent)].type != "ExpressionStatement":
                break
            dst = parent.left
            if dst is node:
                if empty_table(parent.right):
                    continue
                start, stop = parent.right.range
                packed = _rgb_assignment(source[start:stop])
                if not packed or not packed.startswith("_ku_rgb("):
                    break
                writes.append((start, stop, packed))
            elif (dst.type == "MemberExpression" and not dst.computed
                  and dst.object.type == "Identifier" and dst.object.name in contexts
                  and dst.property.name in ("fillStyle", "strokeStyle")):
                reads += 1
            else:
                break
        else:
            if declarations == 1 and reads:
                edits.extend(writes)
    return edits


def _context_parameters(source, contexts, *, paths_only=False):
    """Find arguments passed a named drawing context at every direct call."""
    import esprima
    try:
        tree = esprima.parseScript(source, range=True)
    except (esprima.Error, RecursionError):
        return set()
    functions, refs, writes = {}, {}, set()
    pending = [(tree, None, None)]
    while pending:
        node, parent, owner = pending.pop()
        if node.type == "FunctionDeclaration":
            functions.setdefault(node.id.name, []).append(node)
        if node.type == "Identifier":
            refs.setdefault(node.name, []).append((node, parent, owner))
        if node.type in ("AssignmentExpression", "UpdateExpression"):
            target = node.left if node.type == "AssignmentExpression" else node.argument
            if target.type == "Identifier":
                writes.add((id(owner), target.name))
        if node.type in ("FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"):
            owner = node
        for item in vars(node).values():
            for child in item if isinstance(item,list) else (item,):
                if isinstance(child,esprima.nodes.Node):
                    pending.append((child,node,owner))
    known = set()
    while True:
        before = len(known)
        for name, declarations in functions.items():
            if len(declarations) != 1:
                continue
            fn = declarations[0]
            uses = [(n,p,caller) for n,p,caller in refs[name] if n is not fn.id]
            if not uses or any(p.type != "CallExpression" or p.callee is not n for n,p,_ in uses):
                continue
            for i, param in enumerate(fn.params):
                if param.type != "Identifier" or (id(fn), param.name) in writes:
                    continue
                # In a multi-surface program an intermediate helper may still
                # paint through a native context. Keep its whole path native.
                if all(i < len(call.arguments) and call.arguments[i].type == "Identifier"
                       and (call.arguments[i].name in contexts or
                            (not paths_only and (id(caller), call.arguments[i].name) in known))
                       for _,call,caller in uses):
                    known.add((id(fn),param.name))
        if len(known) == before:
            break
    positions = set()
    members = {}
    for name, uses in refs.items():
        for node, parent, owner in uses:
            key = (id(owner), name)
            if key in known and parent.type == "MemberExpression" and parent.object is node:
                method = None if parent.computed else parent.property.name
                members.setdefault(key, []).append((method, node.range[0]))
    for uses in members.values():
        if paths_only:
            methods = {method for method, _ in uses}
            if "beginPath" not in methods or not methods <= _PATH_BUILDERS:
                continue
        positions.update(pos for _, pos in uses)
    return positions


def _sheet_copies(source):
    """Recognize a fresh scratch surface whose only paint is one full-size crop."""
    if 'createElement' not in source or 'drawImage' not in source:
        return {}
    import esprima
    from .game_layout import walk
    try:
        nodes = list(walk(esprima.parseScript(source, range=True)))
    except (RecursionError, esprima.Error):
        return {}

    def declaration(stmt):
        if stmt.type == 'VariableDeclaration' and len(stmt.declarations) == 1:
            d = stmt.declarations[0]
            if d.init and d.init.type == 'CallExpression' and d.id.type == 'Identifier':
                return d.id.name, d.init
        return None, None

    factories = set()
    for f, _, _ in nodes:
        if f.type != 'FunctionDeclaration' or len(f.body.body) != 4 or len(f.params) != 2:
            continue
        make, width, height, ret = f.body.body
        name, call = declaration(make)
        if (call and call.callee.type == 'MemberExpression' and call.callee.object.name == 'document'
                and call.callee.property.name == 'createElement' and call.arguments and call.arguments[0].value == 'canvas'
                and ret.type == 'ReturnStatement' and ret.argument and ret.argument.name == name
                and all(s.type == 'ExpressionStatement' and s.expression.type == 'AssignmentExpression'
                        and s.expression.operator == '=' and s.expression.left.type == 'MemberExpression'
                        and s.expression.left.object.name == name and s.expression.left.property.name == prop
                        and s.expression.right.name == param.name
                        for s, prop, param in zip((width,height), ('width','height'), f.params))):
            factories.add(f.id.name)
    copies = {}
    for block, _, _ in nodes:
        if block.type != 'BlockStatement' or not factories:
            continue
        for i, stmt in enumerate(block.body[:-2]):
            surface, alloc = declaration(stmt)
            if not alloc or alloc.callee.name not in factories:
                continue
            ctx, get = declaration(block.body[i+1])
            draw = block.body[i+2].expression
            if (not get or get.callee.type != 'MemberExpression' or get.callee.object.name != surface
                    or get.callee.property.name != 'getContext' or not draw or draw.type != 'CallExpression'
                    or draw.callee.type != 'MemberExpression' or draw.callee.object.name != ctx
                    or draw.callee.property.name != 'drawImage' or len(draw.arguments) != 9):
                continue
            if any(m.type == 'MemberExpression' and m.object.name in (surface,ctx)
                   for later in block.body[i+3:] for m,_,_ in walk(later)):
                continue
            copies[draw.range[0]] = surface
    return copies


def extended_canvas(source, *, explicit=False, linked=False, sprites=()):
    """Select the extended renderer only for clients that request its operations."""
    from pathlib import Path
    import json
    from .canvas_engine import CSS_NAMED
    from .font8 import glyph
    from .modern_source import helper_declarations, reachable_helpers

    from .game_source import game_input
    source = game_input(source, linked)
    triggers = ("rotate", "scale", "ellipse", "arcTo", "createLinearGradient", "createRadialGradient", "globalCompositeOperation", "transform", "resetTransform")
    # The basic palette drops CSS alpha. This can hide foreground text when
    # a translucent highlight uses the same hue as its label.
    rich_color = bool(re.search(r"""["'](?:hsla?|rgba)\(""", source))
    if not explicit and not rich_color and not any(name in source for name in (*triggers, "setTransform", "save", "globalAlpha")):
        return source
    tokens = [m for m in _TOKEN.finditer(source) if m.lastgroup not in ("WS","LINE_COMMENT","BLOCK_COMMENT")]
    words = [m.group() for m in tokens]
    contexts = set()
    for i, word in enumerate(words):
        if word == "getContext" and words[i+1:i+3] in (["(", "'2d'"], ["(", '"2d"']):
            j = i - 1
            while j >= 0 and words[j] not in (";", "{", "}", "="):
                j -= 1
            if j > 0 and words[j] == "=" and tokens[j-1].lastgroup == "ID":
                contexts.add(words[j-1])
    single_surface = len(contexts) == 1
    # Accept a single-assignment alias of the screen's drawing context.
    # A parameter or reassigned name can designate a different surface.
    for i in range(1, len(words)-3):
        if (words[i-1] in ("var", "let", "const") and words[i+1] == "="
                and words[i+2] in contexts and words[i+3] in (";", ",")
                and not re.search(r"function\s*[\w$]*\s*\([^)]*\b" + re.escape(words[i]) + r"\b", source)
                and sum(1 for j in range(len(words)-1) if words[j:j+2] == [words[i], "="]) == 1):
            contexts.add(words[i])
    indirect = set()
    # A helper and its caller must draw on the same path and transform state.
    # Geometry is local to each context. A path-only helper can build the
    # caller's path on several surfaces without redirecting offscreen paint.
    members = (CANVAS_CALLS.keys() | {"globalAlpha", "globalCompositeOperation", "font"}
               if single_surface else {"createLinearGradient", "createRadialGradient"})
    if any(words[i+1] == "." and words[i+2] in members and name not in contexts
           for i, name in enumerate(words[:-2])):
        indirect = _context_parameters(source, contexts)
    elif not single_surface and any(words[i+1:i+3] == [".", "beginPath"] and name not in contexts
                                    for i, name in enumerate(words[:-2])):
        indirect = _context_parameters(source, contexts, paths_only=True)
    if not explicit and not rich_color:
        depths = {}
        for i in range(len(words)-3):
            ctx = words[i]
            if (ctx not in contexts and tokens[i].start() not in indirect) or words[i+1] != ".":
                continue
            if words[i+2] == "globalCompositeOperation" or not linked and words[i+2] == "globalAlpha":
                break
            if words[i+3] != "(":
                continue
            method = words[i+2]
            if method in triggers:
                break
            if method == "save":
                depths[ctx] = depths.get(ctx, 0) + 1
                if depths[ctx] > 1:
                    break
            if method == "restore":
                depths[ctx] = max(0, depths.get(ctx, 0) - 1)
            if method == "setTransform":
                args, current, nesting = [], [], 0
                for word in words[i+4:]:
                    if word == ")" and not nesting:
                        args.append(current)
                        break
                    if word == "," and not nesting:
                        args.append(current)
                        current = []
                        continue
                    current.append(word)
                    nesting += int(word in ("(", "[", "{")) - int(word in (")", "]", "}"))
                if len(args) != 6 or args[1] != ["0"] or args[2] != ["0"]:
                    break
        else:
            return source
    # Keep CSS strings observable when the script reads a style back.
    styles = {"fillStyle", "strokeStyle"}
    readable = {v.strip("'\"") for i, v in enumerate(words)
                if v.strip("'\"") in styles and words[i+1:i+2] != ["="]}
    edits = [] if readable else _palette_colors(source, contexts)
    rgb = bool(edits)
    copies = _sheet_copies(source) if not single_surface else {}
    for i, name in enumerate(words):
        if (name not in contexts and tokens[i].start() not in indirect) or words[i+1:i+2]!=["."] or (i and words[i-1]=="."):
            continue
        method = words[i+2]
        if method in CANVAS_CALLS and words[i+3:i+4]==["("]:
            comma = "" if words[i+4:i+5]==[")"] else ","
            helper = CANVAS_CALLS[method]
            if method == 'drawImage' and copies:
                surface = copies.get(tokens[i].start())
                helper = 'stageSheet' if surface else 'sheetImage'
                if surface:
                    name += ',' + surface
            edits.append((tokens[i].start(), tokens[i+3].end(), f"_ku_{helper}({name}{comma}"))
        elif (method in styles and method not in readable and i+4 < len(words) and words[i+3:i+4] == ["="]
              and words[i+4][1:].startswith(("rgb(", "hsl(", "hsla(")) and (not i or words[i-1] in (";", "{", "}"))):
            end = next((j for j in range(i+5, len(words)) if words[j] == ";"), None)
            if end is not None and not any(w in contexts for w in words[i+4:end]):
                start, stop = tokens[i+4].start(), tokens[end].start()
                packed = _rgb_assignment(source[start:stop])
                if packed:
                    edits.append((start, stop, packed))
                    rgb = True
        elif method in ("globalAlpha","globalCompositeOperation","font"):
            setter,field = {"globalAlpha": ("alpha","opacity"), "font": ("font","fontSpec"),
                            "globalCompositeOperation": ("composite","composite")}[method]
            if words[i+3:i+4]==["="]:
                end=i+4; depth=0
                while end<len(words):
                    w=words[end]
                    if not depth and w in (";",",",")","]","}"):
                        break
                    if w in ("(","[","{"): depth+=1
                    if w in (")","]","}"): depth-=1
                    end+=1
                edits.append((tokens[i].start(), tokens[i+3].end(), f"_ku_{setter}({name},"))
                edits.append((tokens[end-1].end(), tokens[end-1].end(), ")"))
            else:
                edits.append((tokens[i].start(),tokens[i+2].end(),f"_ku_canvas({name}).{field}"))
    for start,end,value in sorted(edits,reverse=True):
        source=source[:start]+value+source[end:]
    _, library=helper_declarations(Path(__file__).with_name("media_canvas.js").read_text())
    view = ("if(_tbSRole===8 && _tbSViewport===2)return [1.25,tbGameScaleY,0,22];"
            "if(_tbSRole===8 && _tbSViewport)return [1,1,80,60];"
            "return [1,1,_tbPortRect[4]||0,_tbPortRect[5]||0];") if linked else "return [1,1,0,0];"
    library["_ku_view"]="function _ku_view(){"+view+"}\n"
    # A game's native coordinates include the menu even with the unscaled viewport.
    min_y = "(_tbSRole===8?22:0)" if linked else "0"
    library = {name: body.replace("_ku_minY()", min_y) for name, body in library.items()}
    colors = "".join(f'if(s==={json.dumps(k)})return {4278190080+(r<<16)+(g<<8)+b};'
                     for k,(r,g,b) in CSS_NAMED.items())
    # Keep the runtime conversion out of programs whose HSL assignments
    # were all lowered to numeric colors above.
    if rich_color and re.search(r"""["']hsla?\(""", source):
        colors = 'if(s.slice(0,3)==="hsl")return _ku_hslString(s);' + colors
    library["_ku_namedColor"]="function _ku_namedColor(s){"+colors+"return 4278190080;}\n"
    offset=768; rows=[]
    for i,(w,h,_) in enumerate(sprites or []):
        offset+=(offset&1)
        rows.append(f"if(i==={i})return [{w},{h},{offset}];")
        offset+=w*h
    library["_ku_sheet"]="function _ku_sheet(i){"+''.join(rows)+"return null;}\n"
    if "_ku_textPaint(" in source:
        # Four glyphs per string. Five offsets index printable (position,
        # width) pairs. Decode once at compile time, never per frame.
        chunks = []
        for base in range(32, 128, 4):
            offsets, runs = [0], []
            for code in range(base, base + 4):
                for row, bits in enumerate(glyph(chr(code)) if code < 127 else [255]*8):
                    col = 0
                    while col < 8:
                        if not bits & (128 >> col):
                            col += 1
                            continue
                        start = col
                        while col < 8 and bits & (128 >> col):
                            col += 1
                        runs.extend((row*8+start, col-start))
                offsets.append(len(runs)//2)
            assert max(offsets) <= 78
            chunks.append(json.dumps("".join(chr(48+n) for n in offsets+runs)))
        library["_ku_fontRuns"] = "function _ku_fontRuns(){return [" + ",".join(chunks) + "];}\n"
    if rgb:
        library["_ku_paint"] = library["_ku_paint"].replace("_ku_rgba(style)", "_ku_solidColor(style)")
    if "_ku_radial(" not in source:
        library["_ku_span"] = library["_ku_span"].replace(
            "    if(p.mode===27 && p.g.radial){_ku_radialSpan(p.g,y,x,end);return;}\n", "")
    reached=reachable_helpers(source, library)
    return "".join(v for k,v in library.items() if k in reached)+source
