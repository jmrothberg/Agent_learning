"""Lower game conveniences before injecting the ordinary VM's runtime libraries."""
import json
from pathlib import Path
import re

from .modern_source import PACKED, helper_declarations, reachable_helpers

CONSTRUCTOR = re.compile(r"\bnew\s+(?:" + "|".join(PACKED) + r")\b")


def split_lookup_tables(source):
    """Page large, non-escaping lookup tables without changing the input file.

    Only top-level empty records populated by named assignments qualify.
    A computed write, alias, method call or shadowed name keeps ordinary
    semantics and the normal object capacity diagnostic.
    """
    from collections import Counter
    candidates = Counter(re.findall(r"\b([a-zA-Z_$][\w$]*)\s*\.\s*[\w$]+\s*=(?!=)", source))
    if not any(n > 32 for n in candidates.values()):
        return source
    import esprima
    try:
        body = esprima.parseScript(source, range=True).toDict()["body"]
    except (esprima.Error, RecursionError):
        return source

    def walk(node, parent=None, grand=None):
        if isinstance(node, list):
            for child in node:
                yield from walk(child, parent, grand)
        elif isinstance(node, dict):
            if node.get("type") == "Identifier":
                yield node, parent, grand
            for key, child in node.items():
                if key not in ("range", "loc"):
                    yield from walk(child, node, parent)

    for statement in body:
        if statement["type"] != "VariableDeclaration":
            continue
        for decl in statement["declarations"]:
            name = decl["id"].get("name")
            init = decl.get("init") or {}
            if candidates[name] <= 32 or init.get("type") != "ObjectExpression" or init["properties"]:
                continue
            prefix = "_ku_table_" + name + "_"
            if prefix in source:
                continue
            members = []
            pages = {}
            for ident, member, owner in walk(body):
                if ident["name"] != name or ident is decl["id"]:
                    continue
                if member["type"] != "MemberExpression" or member["object"] is not ident:
                    break
                if owner.get("callee") is member or owner["type"] in ("UpdateExpression", "UnaryExpression"):
                    break
                if owner.get("left") is member:
                    if member["computed"] or owner.get("operator") != "=":
                        break
                    key = member["property"]["name"]
                    pages.setdefault(key, len(pages) // 32)
                members.append(member)
            else:
                if len(pages) <= 32:
                    continue
                shards = [name] + [prefix + str(i) for i in range(1, max(pages.values()) + 1)]
                lookup = prefix + "read"
                edits = []
                for member in members:
                    start, end = member["range"]
                    if member["computed"]:
                        # Evaluate the key exactly once, even for a nested expression.
                        a, b = member["property"]["range"]
                        edits.extend([(start, a, lookup + "("), (b, end, ")")])
                    else:
                        key = member["property"]["name"]
                        edits.append((start, member["object"]["range"][1], shards[pages.get(key, 0)]))
                pos = decl["range"][1]
                edits.append((pos, pos, "".join("," + shard + "={}" for shard in shards[1:])))
                for a, b, replacement in sorted(edits, reverse=True):
                    source = source[:a] + replacement + source[b:]
                reads = "".join("v=" + shard + "[k];if(v!==undefined)return v;" for shard in shards[:-1])
                helper = "function " + lookup + "(k){var v;" + reads + "return " + shards[-1] + "[k];}"
                return split_lookup_tables(source + "\n" + helper)
    return source


def lower_game_source(source):
    """Preserve ordinary scopes and callbacks, including indices reached through aliases."""
    from .game_layout import layout
    from .ordinary_calls import lower_record_calls
    source = layout(split_lookup_tables(lower_record_calls(source)))
    # Native hardware TypedArrays (jmr_hheap.sv) handle Uint8..Float64 directly in silicon —
    # no need to rewrite every arr[i] into _ku_fetch/_ku_put or inject KUBUF.JS!
    packed = None
    audio = re.search(r"\bnew\s+Audio\b", source)
    formatting = ".toFixed" in source or ".toLocaleString" in source
    queue = ".push" in source and re.search(r"\[\s*\w+\s*\+\+\s*\]", source)
    images = re.search(r"new\s+Image\b",source) and re.search(r"\.(naturalWidth|naturalHeight|complete)\b",source)
    # Only enable stack paging for an explicit capacity guard, not unrelated
    # constants such as a screen width or a palette value.
    capacities = re.findall(r"\b(?:var|const|let)\s+(\w+)\s*=\s*(?:25[6-9]|2[6-9]\d|[3-9]\d{2}|\d{4,})\b", source)
    large = ".push" in source and ".pop" in source and any(
        re.search(rf"\b{limit}\s*-\s*[\w.]+\.length\b|\.length\s*<\s*{limit}\b", source)
        for limit in capacities)
    grid = re.search(r"\bfor\s*\([^;]*;[^;]*<\s*\w+(?:\s*\*\s*\w+)*\s*;",source)
    if not (grid or large or images or packed or formatting or queue or audio and (".currentTime" in source or ".loop" in source)):
        return source
    import esprima
    from .compiler import CompileError

    try:
        tree = esprima.parseScript(source, loc=True, range=True)
    except esprima.Error as error:
        if grid and not (large or images or packed or formatting or queue or audio):
            return source
        raise CompileError(str(error), error.lineNumber) from error

    # A local append-only queue may outgrow a single native array.
    # Prove all uses in its function before replacing the allocation. Never
    # change the representation of an aliased array or a general collection.
    queues = set()

    def nodes(node, parent=None, owner=None):
        yield node, parent, owner
        for item in vars(node).values():
            for child in item if isinstance(item, list) else [item]:
                if isinstance(child, esprima.nodes.Node):
                    yield from nodes(child, node, parent)

    # Large bounded stacks (including state fields with local aliases). Only
    # page collections whose observable operations are covered by the helpers.
    writes = {id(n.left if n.type == "AssignmentExpression" else n.argument)
              for n, _, _ in nodes(tree) if n.type in ("AssignmentExpression","UpdateExpression")} if images else set()
    stacks = {}
    if large or grid:
        refs = list(nodes(tree))
        from .game_layout import grid_names
        grids = grid_names(refs)
        candidates = {}
        for stmt in tree.body:
            if stmt.type != "VariableDeclaration":
                continue
            for d in stmt.declarations:
                if not d.init or d.id.type != "Identifier":
                    continue
                if d.init.type == "ArrayExpression" and not d.init.elements:
                    candidates[d.id.name] = d.init
                if d.init.type == "ObjectExpression":
                    for prop in d.init.properties:
                        if (prop.type == "Property" and not prop.computed and prop.key.type == "Identifier"
                                and prop.value.type == "ArrayExpression" and not prop.value.elements):
                            candidates[d.id.name+"."+prop.key.name] = prop.value
        def path(n):
            if n.type == "Identifier":
                return n.name
            if n.type == "MemberExpression" and not n.computed and n.object.type == "Identifier":
                return n.object.name+"."+n.property.name
            return None
        for key, init in candidates.items():
            if not large and key not in grids:
                continue
            aliases = {key}
            declarations = set()
            for node, _, _ in refs:
                if node.type == "VariableDeclarator" and node.init and node.id.type == "Identifier":
                    if node.init is init or path(node.init) == key:
                        aliases.add(node.id.name)
                        declarations.update([id(node.id),id(node.init)])
            uses = {}
            for node, member, owner in refs:
                if path(node) not in aliases or id(node) in declarations:
                    continue
                if member.type == "MemberExpression" and member.property is node and not member.computed:
                    continue
                if (key in grids and member.type=="AssignmentExpression" and member.left is node
                        and member.operator=="=" and member.right.type=="ArrayExpression" and not member.right.elements):
                    uses[id(member.right)]="init"
                    continue
                if member.type != "MemberExpression" or member.object is not node:
                    break
                if member.computed:
                    if owner.type == "AssignmentExpression" and owner.left is member:
                        if owner.operator != "=":
                            break
                        uses[id(owner)] = "write"
                    elif owner.type in ("UpdateExpression","UnaryExpression") or owner.callee is member:
                        break
                    else:
                        uses[id(member)] = "read"
                elif member.property.name == "length":
                    if (owner.type == "AssignmentExpression" and owner.left is member) or owner.type == "UpdateExpression":
                        break
                elif (owner.type == "CallExpression" and owner.callee is member
                      and (member.property.name,len(owner.arguments)) in (("push",1),("pop",0))):
                    uses[id(owner)] = member.property.name
                else:
                    break
            else:
                if (large and {"push","pop"} <= set(uses.values())) or (key in grids and ("write" in uses.values() or "push" in uses.values())):
                    stacks[id(init)] = "init"
                    stacks.update(uses)

    if queue:
        for fn, _, _ in nodes(tree):
            if fn.type not in ("FunctionDeclaration", "FunctionExpression"):
                continue
            for statement in fn.body.body:
                if statement.type != "VariableDeclaration":
                    continue
                for decl in statement.declarations:
                    if (decl.id.type != "Identifier" or not decl.init or
                            decl.init.type != "ArrayExpression" or decl.init.elements):
                        continue
                    refs = []
                    push = read = False
                    for ref, member, outer in nodes(fn):
                        if ref.type != "Identifier" or ref.name != decl.id.name or ref is decl.id:
                            continue
                        if member.type != "MemberExpression" or member.object is not ref:
                            break
                        if member.computed:
                            if (member.property.type != "UpdateExpression" or
                                    member.property.operator != "++" or member.property.prefix or
                                    outer.type in ("AssignmentExpression", "UpdateExpression", "CallExpression")):
                                break
                            read = True
                            refs.append(member)
                        elif member.property.name == "push" and outer.type == "CallExpression" and outer.callee is member and len(outer.arguments) == 1:
                            push = True
                            refs.append(outer)
                        elif member.property.name != "length" or outer.type in ("AssignmentExpression", "UpdateExpression"):
                            break
                    else:
                        if push and read:
                            queues.update([id(decl.init), *(id(item) for item in refs)])

    if not stacks and not (packed or formatting or images or queues or audio):
        return source

    def render(node):
        kind = node.type
        start, end = node.range
        action = stacks.get(id(node))
        if action == "init":
            return "{pages:[],length:0}"
        if action == "read":
            return f"_ku_queueRead({render(node.object)},{render(node.property)})"
        if action == "write":
            return f"_ku_stackWrite({render(node.left.object)},{render(node.left.property)},{render(node.right)})"
        if action == "push":
            return f"_ku_queuePush({render(node.callee.object)},{render(node.arguments[0])})"
        if action == "pop":
            return f"_ku_stackPop({render(node.callee.object)})"
        if id(node) in queues:
            if kind == "ArrayExpression":
                return "{pages:[],length:0}"
            if kind == "CallExpression":
                return f"_ku_queuePush({render(node.callee.object)},{render(node.arguments[0])})"
            return f"_ku_queueRead({render(node.object)},{render(node.property)})"
        if kind == "FunctionDeclaration" and node.id.name.startswith("_ku_"):
            return source[start:end]
        if packed and kind == "NewExpression" and node.callee.type == "Identifier" and node.callee.name in PACKED:
            if len(node.arguments) > 1:
                raise CompileError("Use a typed array length or one source array.", node.loc.start.line)
            width, signed = PACKED[node.callee.name]
            value = render(node.arguments[0]) if node.arguments else "0"
            return f"_ku_buffer({value},{width},{signed})"
        if kind == "CallExpression" and node.callee.type == "MemberExpression" and not node.callee.computed:
            method = node.callee.property.name
            if method in ("toFixed", "toLocaleString") or (packed and method == "fill"):
                receiver = render(node.callee.object)
                args = [render(a) for a in node.arguments]
                if method == "fill":
                    return "_ku_bufferFill(" + ",".join([receiver]+args) + ")"
                if method == "toLocaleString":
                    if len(args)>1 or args and args[0].strip("'\"") != "en-US":
                        raise CompileError("Use toLocaleString('en-US') for grouped scores.", node.loc.start.line)
                    return f"_ku_decimal({receiver},0,true)"
                return f"_ku_decimal({receiver},{args[0] if args else '0'},false)"
        target = node.left if kind == "AssignmentExpression" else node.argument if kind == "UpdateExpression" else node
        if target.type == "MemberExpression":
            if images and kind == "MemberExpression" and id(target) not in writes and not target.computed:
                name = target.property.name
                if name in ("naturalWidth", "naturalHeight", "complete"):
                    return f"_ku_imageInfo({render(target.object)},{json.dumps(name)})"
            if packed and target.computed:
                base, key = render(target.object), render(target.property)
                if kind == "AssignmentExpression":
                    value = render(node.right)
                    if node.operator == "=":
                        return f"_ku_put({base},{key},{value})"
                    op = node.operator[:-1]
                    if op not in ("+","-","*","/","%","&","|","^",">>",">>>","<<"):
                        raise CompileError("Unsupported typed array update",node.loc.start.line)
                    return f'_ku_change(_ku_slot({base},{key}),"{op}",{value},false)'
                if kind == "UpdateExpression":
                    return f'_ku_change(_ku_slot({base},{key}),"{node.operator[0]}",1,{str(not node.prefix).lower()})'
                return f"_ku_fetch({base},{key})"
            if audio and not target.computed and target.property.name in ("currentTime","loop"):
                base = render(target.object)
                name = target.property.name
                if kind == "AssignmentExpression" and node.operator == "=":
                    return f'_ku_audioSet({base},"{name}",{render(node.right)})'
                if kind == "MemberExpression" and name == "currentTime":
                    return f"_ku_position({base})"
        # Rebuild from child ranges so whitespace, strings and comments survive.
        children = []
        for child in vars(node).values():
            for item in child if isinstance(child,list) else [child]:
                if isinstance(item,esprima.nodes.Node) and item.range:
                    children.append(item)
        parts = []
        for child in sorted(children,key=lambda c:c.range[0]):
            if child.range[0] < start:
                continue
            parts.extend((source[start:child.range[0]],render(child)))
            start = child.range[1]
        return "".join(parts)+source[start:end]

    code = render(tree)
    if code == source:
        return source
    shared, helpers = helper_declarations(Path(__file__).with_name("modern_runtime.js").read_text())
    reached = reachable_helpers(code, helpers)
    if "var _ku_byteTop" in source:
        shared = ""
    return shared + "\n".join(body for name,body in helpers.items()
                              if name in reached and f"function {name}(" not in code) + "\n" + code


def game_input(source, linked):
    """Route requested keyboard metadata and pointer events through game callbacks."""
    from .compiler import _TOKEN
    if not re.search(r"\.(?:code|location|repeat|timeStamp)\b|pointer(?:down|up|move)|dblclick|PointerCapture", source):
        return source
    tokens = [m for m in _TOKEN.finditer(source) if m.lastgroup not in ("WS","LINE_COMMENT","BLOCK_COMMENT")]
    words = [m.group() for m in tokens]
    events = ("keydown","keyup","pointerdown","pointermove","pointerup","dblclick")
    methods = {"setPointerCapture":"capture","releasePointerCapture":"uncapture","hasPointerCapture":"hasCapture"}
    keyboard = any(words[i-1] == "." and word in ("code","repeat","timeStamp","location")
                   for i,word in enumerate(words) if i)
    edits = []
    need_keys = need_pointer = False
    for i,word in enumerate(words):
        if words[i+1:i+2] != ["("]:
            continue
        if word in methods:
            need_pointer = True
            replacement = "_ku_" + methods[word] + "("
            end = i+1
        elif word in ("addEventListener","removeEventListener","tbSessionListen","tbSessionUnlisten"):
            if i+3>=len(words) or words[i+3]!=",":
                continue
            event=words[i+2].strip("'\"")
            if event not in events or (event in events[:2] and not keyboard):
                continue
            need_keys |= event in events[:2]
            need_pointer |= event in events[2:]
            add = "true" if word in ("addEventListener","tbSessionListen") else "false"
            replacement = f"_ku_listen({events.index(event)},{add},"
            end = i+3
        else:
            continue
        start=i
        while start>=2 and words[start-1]=="." and tokens[start-2].lastgroup=="ID":
            start-=2
        edits.append((tokens[start].start(),tokens[end].end(),replacement))
    if not edits:
        return source
    for a,b,value in reversed(edits):
        source=source[:a]+value+source[b:]
    library=Path(__file__).with_name("game_input.js").read_text()
    # Keep unused event families out of a game's symbol table and frame loop.
    for section, needed in (("pointer", need_pointer), ("keys", need_keys), ("repeat", "repeat" in words)):
        if not needed:
            library = re.sub(rf"// @{section}\n.*?// @end-{section}\n", "", library, flags=re.S)
    if not linked:
        library=library.replace("tbSessionListen(","addEventListener(").replace("tbSessionFrame(","requestAnimationFrame(")
    if not need_keys:
        return library + source
    names={8:"Backspace",9:"Tab",13:"Enter",27:"Escape",32:"Space",33:"PageUp",34:"PageDown",
           35:"End",36:"Home",37:"ArrowLeft",38:"ArrowUp",39:"ArrowRight",40:"ArrowDown",45:"Insert",46:"Delete",
           186:"Semicolon",187:"Equal",188:"Comma",189:"Minus",190:"Period",191:"Slash",192:"Backquote",
           219:"BracketLeft",220:"Backslash",221:"BracketRight",222:"Quote"}
    # One literal per contiguous group. Slicing interns only keys actually used.
    groups = [(65, 26, "Key", 4), (48, 10, "Digit", 6), (112, 9, "F", 2), (121, 3, "F", 3)]
    cases = []
    for base, count, prefix, width in groups:
        codes = "".join(prefix + (chr(k) if prefix != "F" else str(k-111)) for k in range(base,base+count))
        cases.append(f'if(k>={base} && k<{base+count}){{i=(k-{base})*{width};return "{codes}".slice(i,i+{width});}}')
    table = ""
    for key, name in names.items():
        start = len(table)
        table += name
        cases.append(f"if(k==={key})return codes.slice({start},{len(table)});")
    cases.insert(0, f'var codes="{table}";')
    return library + 'function _ku_keyTable(k){var i;' + "".join(cases) + 'return "Unidentified";}\n' + source
