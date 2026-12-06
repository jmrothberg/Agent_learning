"""Lower game conveniences before injecting the ordinary VM's runtime libraries."""
from pathlib import Path
import re

from .modern_source import helper_declarations, reachable_helpers

PACKED = {"Uint8Array": (1, "false"), "Uint16Array": (2, "false"), "Int16Array": (2, "true")}
CONSTRUCTOR = re.compile(r"\bnew\s+(?:Uint8Array|Uint16Array|Int16Array)\b")


def lower_game_source(source):
    """Preserve ordinary scopes and callbacks, including indices reached through aliases."""
    packed = CONSTRUCTOR.search(source)
    audio = re.search(r"\bnew\s+Audio\b", source)
    formatting = ".toFixed" in source or ".toLocaleString" in source
    if not (packed or formatting or audio and (".currentTime" in source or ".loop" in source)):
        return source
    import esprima
    from .compiler import CompileError

    try:
        tree = esprima.parseScript(source, loc=True, range=True)
    except esprima.Error as error:
        raise CompileError(str(error), error.lineNumber) from error

    def render(node):
        kind = node.type
        start, end = node.range
        if kind == "FunctionDeclaration" and node.id.name.startswith("_ku_"):
            return source[start:end]
        if kind == "NewExpression" and node.callee.type == "Identifier" and node.callee.name in PACKED:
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
