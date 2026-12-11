"""Lower ordinary record and collection calls onto existing KU5P primitives."""
import json
import re


_HELPERS = {
    'removeSuffix': """
function NAME(value, suffix) {
    var end = value.length - suffix.length;
    return end >= 0 && value.slice(end) === suffix ? value.slice(0, end) : value;
}""",
    'entries': """
function NAME(record) {
    var keys = Object.keys(record), pairs = [];
    for (var i = 0; i < keys.length; i++) pairs.push([keys[i], record[keys[i]]]);
    return pairs;
}""",
    'shift': """
function NAME(list) {
    if (!Array.isArray(list)) return list["shift"]();
    if (!list.length) return undefined;
    var first = list[0];
    for (var i = 1; i < list.length; i++) list[i-1] = list[i];
    list.pop();
    return first;
}""",
    'toString': """
function NAME(value) {
    if (typeof value === "number" || typeof value === "string" || typeof value === "boolean") return String(value);
    return value["toString"]();
}""",
    'repeat': """
function NAME(value, count) {
    count = Number(count);
    count = count < 0 ? Math.ceil(count) : Math.floor(count);
    if (count < 0 || count === Infinity) { runtimeFault(5); return ""; }
    var text = "";
    while (count >= 1) {
        if (count % 2 === 1) text += value;
        count = Math.floor(count / 2);
        if (count) value += value;
    }
    return text;
}""",
    'padStart': """
function NAME(value, width, fill) {
    if (typeof value !== "string") return value["padStart"](width,fill);
    var padding = "", gap = Math.floor(width) - value.length;
    if (gap <= 0) return value;
    fill = fill === undefined ? " " : String(fill);
    if (!fill.length) return value;
    for (var i = 0; i < gap; i++) padding += fill[i % fill.length];
    return padding + value;
}""",
}


def lower_record_calls(source):
    numeric = re.search(r"(?:[{,])\s*\d+\s*:", source)
    if not numeric and not re.search(r'\bObject\s*\.\s*(?:entries|create)\s*\(|\.\s*replace\s*\(\s*/|\.\s*(?:shift|toString|padStart|repeat)\s*\(', source):
        return source
    import esprima
    try:
        tree = esprima.parseScript(source, range=True)
    except (esprima.Error, RecursionError):
        return source

    helpers = {}
    edits = []
    refs = {}
    tables = {}
    stack = [(tree, None)]
    nodes = []
    shadows_object = False
    shadows_string = False
    while stack:
        node, parent = stack.pop()
        nodes.append((node, parent))
        bindings = []
        if node.type in ('VariableDeclarator', 'ClassDeclaration', 'ClassExpression'):
            bindings = [node.id]
        elif node.type in ('FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression'):
            bindings = [node.id, *node.params]
        elif node.type == 'CatchClause':
            bindings = [node.param]
        if any(b and (b.type != 'Identifier' or b.name == 'Object') for b in bindings):
            shadows_object = True
        if node.type == 'AssignmentExpression' and node.left.type == 'Identifier' and node.left.name == 'Object':
            shadows_object = True
        if (any(b and (b.type != 'Identifier' or b.name == 'String') for b in bindings)
                or node.type == 'AssignmentExpression' and node.left.type == 'Identifier' and node.left.name == 'String'):
            shadows_string = True
        for value in vars(node).values():
            for item in value if isinstance(value, list) else (value,):
                if isinstance(item, esprima.nodes.Node):
                    stack.append((item, node))
    for node, parent in nodes:
        if numeric and node.type == 'Identifier':
            refs.setdefault(node.name, []).append((node, parent))
        if numeric and node.type == 'VariableDeclarator' and node.id.type == 'Identifier' and node.init and node.init.type == 'ObjectExpression':
            fields = node.init.properties
            if fields and all(p.type == 'Property' and not p.computed and p.kind == 'init'
                              and p.key.type == 'Literal' and type(p.key.value) is int
                              and 0 <= p.key.value <= 0xFFFFFFFF for p in fields):
                tables[node.id.name] = node
        if node.type != 'CallExpression' or node.callee.type != 'MemberExpression' or node.callee.computed:
            continue
        receiver = node.callee.object
        method = node.callee.property.name
        argc = len(node.arguments)
        args = [receiver, *node.arguments]
        suffix = None
        if method == 'replace':
            if argc != 2 or node.arguments[1].type != 'Literal' or node.arguments[1].value != '':
                continue
            pattern = node.arguments[0].regex
            string_receiver = (receiver.type == 'Literal' and isinstance(receiver.value, str)
                               or not shadows_string and receiver.type == 'CallExpression'
                               and receiver.callee.type == 'Identifier' and receiver.callee.name == 'String')
            if not pattern or not string_receiver:
                continue
            if pattern.pattern == r'^\s+|\s+$' and pattern.flags == 'g':
                edits.append((node.callee.property.range[0], node.range[1], 'trim()'))
                continue
            match = re.fullmatch(r'([A-Za-z0-9_ -]+)\$', pattern.pattern)
            if not match or pattern.flags not in ('', 'g'):
                continue
            method = 'removeSuffix'
            suffix = match[1]
            args = [receiver, node.arguments[0]]
        elif method in ('create', 'entries'):
            if shadows_object or receiver.type != 'Identifier' or receiver.name != 'Object' or argc != 1:
                continue
            arg = node.arguments[0]
            if method == 'create':
                if arg.type == 'Literal' and arg.raw == 'null':
                    edits.append((*node.range, '({})'))
                continue
            args = node.arguments
        elif method == 'repeat':
            if argc != 1 or receiver.type != 'Literal' or not isinstance(receiver.value, str):
                continue
        elif (method, argc) not in (('shift', 0), ('toString', 0), ('padStart', 1), ('padStart', 2)):
            continue
        if method not in helpers:
            name = '_jmrOrdinary' + method[0].upper() + method[1:]
            while name in source:
                name += '_'
            helpers[method] = name
        # Visit parents before children. Nested replacements are applied first.
        edits.append((*node.range, (helpers[method], [arg.range for arg in args])))
        if suffix is not None:
            edits.append((*node.arguments[0].range, json.dumps(suffix)))
    replacements = {}
    for start, end, edit in reversed(edits):
        if isinstance(edit, str):
            replacements[start, end] = edit
            continue
        name, args = edit
        rendered = []
        for a, b in args:
            value = source[a:b]
            for c, d in sorted(list(replacements), reverse=True):
                if a <= c and d <= b:
                    value = value[:c-a] + replacements.pop((c, d)) + value[d-a:]
            rendered.append(value)
        replacements[start, end] = name + '(' + ','.join(rendered) + ')'
    # Numeric record keys become interned names on the FPGA. For a table
    # used only through brackets, convert each lookup key to the same text.
    for name, declaration in tables.items():
        uses = [(n, p) for n, p in refs[name] if n is not declaration.id]
        if not all(p and p.type == 'MemberExpression' and p.computed and p.object is n for n, p in uses):
            continue
        ranges = [p.property.range for _, p in uses]
        if (any(a < d and c < b for a, b in ranges for c, d in replacements)
                or any(a < d and c < b for i,(a,b) in enumerate(ranges) for c,d in ranges[:i])):
            continue
        for field in declaration.init.properties:
            replacements[tuple(field.key.range)] = '"' + str(field.key.value) + '"'
        for a, b in ranges:
            replacements[a, b] = 'String(' + source[a:b] + ')'
    for a, b in sorted(replacements, reverse=True):
        source = source[:a] + replacements[a, b] + source[b:]
    return source + ''.join(_HELPERS[k].replace('NAME', v) for k, v in helpers.items())
