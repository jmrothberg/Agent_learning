"""Normalize authoring conveniences once, before preview and disk compilation."""
import json
import re


def _shared_plain_records(tree, scripts):
    """An unversioned record read by a drawing script needs ordinary field access."""
    import esprima
    names = {decl["id"]["name"] for stmt in tree["body"]
             if stmt["type"] == "VariableDeclaration" and stmt["kind"] == "var"
             for decl in stmt["declarations"] if decl["id"]["type"] == "Identifier"
             and (decl.get("init") or {}).get("type") in ("ObjectExpression", "ArrayExpression")}
    if not names:
        return False
    for block in scripts:
        if re.search(r'data-host|data-ku5p-logic|\bsrc\s*=|application/json|text/plain', block[1], re.I):
            continue
        try:
            tokens = [token.value for token in esprima.tokenize(block[2])]
        except esprima.Error:
            continue
        if any(name in names and tokens[i+1] in (".", "[") and (not i or tokens[i-1] != ".")
               for i, name in enumerate(tokens[:-1])):
            return True
    return False


def prepare_game(html, stem, sheets):
    import esprima
    names = {name.casefold(): i for i, name in enumerate(sheets)}
    scripts = list(re.finditer(r'<script\b([^>]*)>(.*?)</script>', html, re.I | re.S))
    canvases = list(re.finditer(r'<canvas\b[^>]*>', html, re.I))
    canvas_id = re.search(r"""\bid\s*=\s*(["'])([^"']+)\1""", canvases[0][0], re.I) if len(canvases) == 1 else None
    edits, contexts = [], []
    renamed_startup = False
    for script in scripts:
        attrs, body = script.groups()
        if re.search(r'data-host|\bsrc\s*=', attrs, re.I):
            continue
        versioned = 'data-ku5p-logic' in attrs
        try:
            tree = esprima.parseScript(body, range=True, loc=True).toDict()
        except esprima.Error:
            continue  # Let the compiler issue its normal source diagnostic.
        if versioned and not re.match(r"""\s*["']use ku5p 1["']\s*;""", body):
            # Auto-adding a version directive changes the representation of
            # records. Never do that across a shared ordinary script boundary.
            explicit = any(stmt.get("directive") == "use ku5p 1" for stmt in tree["body"])
            if attrs.strip() == "data-ku5p-logic" and not explicit and _shared_plain_records(tree, scripts):
                edits.append((script.start(1), script.end(1), ""))
                versioned = False
            else:
                edits.append((script.start(2), script.start(2), '"use ku5p 1";\n'))
        base = script.start(2)

        def bind_sheet(node):
            value = node.get('value')
            if not isinstance(value, str) or not value.lower().endswith('.png'):
                return
            key = value.removeprefix('./').casefold()
            if key not in names:
                line = html.count('\n', 0, base) + node['loc']['start']['line']
                raise ValueError(f'HTML line {line}: unknown sheet {value}. Available: {", ".join(sheets)}')
            a, b = node['range']
            edits.append((base+a, base+b, json.dumps(f'jmr:spr:{names[key]}')))

        session_calls = []
        card_names = set()
        wrapper_names = []
        wrapper_declarations = []
        wrapper_uses = set()
        def visit(n):
            if isinstance(n, list):
                for child in n:
                    visit(child)
            if not isinstance(n, dict):
                return
            if (n.get('type') == 'VariableDeclarator' and n['id'].get('type') == 'Identifier'
                    and str((n.get('init') or {}).get('value','')).upper() == stem + '.HTM'):
                card_names.add(n['id']['name'])
            if not versioned and n.get('type') == 'Identifier' and n.get('name') == 'tbSessionProgram':
                wrapper_names.append(tuple(n['range']))
            if (not versioned and n.get('type') == 'FunctionDeclaration' and not n['params']
                    and n['id'].get('name') == 'tbSessionProgram'):
                wrapper_declarations.append(tuple(n['id']['range']))
            if n.get('type') == 'CallExpression' and not versioned:
                callee = n['callee']
                args = n['arguments']
                name = callee.get('name')
                if (callee.get('type') == 'MemberExpression' and not callee['computed']
                        and callee['object'].get('name') == 'window'):
                    name = callee['property'].get('name')
                if callee.get('name') == 'tbSessionProgram' and not args:
                    wrapper_uses.add(tuple(callee['range']))
                if name in ('tbSessionProgram', 'tbSessionProperty'):
                    session_calls.append((name, args))
            if (n.get('type') == 'CallExpression' and n['callee'].get('name') == 'tbSessionProperty'
                    and len(n['arguments']) == 3 and n['arguments'][1].get('value') == 2):
                arg = n['arguments'][2]
                value = arg.get('value')
                if isinstance(value,str):
                    line = html.count('\n',0,base) + arg['loc']['start']['line']
                    wrapped = about_text(value,line)
                    if value != wrapped:
                        a,b = arg['range']
                        edits.append((base+a,base+b,json.dumps(wrapped)))
            if n.get('type') == 'AssignmentExpression' and n['operator'] == '=':
                left, right = n['left'], n['right']
                prop = left.get('property', {})
                if prop.get('value' if left.get('computed') else 'name') == 'src':
                    bind_sheet(right)
            if n.get('type') == 'ObjectExpression':
                fields = {item['key'].get('name', item['key'].get('value')): item['value']
                          for item in n['properties'] if item['type'] == 'Property' and not item['computed']}
                img = fields.get('img', {})
                if img.get('type') == 'NewExpression' and img['callee'].get('name') == 'Image':
                    bind_sheet(fields.get('src', {}))
                crop = fields.get('crop', {})
                if (fields.get('crops', {}).get('type') == 'ObjectExpression' or
                        (crop.get('type') == 'ArrayExpression' and len(crop['elements']) == 4)):
                    bind_sheet(fields.get('file', {}))
            for child in n.values():
                visit(child)
        visit(tree)

        # A private zero-argument startup helper can share the resident's
        # name. Keep its behavior and reserve the official name for the linker.
        if (len(wrapper_declarations) == 1 and wrapper_uses
                and set(wrapper_names) == wrapper_uses | set(wrapper_declarations)
                and 'tbSessionProgram' not in html[:script.start()] + html[script.end():]):
            renamed_startup = True
            private = '_jmrCardStartup'
            while private in html:
                private += '_'
            for a, b in wrapper_names:
                edits.append((base+a, base+b, private))
            session_calls = [(name,args) for name,args in session_calls if name != 'tbSessionProgram']
        # A card name identifies the program, whereas session properties take
        # its screen context. Resolve an unambiguous single canvas at call time.
        if canvas_id:
            context_expr = 'document.getElementById(' + json.dumps(canvas_id[2]) + ').getContext("2d")'
            for name, args in session_calls:
                if name != 'tbSessionProperty' or len(args) != 3:
                    continue
                arg = args[0]
                if (str(arg.get('value','')).upper() == stem + '.HTM'
                        or (arg.get('name') in card_names and len(re.findall(
                            r'\b' + re.escape(arg['name']) + r'\s*=(?!=)', body)) == 1)):
                    a,b = arg['range']
                    edits.append((base+a,base+b,context_expr))
        registrations = [args for name, args in session_calls if name == 'tbSessionProgram']
        if len(registrations) == 1 and len(registrations[0]) == 1:
            arg = registrations[0][0]
            if isinstance(arg.get('value'), str) and arg['value'].upper() != stem + '.HTM':
                a, b = arg['range']
                edits.append((base+a, base+b, json.dumps(stem + '.HTM')))
        # Early clients numbered the role, viewport and About properties 1..3.
        # Convert only a complete, unambiguous registration on the same context.
        properties = {}
        for name, args in session_calls:
            if name == 'tbSessionProperty' and len(args) == 3 and args[0].get('type') == 'Identifier':
                properties.setdefault(args[0]['name'], []).append(args[1:])
        for calls in properties.values():
            if ([key.get('value') for key, _ in calls] == [1, 2, 3]
                    and [value.get('value') for _, value in calls[:2]] == [8, 0]
                    and isinstance(calls[2][1].get('value'), str)):
                for field, (key, _) in enumerate(calls):
                    a, b = key['range']
                    edits.append((base+a, base+b, str(field)))

        def from_screen(expr):
            member = expr.get('callee', {})
            args = expr.get('arguments', [])
            if member.get('object', {}).get('name') != 'document' or len(args) != 1:
                return False
            method = member.get('property', {}).get('name')
            selector = args[0].get('value')
            return ((method == 'getElementById' and canvas_id and selector == canvas_id[2])
                    or (method == 'querySelector' and len(canvases) == 1 and
                        (selector == 'canvas' or (canvas_id and selector == '#' + canvas_id[2]))))

        def find_startup_contexts(body, screen_names):
            screen_names = set(screen_names)
            for stmt in body:
                for decl in stmt.get('declarations', []):
                    init = decl.get('init') or {}
                    name = decl['id'].get('name')
                    screen_names.discard(name)
                    if from_screen(init):
                        screen_names.add(name)
                    guarded = (init.get('type') == 'ConditionalExpression'
                               and init['alternate'].get('type') == 'Literal'
                               and init['alternate'].get('value') is None)
                    if guarded:
                        init = init['consequent']
                    if (init.get('callee', {}).get('property', {}).get('name') == 'getContext'
                            and init.get('arguments') and init['arguments'][0].get('value') == '2d'
                            and decl['id']['type'] == 'Identifier'):
                        receiver = init['callee']['object']
                        visible = receiver.get('name') in screen_names or from_screen(receiver)
                        contexts.append((base + stmt['range'][1], name, guarded, visible))
                if stmt['type'] != 'ExpressionStatement':
                    continue
                call = stmt['expression']
                if call['type'] != 'CallExpression':
                    continue
                callee = call['callee']
                if callee['type'] in ('FunctionExpression', 'ArrowFunctionExpression'):
                    block = callee['body']
                    if block['type'] == 'BlockStatement':
                        find_startup_contexts(block['body'], screen_names - {p.get('name') for p in callee['params']})

        if not versioned:
            find_startup_contexts(tree['body'], set())
    contexts = [c for c in contexts if c[3]] or contexts
    if len(contexts) == 1:
        pos,ctx,guarded,_ = contexts[0]
        setup = []
        if "jmr-toolbox:" not in html:
            edits.append((0,0,"<!-- jmr-toolbox: resident-v2 -->\n"))
        if "jmr-clean-ui:" not in html:
            edits.append((0,0,"<!-- jmr-clean-ui: session-v3-explicit -->\n"))
        for field,value in enumerate((8,0)):
            if not re.search(r'tbSessionProperty\s*\(\s*'+re.escape(ctx)+r'\s*,\s*'+str(field)+r'\s*,', html):
                setup.append(f'tbSessionProperty({ctx},{field},{value});')
        if (not re.search(r'\btbSessionProgram\s*\(',html)
                or renamed_startup):
            setup.append(f'tbSessionProgram("{stem}.HTM");')
        if setup:
            registration = '\n'.join(setup)
            if guarded:
                registration = f'if ({ctx}) {{\n{registration}\n}}'
            edits.append((pos,pos,';\n'+registration+'\n'))
    elif not contexts and canvas_id and not re.search(r'\btbSession(?:Program|Property)\s*\(', html):
        # A game may acquire its only screen inside a deferred startup helper.
        # Register the declared canvas at load time, before its drawing script.
        entry = next((script for script in scripts if script.start() >= canvases[0].end()
                      and not re.search(r'data-host|data-ku5p-logic|\bsrc\s*=', script[1], re.I)), None)
        if entry:
            ctx = 'document.getElementById(' + json.dumps(canvas_id[2]) + ').getContext("2d")'
            setup = (f'<script>tbSessionProperty({ctx},0,8);tbSessionProperty({ctx},1,0);'
                     f'tbSessionProgram("{stem}.HTM");</script>\n')
            edits.append((entry.start(), entry.start(), setup))
    for a,b,text in sorted(edits, reverse=True):
        html = html[:a]+text+html[b:]
    return html


# The resident About dialog has a 324-pixel text area and five body rows.
# Use the same glyph advances as resources/toolbox/ui.js.
_ADVANCES = "DFGJGKJCEEGGDGDGHHHHHHHHHHDDFHFHKHHHHGGHHFGIGLIHHHHGFHHLHHHEGEHHFHHGHHFHHDFHDLHHHHFGFHHLHHHEEEH"


def about_text(text, line):
    def width(s):
        return sum(ord(_ADVANCES[ord(c)-32 if 32<=ord(c)<127 else 31])-64 for c in s)
    title,*parts=text.split('|')
    if not parts and width(title) > 324:
        heading, separator, body = title.partition(': ')
        if heading and separator and body and width(heading) <= 324:
            title, parts = heading, [body]
            text = title + '|' + body
    if width(title)>324:
        raise ValueError(f'HTML line {line}: About title exceeds 324 pixels. Shorten the title.')
    if len(parts)<=5 and all(width(row)<=324 for row in parts) and len(text.encode())<=400:
        return text
    rows=[]
    for word in ' '.join(parts).split():
        if rows and width(rows[-1]+' '+word)<=324:
            rows[-1]+=' '+word
        else:
            while width(word)>324:
                end=1
                while width(word[:end+1])<=324:
                    end+=1
                rows.append(word[:end])
                word=word[end:]
            if word:
                rows.append(word)
    result='|'.join([title]+rows)
    if len(rows)>5 or len(result.encode())>400:
        raise ValueError(f'HTML line {line}: About text needs {len(rows)} rows. Keep the title and five short lines.')
    return result
