"""Normalize authoring conveniences once, before preview and disk compilation."""
import json
import re


def prepare_game(html, stem, sheets):
    import esprima
    names = {name.casefold(): i for i, name in enumerate(sheets)}
    scripts = list(re.finditer(r'<script\b([^>]*)>(.*?)</script>', html, re.I | re.S))
    edits, contexts = [], []
    for script in scripts:
        attrs, body = script.groups()
        if re.search(r'data-host|\bsrc\s*=', attrs, re.I):
            continue
        if 'data-ku5p-logic' in attrs:
            if not re.match(r"""\s*["']use ku5p 1["']\s*;""", body):
                edits.append((script.start(2), script.start(2), '"use ku5p 1";\n'))
            continue
        try:
            tree = esprima.parseScript(body, range=True, loc=True).toDict()
        except esprima.Error:
            continue  # Let the compiler issue its normal source diagnostic.
        base = script.start(2)
        def visit(n):
            if isinstance(n, list):
                for child in n:
                    visit(child)
            if not isinstance(n, dict):
                return
            if n.get('type') == 'AssignmentExpression' and n['operator'] == '=':
                left, right = n['left'], n['right']
                prop = left.get('property', {})
                value = right.get('value')
                if (prop.get('value' if left.get('computed') else 'name') == 'src'
                        and isinstance(value, str) and value.lower().endswith('.png')):
                    key = value.removeprefix('./').casefold()
                    if key not in names:
                        line = html.count('\n', 0, base) + right['loc']['start']['line']
                        raise ValueError(f'HTML line {line}: unknown sheet {value}. Available: {", ".join(sheets)}')
                    a,b = right['range']
                    edits.append((base+a,base+b,json.dumps(f'jmr:spr:{names[key]}')))
            for child in n.values():
                visit(child)
        visit(tree)
        for stmt in tree['body']:
            for decl in stmt.get('declarations', []):
                init = decl.get('init') or {}
                if (init.get('callee', {}).get('property', {}).get('name') == 'getContext'
                        and init.get('arguments') and init['arguments'][0].get('value') == '2d'
                        and decl['id']['type'] == 'Identifier'):
                    contexts.append((base+stmt['range'][1], decl['id']['name']))
    if len(contexts) == 1:
        pos,ctx = contexts[0]
        setup = []
        if "jmr-toolbox:" not in html:
            edits.append((0,0,"<!-- jmr-toolbox: resident-v2 -->\n"))
        if "jmr-clean-ui:" not in html:
            edits.append((0,0,"<!-- jmr-clean-ui: session-v3-explicit -->\n"))
        for field,value in enumerate((8,0)):
            if not re.search(r'tbSessionProperty\s*\(\s*'+re.escape(ctx)+r'\s*,\s*'+str(field)+r'\s*,', html):
                setup.append(f'tbSessionProperty({ctx},{field},{value});')
        if not re.search(r'\btbSessionProgram\s*\(',html):
            setup.append(f'tbSessionProgram("{stem}.HTM");')
        if setup:
            edits.append((pos,pos,';\n'+'\n'.join(setup)+'\n'))
    for a,b,text in sorted(edits, reverse=True):
        html = html[:a]+text+html[b:]
    return html
