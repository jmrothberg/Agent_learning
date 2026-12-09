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
        versioned = 'data-ku5p-logic' in attrs
        if versioned and not re.match(r"""\s*["']use ku5p 1["']\s*;""", body):
            edits.append((script.start(2), script.start(2), '"use ku5p 1";\n'))
        try:
            tree = esprima.parseScript(body, range=True, loc=True).toDict()
        except esprima.Error:
            continue  # Let the compiler issue its normal source diagnostic.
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

        def visit(n):
            if isinstance(n, list):
                for child in n:
                    visit(child)
            if not isinstance(n, dict):
                return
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

        def find_startup_contexts(body):
            for stmt in body:
                for decl in stmt.get('declarations', []):
                    init = decl.get('init') or {}
                    if (init.get('callee', {}).get('property', {}).get('name') == 'getContext'
                            and init.get('arguments') and init['arguments'][0].get('value') == '2d'
                            and decl['id']['type'] == 'Identifier'):
                        contexts.append((base + stmt['range'][1], decl['id']['name']))
                if stmt['type'] != 'ExpressionStatement':
                    continue
                call = stmt['expression']
                if call['type'] != 'CallExpression':
                    continue
                callee = call['callee']
                if callee['type'] in ('FunctionExpression', 'ArrowFunctionExpression'):
                    block = callee['body']
                    if block['type'] == 'BlockStatement':
                        find_startup_contexts(block['body'])

        if not versioned:
            find_startup_contexts(tree['body'])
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
