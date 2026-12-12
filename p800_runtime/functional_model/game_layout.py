"""Static layouts for ordinary game code. Leave ambiguous uses to the normal compiler."""
import re


def walk(node, parent=None, owner=None):
    from esprima.nodes import Node
    yield node, parent, owner
    for value in vars(node).values():
        for child in value if isinstance(value, list) else (value,):
            if isinstance(child, Node):
                yield from walk(child, node, parent)


def math_aliases(refs, edits):
    """Bind simple aliases of built-ins without allocating a Math object.

    A single unconditional binding, established before all uses, must be
    visible throughout the script or its outer function. Leave shadowed,
    reassigned, escaped and computed references alone.
    """
    supported = {"abs", "min", "max", "floor", "ceil", "round", "sqrt", "sin",
                 "cos", "tan", "atan", "atan2", "asin", "acos", "hypot", "pow"}
    parents = {id(n): p for n, p, _ in refs}
    for n, p, _ in refs:
        if n.type == "Identifier" and n.name == "Math":
            if p.type != "MemberExpression" or p.object is not n:
                return
            owner = parents[id(p)]
            if owner.type in ("AssignmentExpression", "UpdateExpression") and (
                    owner.left is p or owner.argument is p):
                return
    for decl, stmt, block in refs:
        if decl.type != "VariableDeclarator" or decl.id.type != "Identifier":
            continue
        init = decl.init
        if (not init or init.type != "MemberExpression" or init.computed
                or init.object.type != "Identifier" or init.object.name != "Math"
                or init.property.name not in supported
                or block.type not in ("Program", "BlockStatement")):
            continue
        if block.type != "Program" and parents[id(block)].type not in (
                "FunctionExpression", "FunctionDeclaration", "ArrowFunctionExpression"):
            continue
        uses = []
        for node, parent, _ in refs:
            if node.type != "Identifier" or node.name != decl.id.name or node is decl.id:
                continue
            if parent.type == "MemberExpression" and not parent.computed and parent.property is node:
                continue
            if (parent.type != "CallExpression" or parent.callee is not node
                    or not decl.range[1] <= node.range[0] < block.range[1]):
                break
            uses.append(node)
        else:
            if uses:
                edits.append((*init.range, "0"))
                edits.extend((*node.range, "Math." + init.property.name) for node in uses)


def layout(source):
    # Most small scripts and the resident modules do not need an AST pass.
    # Short scripts can still alias Math methods or populate an empty record.
    if ("Math" not in source and source.count(",") < 16 and source.count(".") < 32
            and not re.search(r"\[\s*\]|\.\s*sort\s*\(|=\s*\{\s*\}", source)):
        return source
    import esprima
    try:
        tree = esprima.parseScript(source, range=True, loc=True)
    except (esprima.Error, RecursionError):
        return source
    refs = list(walk(tree))
    edits = []
    math_aliases(refs, edits)
    def insert(index, text):
        edits.append((index,index,text))

    # Each invocation owns its overflow vector. Keep direct calls (including
    # recursion) in evaluation order and initialize locals after directives.
    for fn, _, _ in refs:
        if fn.type != 'FunctionDeclaration' or len(fn.params)<=16:
            continue
        if any(p.type!='Identifier' for p in fn.params) or len(fn.params)>270:
            continue
        name = fn.id.name
        calls = []
        for n,p,_ in refs:
            if n.type!='Identifier' or n.name!=name or n is fn.id:
                continue
            if p.type!='CallExpression' or p.callee is not n:
                break
            calls.append(p)
        else:
            if not calls or any(len(call.arguments)>270 for call in calls) or any(n.type=='Identifier' and n.name=='arguments' for n,_,_ in walk(fn)):
                continue
            arg = '_ku_extraArgs'
            while arg in source:
                arg += '_'
            edits.append((fn.params[15].range[0],fn.params[-1].range[1],arg))
            pos=fn.body.range[0]+1
            for stmt in fn.body.body:
                if not stmt.directive:
                    break
                pos=stmt.range[1]
            insert(pos,';var '+','.join(f'{v.name}={arg}[{i}]' for i,v in enumerate(fn.params[15:]))+';')
            for call in calls:
                args=call.arguments
                if len(args)>15:
                    insert(args[15].range[0],'[')
                    insert(args[-1].range[1],']')
                else:
                    insert(call.range[1]-1,(',' if args else '')+'undefined,'*(15-len(args))+'[]')

    # Use the same field offsets on reset. Follow only named, non-escaping
    # records so enumeration, method receivers and computed keys keep JS semantics.
    def path(node):
        if node.type == 'Identifier':
            return node.name
        if node.type == 'MemberExpression' and not node.computed and node.object.type == 'Identifier':
            return node.object.name + '.' + node.property.name
        return None

    records = {}
    for node, parent, owner in refs:
        if node.type != 'ObjectExpression':
            continue
        if parent.type == 'VariableDeclarator':
            name = path(parent.id)
        elif parent.type == 'AssignmentExpression' and parent.operator == '=':
            name = path(parent.left)
        else:
            continue
        if name:
            records.setdefault(name, []).append(node)

    for name, literals in records.items():
        if name.startswith('_ku_'):
            continue
        props = literals[0].properties
        if any(p.type!='Property' or p.computed or p.key.type!='Identifier' or p.kind!='init'
               or p.method or p.shorthand for obj in literals for p in obj.properties):
            continue
        keys = [p.key.name for p in props]
        if any([p.key.name for p in obj.properties] != keys for obj in literals):
            continue
        fields = {k:i for i,k in enumerate(keys)}
        if len(fields) != len(keys):
            continue
        uses = []
        for n,m,o in refs:
            if path(n) != name:
                continue
            if m.type=='VariableDeclarator' and m.id is n and (m.init in literals or m.init is None):
                continue
            if m.type=='AssignmentExpression' and m.left is n and m.right in literals:
                continue
            if m.type=='MemberExpression' and not m.computed and m.property is n:
                continue
            if m.type!='MemberExpression' or m.object is not n or m.computed or o.callee is m or o.operator=='delete':
                break
            k=m.property.name
            fields.setdefault(k,len(fields))
            uses.append((m,fields[k]))
        else:
            if not 32<len(fields)<=255 or 'length' in fields:
                continue
            for obj in literals:
                a,b=obj.range
                edits.extend([(a,a+1,'['),(b-1,b,']')])
                for prop in obj.properties:
                    edits.append((prop.range[0],source.index(':',prop.key.range[1],prop.value.range[0])+1,''))
            for m,index in uses:
                edits.append((m.object.range[1],m.range[1],f'[{index}]'))

    indexed_caches(tree, source, refs, edits)
    sorted_copies(source, refs, edits)
    compact_rows(source, refs, grid_names(refs), edits)
    for a,b,text in sorted(edits,reverse=True):
        source=source[:a]+text+source[b:]
    return source


def indexed_caches(tree, source, refs, edits):
    """Use the array pool for private integer lookups. Keep other keys on the record."""
    tables = {d.id.name: d for stmt in tree.body if stmt.type == 'VariableDeclaration'
              for d in stmt.declarations if d.id.type == 'Identifier' and d.init
              and d.init.type == 'ObjectExpression' and not d.init.properties}
    for name, decl in tables.items():
        store = '_ku_index_' + name
        if store in source or name.startswith('_ku_'):
            continue
        uses = [(n,m,o) for n,m,o in refs if n.type == 'Identifier'
                and n.name == name and n is not decl.id]
        if not uses or any(m.type != 'MemberExpression' or m.object is not n or not m.computed
                           or m.property.type != 'Identifier' or o.callee is m or o.operator == 'delete'
                           for n,m,o in uses):
            continue
        # Only one local key, initialized unconditionally and never reassigned.
        key = uses[0][1].property.name
        keys = {id(m.property) for _,m,_ in uses if m.property.name == key}
        if len(keys) != len(uses):
            continue
        fn = next((f for f in tree.body if f.type == 'FunctionDeclaration'
                   and all(f.range[0] < n.range[0] < f.range[1] for n,_,_ in uses)), None)
        if not fn:
            continue
        index = next((d for s in fn.body.body if s.type == 'VariableDeclaration'
                      for d in s.declarations if d.id.name == key and d.init
                      and d.init.type == 'BinaryExpression' and d.init.operator in ('|','&','^','<<','>>','>>>')), None)
        if not index or any(n.range[0] < index.range[1] for n,_,_ in uses):
            continue
        if any(n.type == 'Identifier' and n.name == key and n is not index.id and id(n) not in keys
               for n,_,_ in walk(fn)):
            continue
        pos = decl.range[1]
        edits.append((pos, pos, ',' + store + '=[]'))
        # Rev C needs a string key on the fallback record; numeric keys
        # outside the array range otherwise read back as undefined in RTL.
        in_range = f'{key}>=0&&{key}<1024'
        for n,member,_ in uses:
            edits.append((*n.range, f'({in_range}?{store}:{name})'))
            edits.append((*member.property.range, f'{in_range}?{key}:String({key})'))


def compact_rows(source, refs, grids, edits):
    """Move closed, homogeneous record grids into the separately traced array pool."""
    for name in grids:
        if not name:
            continue
        literals, aliases, reads = [], set(), []
        valid = True
        for n,m,o in refs:
            if n.type!='Identifier' or n.name!=name:
                continue
            if m.type=='VariableDeclarator' and m.id is n and m.init and m.init.type=='ArrayExpression' and not m.init.elements:
                continue
            if m.type=='AssignmentExpression' and m.left is n and m.right.type=='ArrayExpression' and not m.right.elements:
                continue
            if m.type!='MemberExpression' or m.object is not n:
                valid=False
                break
            if not m.computed:
                if m.property.name=='length':
                    continue
                if m.property.name=='push' and o.type=='CallExpression' and len(o.arguments)==1:
                    literals.append(o.arguments[0])
                    continue
                valid=False
                break
            if o.type=='AssignmentExpression' and o.left is m:
                literals.append(o.right)
            elif o.type=='VariableDeclarator' and o.id.type=='Identifier':
                aliases.add(o.id.name)
            elif o.type=='MemberExpression' and o.object is m and not o.computed:
                reads.append(o)
            else:
                valid=False
                break
        if not valid or not literals:
            continue
        for n,m,o in refs:
            if n.type!='Identifier' or n.name not in aliases:
                continue
            if (m.type=='VariableDeclarator' and m.id is n and m.init and m.init.type=='MemberExpression'
                    and m.init.computed and m.init.object.name==name):
                continue
            if m.type!='MemberExpression' or m.object is not n or m.computed:
                valid=False
                break
            reads.append(m)
        if not valid or any(x.type!='ObjectExpression' for x in literals):
            continue
        keys = []
        changes = []
        for obj in literals:
            if any(p.type!='Property' or p.key.type!='Identifier' or p.computed or p.shorthand
                   or p.method or p.kind!='init' for p in obj.properties):
                valid=False
                break
            fields=[p.key.name for p in obj.properties]
            if not fields or len(set(fields))!=len(fields) or len(fields)>32 or (keys and keys!=fields):
                valid=False
                break
            keys=fields
            a,b=obj.range
            changes.extend([(a,a+1,'['),(b-1,b,']')])
            for prop in obj.properties:
                changes.append((prop.range[0],source.index(':',prop.key.range[1],prop.value.range[0])+1,''))
        if valid and all(m.property.name in keys for m in reads):
            edits.extend(changes)
            for m in reads:
                edits.append((m.object.range[1],m.range[1],f'[{keys.index(m.property.name)}]'))


def grid_names(refs):
    constants = {n.id.name:n.init.value for n,_,_ in refs
                 if n.type=='VariableDeclarator' and n.init and n.init.type=='Literal'
                 and isinstance(n.init.value,int) and n.id.type=='Identifier'}
    def size(node):
        if node.type=='Identifier':
            return constants.get(node.name,0)
        if node.type=='Literal' and isinstance(node.value,int):
            return node.value
        if node.type=='BinaryExpression' and node.operator=='*':
            return size(node.left)*size(node.right)
        return 0
    names=set()
    for loop,_,_ in refs:
        if (loop.type!='ForStatement' or not loop.test or loop.test.operator!='<'
                or loop.test.left.type!='Identifier' or size(loop.test.right)<=255):
            continue
        # Conditional pushes can split a large loop across several small
        # lists. Only infer a full-size list from an unconditional append.
        body = loop.body.body if loop.body.type == "BlockStatement" else [loop.body]
        direct = {id(s.expression) for s in body if s.type == "ExpressionStatement"}
        for n,_,_ in walk(loop.body):
            if (n.type=='AssignmentExpression' and n.left.type=='MemberExpression' and n.left.computed
                    and n.left.property.type=='Identifier' and n.left.property.name==loop.test.left.name):
                names.add(n.left.object.name)
            if (id(n) in direct and n.type=='CallExpression' and n.callee.type=='MemberExpression'
                    and n.callee.property.name=='push' and len(n.arguments)==1):
                names.add(n.callee.object.name)
    return names


def sorted_copies(source, refs, edits):
    """Specialize adjacent slice(0) and pure field sorts on game record lists."""
    helpers = {}
    for block, _, _ in refs:
        if block.type != 'BlockStatement':
            continue
        for decl, stmt in zip(block.body, block.body[1:]):
            if decl.type != 'VariableDeclaration' or len(decl.declarations)!=1 or stmt.type!='ExpressionStatement':
                continue
            var = decl.declarations[0]
            init, call = var.init, stmt.expression
            if var.id.type!='Identifier' or not init or init.type!='CallExpression' or call.type!='CallExpression':
                continue
            if any(c.callee.type!='MemberExpression' or c.callee.computed or c.callee.property.name!=m
                   or len(c.arguments)!=1 for c,m in [(init,'slice'),(call,'sort')]):
                continue
            if init.arguments[0].type!='Literal' or init.arguments[0].raw!='0' or call.callee.object.type!='Identifier' or call.callee.object.name!=var.id.name:
                continue
            fn=call.arguments[0]
            if fn.type!='FunctionExpression' or len(fn.params)!=2 or any(p.type!='Identifier' for p in fn.params) or len(fn.body.body)!=1:
                continue
            ret=fn.body.body[0]
            expr=ret.argument if ret.type=='ReturnStatement' else None
            if not expr or expr.type!='BinaryExpression' or expr.operator!='-':
                continue
            l,r=expr.left,expr.right
            if any(x.type!='MemberExpression' or x.computed or x.object.type!='Identifier' for x in (l,r)) or l.property.name!=r.property.name:
                continue
            order=[l.object.name,r.object.name]
            params=[p.name for p in fn.params]
            if order not in (params,params[::-1]) or params[0]==params[1]:
                continue
            key=l.property.name
            op='>' if order==params else '<'
            name='_jmr_order_'+('up_' if op=='>' else 'down_')+key
            if name in source:
                continue
            edits.append((*call.range,f'{name}({var.id.name})'))
            helpers[name]=f"""
function {name}(a){{
 var n=a.length,w=1,i,j,k,m,e,b=0,x,y;
 while(w<n){{
  for(k=0;k+w<n;k+=2*w){{
   m=k+w;e=Math.min(m+w,n);
   if(!(a[m-1].{key}-a[m].{key}{op}0))continue;
   if(!b)b=a.slice(0);
   for(i=k;i<m;i++)b[i]=a[i];
   i=k;j=m;
   while(i<m){{
    x=b[i];
    if(j<e){{y=a[j];if(x.{key}-y.{key}{op}0){{a[k]=y;j++;k++;continue;}}}}
    a[k]=x;i++;k++;
   }}
   k=m-w;
  }}
  w*=2;
 }}
}}
"""
    if helpers:
        edits.append((len(source),len(source),'\n'.join(helpers.values())))
