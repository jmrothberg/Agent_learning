"""Lower version-one KU5P JavaScript to ordinary native-VM source.

The ESTree parser runs at authoring time. Completion state, lexical values
and collection operations execute on the JavaScript processor.
"""

import json
import re
from pathlib import Path

DIRECTIVE = re.compile(r"""^\s*(?:"use ku5p 1"|'use ku5p 1')(?:\s*;|(?=[^\S\r\n]*(?:\r|\n|$)))""")
PREFIX = "_ku_"

# Element width and signedness shared by ordinary and versioned scripts.
# A floating-point element has no integer signedness.
PACKED = {
    "Uint8Array": (1, "false"),
    "Int16Array": (2, "true"), "Uint16Array": (2, "false"),
    "Int32Array": (4, "true"), "Uint32Array": (4, "false"),
    "Float32Array": (4, "null"),
}


GAME_MATH = {"sin": "_ku_mathSin", "cos": "_ku_mathCos", "atan2": "_ku_mathAtan2",
             "tan": "_ku_mathTan", "atan": "_ku_mathAtan",
             "asin": "_ku_mathAsin", "acos": "_ku_mathAcos",
             "pow": "_ku_mathPow", "hypot": "_ku_mathHypot"}


def helper_declarations(library):
    parts = re.split(r"(?=^function _ku_)", library, flags=re.M)
    return parts[0], {re.match(r"function (\w+)", p)[1]: p for p in parts[1:]}


def reachable_helpers(application, declarations):
    reached = set()

    def visit(body):
        for name in re.findall(r"\b(_ku_\w+)\s*\(", body):
            if name in declarations and name not in reached:
                reached.add(name)
                visit(declarations[name])
    visit(application)
    return reached


class Lowerer:
    def __init__(self, *, chrome_float32=False, trace_unbound_reads=False):
        self.chrome_float32 = chrome_float32
        self.trace_unbound_reads = trace_unbound_reads
        self.serial = 0
        self.scopes = [{}]
        self.locals = set()
        self.temp_count = 0
        self.loops = 0
        self.arities = {}
        self.loop_refs = []

    def unique(self, kind):
        self.serial += 1
        return f"_ku_{kind}{self.serial}"

    def temp(self):
        self.temp_count += 1
        name = f"_ku_v{self.temp_count}"
        self.locals.add(name)
        return name

    @staticmethod
    def fail(node, why):
        from .compiler import CompileError

        raise CompileError(why, node.loc.start.line)

    def binding(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        if name in ("undefined", "NaN", "Infinity") or name in self.arities:
            return name, "var"
        return name, "unknown"

    @staticmethod
    def identifiers(node, callbacks_only=False):
        def walk(n, active):
            active = active or n.type in ("FunctionExpression", "ArrowFunctionExpression")
            if active and n.type == "Identifier":
                yield n.name
            for field in vars(n).values():
                for child in field if isinstance(field, list) else [field]:
                    if getattr(child, "type", None):
                        yield from walk(child, active)
        return set(walk(node, not callbacks_only))

    def pattern_names(self, node):
        if node.type == "Identifier":
            yield node.name
        elif node.type == "RestElement":
            yield from self.pattern_names(node.argument)
        elif node.type == "AssignmentPattern":
            yield from self.pattern_names(node.left)
        elif node.type == "ArrayPattern":
            for item in node.elements:
                if item:
                    yield from self.pattern_names(item)
        elif node.type == "ObjectPattern":
            for item in node.properties:
                yield from self.pattern_names(item.argument if item.type == "RestElement" else item.value)
        else:
            self.fail(node, "Unsupported binding pattern " + node.type)

    @staticmethod
    def parameter_names(params):
        result = []
        for i, param in enumerate(params):
            ident = param.left if param.type == "AssignmentPattern" else param
            result.append(ident.name if ident.type == "Identifier" else f"_ku_arg{i}")
        return result

    def initialize(self, node, value, out, assignment=False):
        if node.type == "Identifier":
            target, kind = self.binding(node.name)
            if assignment and kind in ("let", "const"):
                store = '_ku_fail("TypeError");' if kind == "const" else f"{target}={value};"
                out.append(f'if(!_ku_pending){{if({target}===_ku_tdz)_ku_fail("ReferenceError");else {store}}}')
            else:
                out.append(f"if(!_ku_pending){target}={value};")
            return
        if assignment and node.type == "MemberExpression":
            obj, key = self.member(node, out)
            out.append(f"if(!_ku_pending)_ku_set({obj},{key},{value});")
            return
        if node.type == "AssignmentPattern":
            alternate = []
            fallback = self.capture(node.right, alternate)
            out.append(f"if(!_ku_pending && {value}===undefined){{{''.join(alternate)}{value}={fallback};}}")
            self.initialize(node.left, value, out, assignment)
            return
        if node.type == "ArrayPattern":
            out.append(f"if(!_ku_pending){value}=_ku_sequence({value});")
            children = [(str(i), item) for i, item in enumerate(node.elements) if item]
            excluded = None
        elif node.type == "ObjectPattern":
            out.append(f'if(!_ku_pending && ({value}===null || {value}===undefined))_ku_fail("TypeError");')
            children = [(prop, prop if prop.type == "RestElement" else prop.value) for prop in node.properties]
            excluded = self.temp() if any(prop.type == "RestElement" for prop in node.properties) else None
            if excluded:
                out.append(f"if(!_ku_pending){excluded}=_ku_array();")
        else:
            self.fail(node, "Unsupported binding pattern " + node.type)
        for key, child in children:
            if child.type == "RestElement":
                item = self.temp()
                helper = f"_ku_objectRest({value},{excluded})" if excluded else f"_ku_arrayRest({value},{key})"
                out.append(f"if(!_ku_pending){item}={helper};")
                self.initialize(child.argument, item, out, assignment)
                continue
            if not isinstance(key, str):
                key = self.capture(key.key, out) if key.computed else json.dumps(
                    key.key.name if key.key.type == "Identifier" else str(key.key.value))
            if excluded:
                out.append(f"if(!_ku_pending)_ku_push({excluded},_ku_text({key}));")
            item = self.temp()
            out.append(f"if(!_ku_pending){item}=_ku_get({value},{key});")
            self.initialize(child, item, out, assignment)

    def prepare(self, statements):
        scope = self.scopes[-1]
        code = []
        for node in statements:
            if node.type == "VariableDeclaration" and node.kind != "var":
                for decl in node.declarations:
                    for name in self.pattern_names(decl.id):
                        if name in scope:
                            self.fail(decl, "Duplicate lexical declaration")
                        unique = self.unique("binding")
                        if any(name in refs for refs in self.loop_refs):
                            code.append(f"{unique}={{value:_ku_tdz}};")
                            scope[name] = unique + ".value", node.kind
                            self.locals.add(unique)
                            continue
                        scope[name] = unique, node.kind
                        self.locals.add(unique)
                        code.append(f"{unique}=_ku_tdz;")
        return "".join(code)

    def capture(self, node, lines):
        if node.type == "Literal":
            return self.expr(node, lines)
        value = self.expr(node, lines)
        # A compiler temporary already holds the expression's value until
        # the current statement ends. User bindings cannot use this prefix.
        if re.fullmatch(r"_ku_v[0-9]+", value):
            return value
        result = self.temp()
        # Snapshotting a plain, declared variable into a private temporary
        # has no effects on the application or its pending exception.
        if node.type == "Identifier" and self.binding(node.name)[1] == "var" and value == node.name:
            lines.append(f"{result}={value};")
        else:
            lines.append(f"if(!_ku_pending){{{result}={value};}}")
        return result

    def expr(self, n, out):
        t = n.type
        if t in ("FunctionExpression", "ArrowFunctionExpression"):
            if n.id:
                self.fail(n, "Named function expressions are unavailable")
            # Capture the cell identity. Sibling callbacks share writes to it.
            aliases = {}
            args = []
            for ident in sorted(self.identifiers(n)):
                name, kind = self.binding(ident)
                if name.endswith(".value"):
                    param = self.unique("cell")
                    aliases[ident] = (param + ".value", kind)
                    args.append((param, name.removesuffix(".value")))
            self.scopes.extend((aliases, {}))
            if n.body.type == "BlockStatement":
                nodes = n.body.body
            else:
                from types import SimpleNamespace

                nodes = [SimpleNamespace(type="ReturnStatement", argument=n.body)]
            body = self.unit(nodes, n.params)
            del self.scopes[-2:]
            params = self.parameter_names(n.params)
            fn = "function(" + ",".join(params) + "){" + body + "}"
            if not args:
                return fn
            factory = self.temp()
            params, values = zip(*args)
            out.append(f"{factory}=function({','.join(params)}){{return {fn};}};")
            return f"{factory}({','.join(values)})"
        if t == "ThisExpression":
            return "_ku_receiver"
        if t == "Literal":
            if hasattr(n, "regex") and n.regex:
                self.fail(n, "Regular expression literals require the legacy frontend")
            return json.dumps(n.value, ensure_ascii=True)
        if t == "Identifier":
            name, kind = self.binding(n.name)
            if kind == "unknown":
                if self.trace_unbound_reads:
                    # Attach the source location to the same error object in the preview only.
                    return (f'_ku_noteUnbound(_ku_fail("ReferenceError"),_ku_error,'
                            f'{json.dumps(n.name)},{n.loc.start.line})')
                return '_ku_fail("ReferenceError")'
            return f"_ku_read({name})" if kind in ("let", "const") else name
        if (
            t in ("NewExpression", "CallExpression")
            and n.callee.type == "Identifier"
            and n.callee.name == "Array"
            and self.binding("Array")[1] == "unknown"
        ):
            values = [self.capture(a, out) for a in n.arguments]
            result = self.temp()
            out.append(f"if(!_ku_pending){{{result}=_ku_array();}}")
            if len(values) == 1:
                v = values[0]
                out.append(
                    f'if(!_ku_pending){{if(typeof {v}==="number")_ku_set({result},"length",{v});else _ku_push({result},{v});}}'
                )
            else:
                for v in values:
                    out.append(f"if(!_ku_pending)_ku_push({result},{v});")
            return result
        if t in ("ArrayExpression", "ObjectExpression"):
            name = self.temp()
            is_array = t == "ArrayExpression"
            out.append(
                f"if(!_ku_pending){{{name}={'_ku_array()' if is_array else '_ku_object()'};}}"
            )
            if is_array:
                for item in n.elements:
                    if item is None:
                        out.append(f"if(!_ku_pending){name}.length++;")
                    elif item.type == "SpreadElement":
                        val = self.capture(item.argument, out)
                        out.append(f"if(!_ku_pending)_ku_spread({name},{val});")
                    else:
                        val = self.capture(item, out)
                        out.append(f"if(!_ku_pending)_ku_push({name},{val});")
            else:
                for prop in n.properties:
                    if prop.type == "SpreadElement":
                        source = self.capture(prop.argument, out)
                        out.append(f"if(!_ku_pending)_ku_copy({name},{source});")
                        continue
                    if prop.kind != "init":
                        self.fail(
                            prop, "Only ordinary object initializers are supported"
                        )
                    key = (
                        self.capture(prop.key, out)
                        if prop.computed
                        else json.dumps(
                            prop.key.name
                            if prop.key.type == "Identifier"
                            else str(prop.key.value)
                        )
                    )
                    val = self.capture(prop.value, out)
                    out.append(f"if(!_ku_pending)_ku_set({name},{key},{val});")
            return name
        if t in ("BinaryExpression", "LogicalExpression"):
            lhs = self.capture(n.left, out)
            if t == "LogicalExpression":
                branch = []
                rhs = self.capture(n.right, branch)
                test = lhs if n.operator == "&&" else "!" + lhs
                out.append(
                    f"if(!_ku_pending && {test}){{{''.join(branch)}{lhs}={rhs};}}"
                )
                return lhs
            rhs = self.capture(n.right, out)
            if n.operator in ("<", ">", "<=", ">="):
                operation = ("<", ">", "<=", ">=").index(n.operator)
                return f"_ku_order({lhs},{rhs},{operation})"
            if n.operator == "+":
                return f"_ku_add({lhs},{rhs})"
            if n.operator in ("===", "!=="):
                return ("!" if n.operator == "!==" else "") + f"_ku_same({lhs},{rhs})"
            if n.operator in ("==", "!="):
                return ("!" if n.operator == "!=" else "") + f"_ku_equal({lhs},{rhs})"
            if n.operator not in (
                "===",
                "!==",
                "<",
                ">",
                "<=",
                ">=",
                "+",
                "-",
                "*",
                "/",
                "%",
                "&",
                "|",
                "^",
                "<<",
                ">>",
                ">>>",
            ):
                self.fail(n, "Unsupported binary operator " + n.operator)
            return f"(_ku_number({lhs}){n.operator}_ku_number({rhs}))"
        if t == "ConditionalExpression":
            cond = self.capture(n.test, out)
            result = self.temp()
            for test, arm in ((cond, n.consequent), ("!" + cond, n.alternate)):
                branch = []
                expr = self.capture(arm, branch)
                out.append(
                    f"if(!_ku_pending && {test}){{{''.join(branch)}{result}={expr};}}"
                )
            return result
        if t == "UnaryExpression" and n.operator in (
            "-",
            "+",
            "!",
            "~",
            "typeof",
            "void",
        ):
            if (
                n.operator == "typeof"
                and n.argument.type == "Identifier"
                and self.binding(n.argument.name)[1] == "unknown"
            ):
                return '"undefined"'
            val = self.capture(n.argument, out)
            if n.operator == "+":
                return f"_ku_number({val})"
            if n.operator == "void":
                return "undefined"
            if n.operator == "typeof":
                return f"_ku_type({val})"
            return (
                f"({n.operator} {val})"
                if n.operator == "!"
                else f"({n.operator} _ku_number({val}))"
            )
        if (t == "MemberExpression" and not n.computed and n.object.type == "Identifier"
                and n.object.name == "Math" and self.binding("Math")[1] == "unknown"
                and n.property.name == "PI"):
            return "Math.PI"
        if t == "MemberExpression":
            obj, key = self.member(n, out)
            return f"_ku_get({obj},{key})"
        if t in ("AssignmentExpression", "UpdateExpression"):
            lhs = n.left if t == "AssignmentExpression" else n.argument
            if lhs.type in ("ObjectPattern", "ArrayPattern") and n.operator == "=":
                rhs = self.capture(n.right, out)
                value = self.temp()
                out.append(f"if(!_ku_pending){value}={rhs};")
                self.initialize(lhs, value, out, assignment=True)
                return rhs
            updating = n.operator != "="
            if lhs.type == "Identifier":
                name, kind = self.binding(lhs.name)
                old = self.capture(lhs, out) if updating else None

                def store(v):
                    if kind in ("let", "const"):
                        return f'if({name}===_ku_tdz)_ku_fail("ReferenceError");' + (
                            'else _ku_fail("TypeError");'
                            if kind == "const"
                            else f"else {name}={v};"
                        )
                    return f"{name}={v};"

            elif lhs.type == "MemberExpression":
                obj, key = self.member(lhs, out)
                old = self.temp() if updating else None
                if updating:
                    out.append(f"if(!_ku_pending){old}=_ku_get({obj},{key});")

                def store(v):
                    return f"_ku_set({obj},{key},{v});"

            else:
                self.fail(lhs, "Invalid assignment target")
            rhs = self.capture(n.right, out) if t == "AssignmentExpression" else "1"
            result = self.temp()
            op = n.operator[:-1]
            if t == "UpdateExpression":
                op = "+" if n.operator == "++" else "-"
            value = rhs
            if updating:
                value = (
                    f"_ku_add({old},{rhs})" if n.operator == "+=" else f"{old}{op}{rhs}"
                )
            out.append(f"if(!_ku_pending){{{result}={value};" + store(result) + "}")
            return old if t == "UpdateExpression" and not n.prefix else result
        if (
            t == "NewExpression"
            and n.callee.type == "Identifier"
            and n.callee.name in ("Error", "TypeError", "RangeError", "ReferenceError")
        ):
            args = [self.capture(a, out) for a in n.arguments]
            return (
                "{name:"
                + json.dumps(n.callee.name)
                + ",message:"
                + (args[0] if args else '""')
                + "}"
            )
        if (
            t == "NewExpression"
            and n.callee.type == "Identifier"
            and n.callee.name in self.arities
        ):
            args = [self.capture(a, out) for a in n.arguments]
            return "new " + n.callee.name + "(" + ",".join(args) + ")"
        if (self.chrome_float32 and t == "NewExpression" and n.callee.type == "Identifier"
                and n.callee.name == "Float32Array" and self.binding("Float32Array")[1] == "unknown"
                and len(n.arguments) <= 1):
            size = self.capture(n.arguments[0], out) if n.arguments else "0"
            return f"new Float32Array({size})"
        if (
            t == "NewExpression"
            and n.callee.type == "Identifier"
            and n.callee.name in PACKED
            and len(n.arguments) <= 1
        ):
            length = self.capture(n.arguments[0], out) if n.arguments else "0"
            width, signed = PACKED[n.callee.name]
            return f"_ku_packed({length},{width},{signed})"
        if (t == "NewExpression" and n.callee.type == "Identifier" and n.callee.name == "Audio"
                and self.binding("Audio")[1] == "unknown"):
            args = [self.capture(a, out) for a in n.arguments]
            return "_ku_audio(" + ",".join(args) + ")"
        if (t == "NewExpression" and n.callee.type == "Identifier"
                and n.callee.name == "Set" and self.binding("Set")[1] == "unknown"):
            args = [self.capture(a, out) for a in n.arguments]
            return f"_ku_newSet({args[0] if args else 'undefined'})"
        if t == "CallExpression":
            callee = n.callee
            if callee.type in ("FunctionExpression", "ArrowFunctionExpression"):
                self.fail(n, "KU5P versioned logic cannot immediately invoke a function expression. "
                             "Declare helpers as named functions at the script's top level.")
            if callee.type == "Identifier":
                target = self.binding(callee.name)[0]
                args = [self.capture(a, out) for a in n.arguments]
                args += ["undefined"] * max(0, self.arities.get(target, 0) - len(args))
                return target + "(" + ",".join(args) + ")"
            if callee.type == "MemberExpression" and callee.computed:
                recv, key = self.member(callee, out)
                return self.call_member(recv, key, n.arguments, out)
            if callee.type == "MemberExpression" and not callee.computed:
                meth = callee.property.name
                owner = callee.object.name if callee.object.type == "Identifier" else None
                if owner in ("Math", "Date", "performance", "Object", "Array") and self.binding(owner)[1] != "unknown":
                    target = self.capture(callee, out)
                    args = [self.capture(a, out) for a in n.arguments]
                    return f"{target}({','.join(args)})"
                if owner and self.binding(owner)[1] == "unknown":
                    if (owner, meth) in (("Object", "keys"), ("Object", "entries"), ("Array", "from")):
                        args = [self.capture(a, out) for a in n.arguments]
                        if owner == "Array":
                            return "_ku_from(" + ",".join((args + ["undefined"] * 3)[:3]) + ")"
                        return f"_ku_keys({args[0] if args else 'undefined'},{str(meth == 'entries').lower()})"
                    if owner == "Math" and meth in GAME_MATH:
                        args = [self.capture(a, out) for a in n.arguments]
                        argv = ",".join(args)
                        if meth == "hypot":
                            argv = "[" + argv + "]"
                        return GAME_MATH[meth] + "(" + argv + ")"
                    if owner in ("Date", "performance") and meth == "now":
                        for arg in n.arguments:
                            self.capture(arg, out)
                        return "Date.now()"
                if (
                    callee.object.type == "Identifier"
                    and callee.object.name == "Array"
                    and meth == "isArray"
                ):
                    args = [self.capture(a, out) for a in n.arguments]
                    return f"_ku_isArray({args[0] if args else 'undefined'})"
                if callee.object.type == "Identifier" and callee.object.name in (
                    "Math",
                    "Number",
                    "console",
                ):
                    args = [self.capture(a, out) for a in n.arguments]
                    return callee.object.name + "." + meth + "(" + ",".join(args) + ")"
                recv = self.capture(callee.object, out)
                if meth not in ("map", "filter", "some", "every", "findIndex", "find", "flatMap",
                                "sort", "fill", "has", "add", "play", "pause", "join", "push",
                                "at", "includes", "pop", "slice", "splice", "shift", "unshift", "toFixed", "toLocaleString"):
                    return self.call_member(recv, json.dumps(meth), n.arguments, out)
                args = [self.capture(a, out) for a in n.arguments]
                if (
                    meth in ("map", "filter", "some", "every", "findIndex")
                    and len(args) == 1
                ):
                    mode = ("map", "filter", "some", "every", "findIndex").index(meth)
                    return f"_ku_iter({recv},{args[0]},{mode})"
                methods = {"find": ("find", 1), "flatMap": ("flatMap", 1),
                           "sort": ("sort", 1), "fill": ("arrayFill", 3),
                           "has": ("setHas", 1), "add": ("setAdd", 1)}
                if meth in methods:
                    helper, arity = methods[meth]
                    return "_ku_" + helper + "(" + ",".join([recv] + (args + ["undefined"] * arity)[:arity]) + ")"
                if meth == "toFixed":
                    return f"_ku_decimal({recv},{args[0] if args else '0'},false)"
                if meth == "toLocaleString":
                    if len(args)>1 or args and args[0] != '"en-US"':
                        self.fail(n, "Use toLocaleString('en-US') for grouped scores")
                    return f"_ku_decimal({recv},0,true)"
                if meth == "splice":
                    start, count = (args + ["undefined", "undefined"])[:2]
                    return f"_ku_splice({recv},{len(args)},{start},{count},[{','.join(args[2:])}])"
                if meth == "slice":
                    start, end = (args + ["undefined", "undefined"])[:2]
                    return f"_ku_slice({recv},{start},{end})"
                if meth == "shift":
                    return f"_ku_shift({recv})"
                if meth == "unshift":
                    return f"_ku_unshift({recv},[{','.join(args)}])"
                if meth in ("play", "pause"):
                    return recv + "." + meth + "()"
                if meth == "join":
                    separator = args[0] if args else json.dumps(",")
                    return f"_ku_join({recv},{separator})"
                if meth == "push":
                    for val in args:
                        out.append(f"if(!_ku_pending)_ku_push({recv},{val});")
                    return f"{recv}.length"
                if meth in ("at", "includes", "pop"):
                    arity = {"at": 1, "includes": 2, "pop": 0}[meth]
                    args = (args + ["undefined"] * arity)[:arity]
                    return "_ku_" + meth + "(" + ",".join([recv] + args) + ")"
                self.fail(n, "Method unavailable in KU5P language version 1: " + meth)
        if t == "NewExpression" and n.callee.type == "Identifier":
            if n.callee.name == "Image":
                self.fail(n, "Image loading belongs in the ordinary drawing script")
            self.fail(n, "Unsupported constructor in versioned game logic: new " + n.callee.name)
        self.fail(n, "Unsupported KU5P language construct: " + t)

    def call_member(self, receiver, key, arguments, out):
        if key == '"toString"' and not arguments:
            return f"_ku_toString({receiver})"
        # Resolve the callable before evaluating arguments, including nested calls.
        target, saved, result = self.temp(), self.temp(), self.temp()
        out.append(f"if(!_ku_pending){target}=_ku_get({receiver},{key});")
        args = [self.capture(arg, out) for arg in arguments]
        out.append(f'if(!_ku_pending){{if(typeof {target}!=="function")_ku_fail("TypeError");'
                   f'else{{{saved}=_ku_receiver;_ku_receiver={receiver};'
                   f'{result}={target}({",".join(args)});_ku_receiver={saved};}}}}')
        return result

    def member(self, n, out):
        obj = self.capture(n.object, out)
        key = (
            self.capture(n.property, out) if n.computed else json.dumps(n.property.name)
        )
        return obj, key

    @staticmethod
    def guard_statement(body):
        # The outer test already checks the exception flag. Reads into
        # compiler temporaries cannot change it. Stop at the first other
        # operation, since a call or property lookup can raise.
        body = re.sub(r"^((?:_ku_v[0-9]+=[\w$]+;)*)if\(!_ku_pending\)", r"\1", body, count=1)
        return "if(!_ku_pending && !_ku_flow){" + body + "}"

    def statements(self, nodes):
        return self.prepare(nodes) + "".join(
            self.guard_statement(body)
            for n in nodes
            if n.type != "FunctionDeclaration" and (body := self.statement(n))
        )

    def block(self, n):
        for child in n.body:
            if child.type == "FunctionDeclaration":
                self.fail(child, "Block function declarations are unavailable")
        self.scopes.append({})
        result = self.statements(n.body)
        self.scopes.pop()
        return result

    def statement(self, n):
        prior = self.temp_count
        result = self.emit_statement(n)
        self.temp_count = prior
        return result

    def emit_statement(self, n):
        out = []
        t = n.type
        if t == "BlockStatement":
            return self.block(n)
        if t == "EmptyStatement":
            return ""
        if t == "ExpressionStatement":
            value = self.expr(n.expression, out)
            if not re.fullmatch(r"_ku_v[0-9]+", value):
                out.append(f"if(!_ku_pending){{{value};}}")
        elif t == "VariableDeclaration":
            for d in n.declarations:
                if n.kind == "var":
                    self.locals.update(self.pattern_names(d.id))
                if d.init or n.kind != "var":
                    val = self.capture(d.init, out) if d.init else "undefined"
                    if d.id.type != "Identifier":
                        stored = self.temp()
                        out.append(f"if(!_ku_pending){stored}={val};")
                        val = stored
                    self.initialize(d.id, val, out)
        elif t == "ForOfStatement":
            if n.left.type != "VariableDeclaration":
                self.fail(n.left, "for-of requires a loop declaration")
            pattern = n.left.declarations[0].id
            self.scopes.append({})
            self.loop_refs.append(self.identifiers(n, callbacks_only=True))
            setup = self.prepare([n.left])
            out.append(setup)
            source = self.capture(n.right, out)
            seq, idx = self.temp(), self.temp()
            out.append(f"if(!_ku_pending){seq}=_ku_sequence({source});")
            item = self.temp()
            body = [setup, f"{item}=_ku_get({seq},{idx});{idx}++;"]
            if n.left.kind == "var":
                self.locals.update(self.pattern_names(pattern))
            self.initialize(pattern, item, body)
            self.loops += 1
            body.append(self.statement(n.body))
            self.loops -= 1
            out.append(f"{idx}=0;while(!_ku_pending && !_ku_flow && {idx}<{seq}.length){{"
                       + "".join(body) + "if(_ku_flow===3)_ku_flow=0;}if(_ku_flow===2)_ku_flow=0;")
            self.loop_refs.pop()
            self.scopes.pop()
        elif t == "IfStatement":
            cond = self.capture(n.test, out)
            out.append(
                f"if(!_ku_pending){{if({cond}){{{self.statement(n.consequent)}}}"
                + ("else{" + self.statement(n.alternate) + "}" if n.alternate else "")
                + "}"
            )
        elif t in ("WhileStatement", "DoWhileStatement", "ForStatement"):
            self.scopes.append({})
            self.loop_refs.append(self.identifiers(n, callbacks_only=True))
            if t == "ForStatement" and n.init:
                if n.init.type == "VariableDeclaration":
                    out += [self.prepare([n.init]), self.statement(n.init)]
                else:
                    out.append(self.expr(n.init, out) + ";")
            # Initializer closures retain the initial environment. The test and
            # body use its copy; the update runs in the next iteration's copy.
            clones = "".join(
                f"{name.removesuffix('.value')}={{value:{name}}};"
                for name, kind in self.scopes[-1].values()
                if name.endswith(".value") and kind == "let"
            )
            out.append(clones)
            body = []
            if n.test and t != "DoWhileStatement":
                cond = self.capture(n.test, body)
                body.append(f"if(_ku_pending || !{cond})break;")
            self.loops += 1
            body.append(self.statement(n.body))
            self.loops -= 1
            body.append("if(_ku_flow===3)_ku_flow=0;")
            if clones:
                body.append("if(!_ku_pending && !_ku_flow){" + clones + "}")
            if t == "DoWhileStatement":
                test = []
                cond = self.capture(n.test, test)
                body.append("if(!_ku_pending && !_ku_flow){" + "".join(test) + f"if(_ku_pending || !{cond})break;}}")
            if t == "ForStatement" and n.update:
                step = []
                val = self.expr(n.update, step)
                body.append(
                    "if(!_ku_pending && !_ku_flow){" + "".join(step) + val + ";}"
                )
            out.append(
                "while(!_ku_pending && !_ku_flow){"
                + "".join(body)
                + "}if(_ku_flow===2)_ku_flow=0;"
            )
            self.scopes.pop()
            self.loop_refs.pop()
        elif t in ("BreakStatement", "ContinueStatement"):
            if not self.loops or n.label:
                self.fail(n, "Labelled completion is unavailable")
            out.append("_ku_flow=" + ("2;" if t == "BreakStatement" else "3;"))
        elif t == "ReturnStatement":
            val = self.capture(n.argument, out) if n.argument else "undefined"
            out.append(f"if(!_ku_pending){{_ku_result={val};_ku_flow=1;}}")
        elif t == "ThrowStatement":
            val = self.capture(n.argument, out)
            out.append(f"if(!_ku_pending){{_ku_error={val};_ku_pending=true;}}")
        elif t == "TryStatement":
            out.append(self.block(n.block))
            if n.handler:
                name = self.unique("catch")
                self.locals.add(name)
                self.scopes.append({n.handler.param.name: (name, "var")})
                out.append(
                    f"if(_ku_pending){{{name}=_ku_error;_ku_error=undefined;_ku_pending=false;"
                    + self.block(n.handler.body)
                    + "}"
                )
                self.scopes.pop()
            if n.finalizer:
                p, e, f = self.temp(), self.temp(), self.temp()
                out.append(
                    f"{p}=_ku_pending;{e}=_ku_error;{f}=_ku_flow;_ku_pending=false;_ku_flow=0;"
                )
                out.append(self.block(n.finalizer))
                out.append(
                    f"if(!_ku_pending && !_ku_flow){{_ku_pending={p};_ku_error={e};_ku_flow={f};}}"
                )
        elif t == "ForInStatement":
            self.fail(n, "Enumerate versioned records with Object.keys or Object.entries.")
        else:
            self.fail(n, "Unsupported KU5P statement: " + t)
        return "".join(out)

    def unit(self, nodes, params=(), top=False):
        previous = self.locals
        outer_temps = self.temp_count
        self.temp_count = 0
        self.locals = set()
        init = []
        names = []

        # Var and function declarations belong to this call, including vars
        # inside nested blocks. Nested functions own their own declarations.
        def hoist(node):
            if node.type == "FunctionDeclaration":
                self.scopes[-1][node.id.name] = (node.id.name, "var")
                return
            if node.type in ("ArrowFunctionExpression", "FunctionExpression"):
                return
            if node.type == "VariableDeclaration" and node.kind == "var":
                for d in node.declarations:
                    for name in self.pattern_names(d.id):
                        self.scopes[-1][name] = (name, "var")
            for value in vars(node).values():
                for child in value if isinstance(value, list) else [value]:
                    if getattr(child, "type", None):
                        hoist(child)

        for node in nodes:
            hoist(node)
        for param, name in zip(params, self.parameter_names(params)):
            p = param.left if param.type == "AssignmentPattern" else param
            names.append(name)
            for binding in self.pattern_names(p):
                self.scopes[-1][binding] = binding, "var"
                if p.type != "Identifier":
                    self.locals.add(binding)
            if param.type == "AssignmentPattern":
                assignments = []
                v = self.expr(param.right, assignments)
                init.append(f"if(!_ku_pending && {name}===undefined){{" + "".join(assignments) + f"{name}={v};}}")
            if p.type != "Identifier":
                self.initialize(p, name, init)
        nested = [node for node in nodes if node.type == "FunctionDeclaration"]
        if nested and not top:
            self.fail(
                nested[0],
                "Nested named declarations are unavailable. Use a function expression",
            )
        body = self.statements(nodes)
        declarations = sorted(self.locals - set(names))
        self.locals = previous
        self.temp_count = outer_temps
        return (
            "var _ku_flow=0,_ku_result"
            + ("," + ",".join(declarations) if declarations else "")
            + ";"
            + "".join(init)
            + body
            + ("if(_ku_pending)runtimeFault(3);" if top else "return _ku_result;")
        )

    def lower(self, tree):
        nodes = tree.body

        # The runtime namespace cannot collide with a source binding.
        def names(x):
            if isinstance(x, list):
                for e in x:
                    names(e)
            elif isinstance(x, dict):
                if x.get("type") == "Identifier" and x["name"].startswith(PREFIX):
                    raise ValueError("Identifiers beginning with _ku_ are reserved")
                for v in x.values():
                    names(v)

        names(tree.toDict())
        funcs = [n for n in nodes if n.type == "FunctionDeclaration"]
        self.arities = {n.id.name: len(n.params) for n in funcs}
        # Resolve globals before compiling function bodies, including top-level
        # lexical bindings whose initialization happens after declarations.
        top = self.unit(nodes, top=True)
        code = []
        for n in funcs:
            self.scopes.append({})
            body = self.unit(n.body.body, n.params)
            self.scopes.pop()
            params = self.parameter_names(n.params)
            code.append(f"function {n.id.name}({','.join(params)}){{{body}}}")
        application = "\n".join(code) + "\n" + top
        library = Path(__file__).with_name("modern_runtime.js").read_text()
        # Emit reachable helpers only. Each declaration begins at column zero.
        shared, declarations = helper_declarations(library)
        if any(name in application for name in GAME_MATH.values()):
            _, math_helpers = helper_declarations(Path(__file__).with_name("game_math.js").read_text())
            declarations.update(math_helpers)
        if "_ku_audio(" in application:
            audio_globals, audio = helper_declarations(Path(__file__).with_name("clip_runtime.js").read_text())
            shared += audio_globals
            declarations.update(audio)
            for helper, op in (("_ku_get", 'if (k === "currentTime") return _ku_position(o);'),
                               ("_ku_set", 'if (k === "loop" || k === "currentTime") return _ku_audioSet(o,k,v);')):
                marker = 'if (o.kind === 4)'
                declarations[helper] = declarations[helper].replace(
                    marker, 'if (o._clip !== undefined) { ' + op + ' }\n    ' + marker, 1)
        reached = reachable_helpers(application, declarations)
        if "_ku_audio(" in application:
            reached.update(audio)
        # Games that never enumerate objects keep their original insertion path.
        if "_ku_keys" not in reached:
            declarations["_ku_entry"] = declarations["_ku_entry"].replace("        _ku_recordInsertion(o, e);\n", "")
            reached.discard("_ku_recordInsertion")
        shared += "\n"
        if "_ku_set" in reached or "_ku_packed" in reached:
            shared += "if((toolbox(0,0,0,0)&28672)!==28672)runtimeFault(5);\n"

        return (
            shared
            + "\n".join(p for name, p in declarations.items() if name in reached)
            + "\n"
            + application
        )


def lower_source(source, *, chrome_float32=False, trace_unbound_reads=False):
    directive = DIRECTIVE.match(source)
    if not directive:
        from .game_source import lower_game_source
        return lower_game_source(source)
    import esprima

    try:
        tree = esprima.parseScript(source, loc=True)
    except esprima.Error as error:
        from .compiler import CompileError
        line = error.lineNumber or 0
        raise CompileError(error.message.removeprefix(f"Line {line}: "), line) from error
    if getattr(tree.body[0], "directive", None) != "use ku5p 1":
        from .compiler import CompileError
        raise CompileError("The KU5P version directive must be its own statement", tree.body[0].loc.start.line)
    # A numeric script with only declared vars and native arithmetic already
    # has the requested semantics. Preserve its exact instruction stream.
    if numeric_script(tree.toDict()["body"][1:]):
        return source[directive.end() :]
    return Lowerer(chrome_float32=chrome_float32, trace_unbound_reads=trace_unbound_reads).lower(tree)


def numeric_script(statements):
    declared = set()
    used = set()
    allowed = {
        "VariableDeclaration",
        "VariableDeclarator",
        "ExpressionStatement",
        "ForStatement",
        "WhileStatement",
        "IfStatement",
        "BlockStatement",
        "EmptyStatement",
        "Identifier",
        "Literal",
        "AssignmentExpression",
        "UpdateExpression",
        "BinaryExpression",
        "UnaryExpression",
    }

    def numeric(node):
        if isinstance(node, list):
            return all(numeric(e) for e in node)
        if not isinstance(node, dict):
            return True
        kind = node.get("type")
        if kind not in allowed:
            return False
        if kind == "Literal":
            return type(node.get("value")) in (int, float)
        if kind == "VariableDeclaration" and node["kind"] != "var":
            return False
        if kind == "VariableDeclarator":
            if node["id"]["type"] != "Identifier" or not node.get("init"):
                return False
            declared.add(node["id"]["name"])
        if kind == "Identifier":
            used.add(node["name"])
        if (
            kind in ("AssignmentExpression", "UpdateExpression")
            and node.get("left", node.get("argument", {})).get("type") != "Identifier"
        ):
            return False
        if kind == "BinaryExpression" and node["operator"] not in (
            "+",
            "-",
            "*",
            "<",
            ">",
            "|",
            "&",
            "^",
            "<<",
            ">>",
            ">>>",
        ):
            return False
        if kind == "UnaryExpression" and node["operator"] not in ("-", "~"):
            return False
        return all(
            numeric(v)
            for k, v in node.items()
            if k != "loc" and isinstance(v, (list, dict))
        )

    return numeric(statements) and used <= declared
