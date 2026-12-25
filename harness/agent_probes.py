"""Probe-result handlers extracted from agent.py for readability/debuggability.

`ProbeHandlingMixin` holds the methods that post-process a browser test
`report` dict's model-authored acceptance probes:

  - `_apply_impossible_probe_downgrade_to_report` — demote structurally
    impossible self-probes (read state the code never assigns) to non-gating
    advisories so a behaviorally-correct build is not gated forever.
  - `_probe_shape_key` / `_refresh_probe_error_fields` / `_remove_probe_warnings`
    — small helpers used by the quarantine pipeline.
  - `_handle_probe_eval_errors` — trace / soften / quarantine probes that fail
    at eval time, the all-probes-quarantined ship gate, and the C1
    healthy-harness softening.

These were moved VERBATIM out of `GameAgent` (no behavior change). `GameAgent`
inherits this mixin, so every `self.*` attribute reference (all set in
`GameAgent.__init__`: `self._probe_lint_findings`, `self._probe_eval_error_streak`,
`self._probe_eval_error_shape_streak`, `self._probe_names_ever_passed`,
`self._pending_probe_quarantine_notices`, `self._probes`,
`self._all_probes_quarantined_gate_used`) and helper (`self._trace`) resolves
unchanged through normal MRO lookup.
"""
from __future__ import annotations

import json
import re
from html import unescape
from typing import Any

from agent_helpers import _PROBES_RE, _strip_thinking


P800_POINTER_ACTIONS = ("click", "tap", "drag")
P800_INVALID_SAMPLE = "The planned starting sample must be a non-empty string."


def require_observed_branch(expression):
    """A conditional assertion supplies evidence only when its guarded check runs."""
    import esprima

    if not re.search(r":\s*true\s*\)*\s*$", expression):
        return expression
    try:
        result = esprima.parseScript(f"({expression})", {"range": True}).body[0].expression
    except (esprima.Error, RecursionError):
        return expression
    if (result.type != "ConditionalExpression" or result.alternate.type != "Literal"
            or result.alternate.value is not True or result.consequent.type == "Literal"):
        return expression
    start, end = result.alternate.range
    # Only replace the unconditional success arm. Chrome evaluates the original
    # condition once at the original observation time, including after input.
    unavailable = '(() => { throw new Error("The replay did not reach the condition for this check."); })()'
    return expression[:start - 1] + unavailable + expression[end - 1:]


def grouped_p800_probe(item):
    """Keep one control sequence for all outcomes observed at its end."""
    checks = item["checks"]
    if isinstance(checks, list) and checks:
        terms = []
        for check in checks:
            if not isinstance(check, dict) or check.keys() - {"name", "expr"}:
                break
            expr = check.get("expr")
            if not isinstance(expr, str) or not (expr := unescape(expr.strip()).removesuffix(";").strip()):
                break
            if re.fullmatch(r"\(*\s*(?:true|false)\s*\)*", expr):
                break
            terms.append(f"(({require_observed_branch(expr)}\n) === true)")
        else:
            return {**item, "expr": " && ".join(terms)}
    return {**item, "expr": "undefined", "input_error": "Each grouped check needs a gameplay condition. "
            "Put the shared controls on the group."}


class ProbeHandlingMixin:
    """Probe-result post-processing for GameAgent (see module docstring)."""

    @property
    def _uses_player_sequence(self) -> bool:
        return "player-route" in getattr(self, "_last_plan_nudge_ids", ())

    # Properties whose presence/size is established at init, NOT at
    # runtime — comparisons against them aren't dynamic even when they
    # use `>` / `<`. `state.barrels.length > 0` is "we spawned a
    # barrel", which the game does on iter 1; `c.toDataURL().length >
    # 200` is "the canvas has rendered SOMETHING", true the moment the
    # HUD draws. Excluding these closes the DK trace 20260514_104131
    # false-negative (5/5 'structural-with-floor' probes scored as
    # 40% dynamic, nudge stayed silent on a game where gameplay never
    # advanced).
    _STRUCTURAL_NUMERIC_PROPS = (
        "length", "size", "width", "height", "bytelength",
        "innerwidth", "innerheight", "clientwidth", "clientheight",
        "offsetwidth", "offsetheight",
    )
    _CMP_RE = re.compile(r"(\S+?)\s*([<>]=?)\s*(-?\d+)")
    _CMP_REV_RE = re.compile(r"(-?\d+)\s*([<>]=?)\s*(\S+)")
    # Probes that explicitly try to capture a time-delta — IIFE or
    # ternary patterns that store a `t0` / `before` snapshot and
    # compare later. Genuine dynamic checks; only fire when paired with
    # an explicit time signal (await/setTimeout/etc.) so an `x !== 0`
    # at init doesn't false-positive.

    @staticmethod
    def _is_dynamic_probe(expr: str) -> bool:
        """True if `expr` verifies behavior over time, not just existence.

        Heuristic (no LLM call — this is a regex problem, not a
        reasoning problem; weak models can't reliably self-critique
        their own probe list per TACL 2024 / arXiv 2411.17501).

        Dynamic signals (each is sufficient):
          - awaits or returns a Promise (`await`, `.then(`, `Promise.`)
          - references a timer / clock (`setTimeout`, `setInterval`,
            `requestAnimationFrame`, `performance.now`, `Date.now`)
          - reads canvas state via getImageData (the resulting pixel
            array is genuine runtime state, not a `.length` check)
          - compares against a NON-ZERO numeric threshold AND the LHS
            isn't a known structural property (.length / .size /
            .width / .height etc.)

        Structural-only (returns False):
          - `!!window.state`, `typeof X === 'object'`
          - `X.length > 0`, `X.length > 200`, `width > 0` (existence
            with a floor; true at init for any rendered game)
          - `state.player.x > 0` — at init most games have positive
            starting coordinates; "non-zero" doesn't mean "moved"
          - bare delta-marker identifiers (`prev`, `t0`, `lastFire`)
            — too many false positives like `lastFireTime > 0` which
            just means "fired at init"

        DK trace 20260514_104131 pin: the five probes (`canvas_exists`,
        `player_state`, `barrels_active`, `score_visible`,
        `game_not_blank`) ALL classify as structural under this rule,
        so the nudge fires.
        """
        if not expr:
            return False
        e = expr.strip()
        low = e.lower()
        # 1. Awaits / promises — only way a probe can actually wait.
        if "await " in e or ".then(" in e or "promise." in low:
            return True
        # 2. Timers / clocks — the probe is taking a time-delta.
        for tok in (
            "settimeout", "setinterval", "requestanimationframe",
            "performance.now", "date.now",
        ):
            if tok in low:
                return True
        # 3. Canvas pixel read — getImageData returns runtime state.
        # Exclude `getImageData(...).data.length` (still a presence
        # check on the returned typed array).
        if "getimagedata" in low and ".data.length" not in low:
            return True
        # 4. Numeric comparison against a non-trivial threshold (|N| >=
        # 1) where the LHS isn't a structural-presence property.
        def _is_structural_lhs(lhs: str) -> bool:
            low_lhs = lhs.lower()
            for prop in ProbeHandlingMixin._STRUCTURAL_NUMERIC_PROPS:
                if "." + prop in low_lhs:
                    return True
            return False

        for m in ProbeHandlingMixin._CMP_RE.finditer(e):
            lhs = m.group(1)
            threshold = int(m.group(3))
            if threshold == 0:
                continue
            if _is_structural_lhs(lhs):
                continue
            return True
        for m in ProbeHandlingMixin._CMP_REV_RE.finditer(e):
            rhs = m.group(3)
            threshold = int(m.group(1))
            if threshold == 0:
                continue
            if _is_structural_lhs(rhs):
                continue
            return True
        return False

    @staticmethod
    def _classify_probes_dynamic(probes: list[dict]) -> dict:
        """Bulk-classify probes into structural vs dynamic.

        Returns {"dynamic": [names], "structural": [names], "ratio": float}
        where ratio is dynamic_count / total (0.0 when probes is empty).
        """
        if not probes:
            return {"dynamic": [], "structural": [], "ratio": 0.0}
        dyn: list[str] = []
        struct: list[str] = []
        for p in probes:
            name = str(p.get("name", "?"))
            expr = str(p.get("expr", ""))
            if ProbeHandlingMixin._is_dynamic_probe(expr):
                dyn.append(name)
            else:
                struct.append(name)
        total = len(dyn) + len(struct)
        return {
            "dynamic": dyn,
            "structural": struct,
            "ratio": (len(dyn) / total) if total else 0.0,
        }

    # Pattern 1: probe binds a local `const x0 = …` (or `let`/`var`), then
    # immediately returns a literal `true`/`false` without ever reading
    # x0 again. The temp binding is wasted; the probe is tautological.
    # Donkey-kong trace 20260516_142445 iter 1 `mario_moves`:
    #   `(()=>{const x0=s.player.x; setTimeout(()=>{}, 100); return true;})()`
    # Pattern 2: probe asserts `typeof obj.NAME === 'undefined'` (or the
    # short form `obj.NAME === undefined`) and returns false on that
    # path, but `obj.NAME` is never assigned anywhere in the game body.
    # That check is permanently true → probe always returns false →
    # zero signal. Donkey-kong trace 20260516_124628 iter 1 `barrels_move`:
    #   `if (typeof b.x0 === 'undefined') return false; …`  (b.x0 is
    #   never assigned).
    # The undefined-property check needs the on-disk HTML, so it runs
    # later — at materialize time, not at probe-parse time. The
    # tautological-temp check is purely structural and runs immediately.
    # Match: `const NAME = …;` followed (eventually) by `return <literal>`.
    # The `.*?` is lazy so we don't span over an outer return that
    # belongs to a different function body. We accept newlines (DOTALL)
    # and braces inside (e.g. an inner `setTimeout(()=>{})`) because
    # the "is the temp dead?" check below uses `expr.count(temp_name)`
    # to confirm the binding is actually unused.
    _PROBE_TAUTOLOGY_RE = re.compile(
        r"(?:const|let|var)\s+(\w+)\s*=\s*[^;]+;"
        r".*?return\s+(?:true|false|0|1)\s*;",
        re.IGNORECASE | re.DOTALL,
    )

    # MK trace 20260517_220025 fix. Iter 2 probe:
    #   (()=>{try{const s=window.state; if(!s)return false;
    #          return s.cpuPunchFlipped===true;}catch(e){return false;}})()
    # was bait — the SAME iter's patch added `cpuPunchFlipped: true`
    # to state.reset(), so the probe trivially passed without
    # verifying the actual draw transform. Detect this shape so the
    # next user-turn fix prompt surfaces the bait. The probe-side
    # pattern matches any `<ident>.<prop> === true|false` shape (the
    # probe in the MK trace used `s.X` where `s` was a local alias
    # for `window.state`). False-positive risk is bounded by the
    # second-pass check that `<prop>` was also assigned to a literal
    # boolean by the same iter's patch.
    _PROBE_BAIT_PROP_RE = re.compile(
        r"\b\w+\.(\w+)\s*===\s*(?:true|false)\b",
        re.IGNORECASE,
    )
    # Inline constant assignment matchers — both object-literal
    # (`cpuPunchFlipped: true`) and statement (`state.X = true`,
    # `window.X = true`) forms. Conservative on purpose: we only
    # match LITERAL true/false to flag the exact bait shape.
    _PROBE_BAIT_OBJLIT_RE = re.compile(
        r"\b(\w+)\s*:\s*(?:true|false)\b",
        re.IGNORECASE,
    )
    _PROBE_BAIT_ASSIGN_RE = re.compile(
        r"(?:state|window|self|globalThis)\.(\w+)\s*=\s*(?:true|false)\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _probes_baited_by_patches(
        probes: list[dict], applied_replaces: list[str],
    ) -> list[dict]:
        """Detect probes whose only assertion is `state.X === true|false`
        when the SAME iter's applied patch also writes that exact flag
        as a literal constant. Returns the same `{name, kind, message}`
        shape as `_lint_probes`. MK trace 20260517_220025 iter 2 is
        the case study: a probe checked `state.cpuPunchFlipped===true`
        while the patch added `cpuPunchFlipped: true` to reset() — the
        probe passed without actually testing the rendered flip.

        Conservative: requires LITERAL true/false on both sides, and
        only flags when the same property name appears in BOTH the
        probe expr and a REPLACE constant assignment. False positives
        would noisily lint legitimate flag checks; false negatives
        keep the existing behavior.
        """
        if not probes or not applied_replaces:
            return []
        # Build the set of property names assigned to a literal
        # boolean by the applied patches.
        assigned_to_bool: set[str] = set()
        for replace_text in applied_replaces:
            if not isinstance(replace_text, str) or not replace_text:
                continue
            for m in ProbeHandlingMixin._PROBE_BAIT_OBJLIT_RE.finditer(replace_text):
                assigned_to_bool.add(m.group(1))
            for m in ProbeHandlingMixin._PROBE_BAIT_ASSIGN_RE.finditer(replace_text):
                assigned_to_bool.add(m.group(1))
        if not assigned_to_bool:
            return []
        findings: list[dict] = []
        for p in probes:
            name = str(p.get("name", "?"))
            expr = str(p.get("expr", ""))
            if not expr:
                continue
            for m in ProbeHandlingMixin._PROBE_BAIT_PROP_RE.finditer(expr):
                prop = m.group(1)
                if prop in assigned_to_bool:
                    findings.append({
                        "name": name,
                        "kind": "probe_bait_flag",
                        "message": (
                            f"probe `{name}` checks "
                            f"`{prop} === true|false` but the same "
                            f"iter's patch sets `{prop}` to a literal "
                            f"boolean — the probe passes without "
                            f"verifying the actual behavior. Replace "
                            f"the flag check with a draw-path / DOM / "
                            f"canvas-state assertion that fails when "
                            f"the visual change is missing."
                        ),
                    })
                    break
        return findings

    @staticmethod
    def _lint_probes(probes: list[dict]) -> list[dict]:
        """Return a list of `{name, kind, message}` lint findings for
        probes that pass JSON parse but are structurally tautological.

        Catches the donkey-kong 20260516_142445 `mario_moves` shape —
        the probe binds a `const x0` then returns `true` without ever
        comparing against x0. The setTimeout callback is empty, so the
        probe provides no behavioral signal.
        """
        from tools import fragile_collection_growth_probe

        findings: list[dict] = []
        probe_names = {
            str(p.get("name", "")).strip()
            for p in probes
            if str(p.get("name", "")).strip()
        }
        for p in probes:
            name = str(p.get("name", "?"))
            expr = str(p.get("expr", ""))
            if not expr:
                continue
            # Cross-probe reference (BATTLEZ3: canvas_640 is not defined) —
            # a probe's expr must not treat another probe's NAME as a JS
            # global. Flag at Phase A so the plan re-stream can rewrite.
            for other in probe_names:
                if other == name or len(other) < 4:
                    continue
                if re.search(rf"\b{re.escape(other)}\b", expr):
                    findings.append({
                        "name": name,
                        "kind": "cross_probe_name_reference",
                        "message": (
                            f"probe `{name}` references `{other}` which is "
                            "another probe's NAME, not a JS global — that "
                            "identifier will be undefined at runtime. Inline "
                            "the check or read window.state / DOM directly."
                        ),
                    })
                    break
            m = ProbeHandlingMixin._PROBE_TAUTOLOGY_RE.search(expr)
            if m:
                temp_name = m.group(1)
                # Confirm the temp is referenced ONLY in its declaration:
                # split on the temp name; if there's only one occurrence
                # left after stripping the decl prefix, the temp is dead.
                if expr.count(temp_name) <= 1:
                    findings.append({
                        "name": name,
                        "kind": "tautological_constant_return",
                        "message": (
                            f"probe `{name}` binds `{temp_name}` but "
                            f"never reads it again before returning a "
                            f"constant — the probe always returns the "
                            f"same value regardless of game behavior."
                        ),
                    })
            if re.search(r"\bstate\.scene\s*>=\s*1\b", expr):
                findings.append({
                    "name": name,
                    "kind": "fragile_initial_scene_index",
                    "message": (
                        f"probe `{name}` requires `state.scene >= 1`; "
                        "most scene arrays are zero-indexed and start at "
                        "scene 0, so this probe can force a bad state hack. "
                        "Prefer `typeof state.scene === 'number'` and test "
                        "progression after dispatching input."
                    ),
                })
            # Initial-state-equality trap (trace 20260613_213711, Opus 4.8):
            # a probe asserting `state.<counter> === 0` samples AFTER the
            # harness input smoke test has already fired keys — in a QTE /
            # reaction game those keys legitimately advance the counter, so
            # the probe reads e.g. room 2 and fails. The probe is frozen once
            # accepted, so the model can only fix it by contorting gameplay
            # (it added a `started` gate that swallowed real input for 4
            # iters). Catch it at Phase A — before the probe freezes — unless
            # the expr resets first so it samples a fresh initial state.
            counter_eq0 = re.search(
                r"\bstate\.(room|scene|level|stage)\s*===?\s*0\b", expr
            )
            if counter_eq0 and "reset(" not in expr:
                counter = counter_eq0.group(1)
                findings.append({
                    "name": name,
                    "kind": "fragile_initial_state_equality",
                    "message": (
                        f"probe `{name}` asserts `state.{counter} === 0`, "
                        "but the harness input smoke test fires control keys "
                        "BEFORE probes run — in a timed/QTE game those keys "
                        "may already have advanced the counter. Put the game in the "
                        "required starting state through its normal controls, then "
                        "replay the action and assert its expected result. For restart, "
                        "first make progress, use the visible restart control, and "
                        "verify the intended initial state."
                    ),
                })
            # run_16 bullet-hell: `const b0=state.bullets.length; await 1500ms;
            # return length>b0` fails at steady-state (94 live bullets, cull =
            # spawn). Require length>=N or a totalSpawned/fired counter instead.
            if fragile_collection_growth_probe(expr):
                findings.append({
                    "name": name,
                    "kind": "fragile_length_growth_probe",
                    "message": (
                        f"probe `{name}` captures an array `.length`, waits, then "
                        "requires growth. Culled arrays (bullets/particles) often "
                        "stay flat at steady-state even when spawning correctly. "
                        "Prefer `state.bullets.length >= 8` or assert a "
                        "`totalSpawned`/`fired` counter increases."
                    ),
                })
        return findings

    @staticmethod
    def _lint_probe_syntax(probes: list[dict]) -> list[dict]:
        """Catch unparseable probe expr at Phase A (run_vlm10 OutRun).

        Model-authored async probes with a missing `)` burn iter 1 before
        Chromium ever runs — syntax-check here and re-prompt the plan once.

        run_13: also catch bracket imbalance before the node check (Solitaire /
        SimCity truncated probes) — works even when node is unavailable.
        """
        import subprocess

        from tools import _bracket_imbalance, probe_state_write

        findings: list[dict] = []
        for p in probes:
            name = str(p.get("name") or "?")
            expr = str(p.get("expr") or "").strip()
            if not expr:
                continue
            if problem := probe_state_write(expr):
                findings.append({"name": name, "kind": "probe_state_write",
                                 "message": f"probe {name}: {problem}"})
                continue
            # Fast path: unbalanced (), [], {} — same micro-probe helper.
            imb = _bracket_imbalance(expr)
            bad_br = {k: v for k, v in imb.items() if v != 0}
            if bad_br:
                findings.append({
                    "name": name,
                    "kind": "syntax_error",
                    "message": (
                        f"probe `{name}` has unbalanced brackets "
                        f"{bad_br} — re-emit a complete balanced expr"
                    ),
                })
                continue
            js = (
                "try { new Function(" + json.dumps(expr) + "); } "
                "catch (e) { console.error(String(e.message||e)); "
                "process.exit(1); }"
            )
            try:
                r = subprocess.run(
                    ["node", "-e", js],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
            except FileNotFoundError:
                return findings
            except Exception as e:
                findings.append({
                    "name": name,
                    "kind": "syntax_check_error",
                    "message": f"probe `{name}` syntax check failed: {e}",
                })
                continue
            if r.returncode != 0:
                err = (r.stderr or r.stdout or "syntax error").strip()[:200]
                findings.append({
                    "name": name,
                    "kind": "syntax_error",
                    "message": (
                        f"probe `{name}` has a JavaScript syntax error: "
                        f"{err}"
                    ),
                })
        return findings

    @staticmethod
    def _probes_referencing_unassigned_props(
        probes: list[dict], html: str,
    ) -> list[dict]:
        """For each probe, find `obj.PROP` accesses where PROP is never
        assigned anywhere in `html`. Returns the same `{name, kind,
        message}` shape as `_lint_probes`.

        Catches the donkey-kong 20260516_124628 `barrels_move` shape:
        the probe gates on `b.x0` but the game code never sets `b.x0`,
        so the probe trivially returns false. The check is permissive —
        only properties that look like real game-state names (≥ 2 chars,
        not a reserved word, not a built-in property) are checked, to
        avoid flagging legitimate property reads on DOM / built-in
        objects.
        """
        if not probes or not html:
            return []
        # Cheap negation: skip if the HTML body is too small to contain
        # any real game state. The check below assumes a parseable script.
        if "<script" not in html.lower():
            return []
        findings: list[dict] = []
        # Properties to never flag: DOM, canvas, common built-ins. If a
        # probe accesses `c.width` and the HTML never says `c.width = X`,
        # that's fine — `width` is a DOM property of the canvas element.
        _IGNORE = {
            "length", "size", "width", "height", "x", "y", "left", "top",
            "right", "bottom", "data", "value", "textContent",
            "innerText", "innerHTML", "style", "className", "id", "name",
            "parent", "child", "next", "prev", "node", "type", "kind",
            # CSSOM / layout reads (DOOM3DF3 weapon_overlay_visible FP:
            # getComputedStyle(w).visibility flagged as unassigned).
            "visibility", "display", "opacity", "transform",
        }
        # Receiver is a DOM/CSS API result — never flag the CSSOM property.
        _DOM_CSS_RECEIVER_RE = re.compile(
            r"(?:getComputedStyle|getBoundingClientRect)\s*\([^)]*\)\s*\.\s*$"
            r"|\.style\s*\.\s*$"
        )
        # Extract candidate property *accesses* (not method *calls*).
        # Negative lookahead `(?!\s*\()` skips `obj.method(args)` —
        # methods aren't assignable state, so flagging them as
        # "unassigned" produces false positives (e.g. `obj.toString`,
        # `document.querySelector`). Method-call hallucinations are
        # caught by the separate API-allowlist micro-probe in tools.py.
        prop_re = re.compile(
            r"\b\w+\.([A-Za-z_$][\w$]*)\b(?!\s*\()"
        )
        # Build the assignment set ONCE per HTML — assignments look like
        # `obj.prop =`, `obj.prop +=`, `obj.prop:` (object literal),
        # `prop:` inside object literals at all depths.
        # Conservatively, scan for both patterns.
        assigned: set[str] = set()
        for m in re.finditer(
            r"\.([A-Za-z_$][\w$]*)\s*(?:=|\+=|-=|\*=|/=)(?!=)",
            html,
        ):
            assigned.add(m.group(1))
        # Object-literal entries: `name:` at line start or after `,` /
        # `{` / `(`. This is a loose match (catches some non-assignments
        # like ternary labels) which is FINE — false negatives (skipping
        # a real warning) are cheaper than false positives.
        for m in re.finditer(
            r"(?:[,{(\n]\s*|^\s*)([A-Za-z_$][\w$]*)\s*:",
            html,
        ):
            assigned.add(m.group(1))
        # ES6 object-literal shorthand: `const platforms = []; const state = { ..., platforms, ladders };`
        # Intersect with declared JS identifiers so genuinely unassigned probe reads
        # are still flagged while valid shorthand properties stop firing false positives
        # (DONKEYK2 20261128: `platforms` flagged on every iter).
        declared = {
            m.group(1)
            for m in re.finditer(
                r"\b(?:const|let|var|function)\s+([A-Za-z_$][\w$]*)\b",
                html,
            )
        }
        if declared:
            for m in re.finditer(
                r"(?:[{,]\s*)([A-Za-z_$][\w$]*)(?=\s*[,}])",
                html,
            ):
                if m.group(1) in declared:
                    assigned.add(m.group(1))
        for p in probes:
            name = str(p.get("name", "?"))
            # Recipe-injected auto_* probes are alias-tolerant by design
            # (e.g. s.floors||s.ground, return true when absent) — the
            # model cannot fix them; skip to avoid misleading fix coaching.
            if name.startswith("auto_"):
                continue
            expr = str(p.get("expr", ""))
            if not expr:
                continue
            missing: set[str] = set()
            for m in prop_re.finditer(expr):
                prop = m.group(1)
                # DOM properties are supplied by the browser. Keep checking
                # similarly named fields on the game's own state objects.
                if m.group(0) in {"document.body", "document.head", "document.documentElement"}:
                    continue
                if prop in _IGNORE or prop.startswith("_"):
                    continue
                # Skip CSSOM / layout reads off DOM APIs (DOOM3DF3:
                # getComputedStyle(w).visibility → false unassigned lint).
                if _DOM_CSS_RECEIVER_RE.search(expr[:m.start()]):
                    continue
                # The probe accesses obj.prop; if `prop` is never
                # assigned anywhere in the file, flag it.
                if prop not in assigned:
                    missing.add(prop)
            if missing:
                sample = ", ".join(f"`{p}`" for p in sorted(missing)[:3])
                findings.append({
                    "name": name,
                    "kind": "unassigned_property_read",
                    "message": (
                        f"probe `{name}` reads {sample} but the game "
                        f"code never assigns those properties — the "
                        f"probe will trivially fail (or short-circuit "
                        f"return) regardless of game behavior. Prefer "
                        f"fixing the probe to read real runtime state; "
                        f"do not add a constant pass-flag assignment "
                        f"unless it is genuinely updated by gameplay."
                    ),
                })
        return findings

    @staticmethod
    def _extract_probes(reply: str, *, include_controls: bool = False) -> list[dict]:
        """Pull a JSON list-of-{name,expr} out of <probes>...</probes>.

        Tolerant: accepts either a JSON list of objects, or a list of
        plain strings (treated as `expr`, with name auto-assigned). Bad
        JSON returns []; the agent shouldn't ever crash on a probe parse
        failure since universal probes still cover the basics.
        """
        reply = _strip_thinking(reply)
        m = _PROBES_RE.search(reply)
        if not m and include_controls:
            # A model can finish the JSON array and stop before the closing tag.
            # The same parser below still requires one complete JSON document.
            m = _PROBES_RE.search(reply + "</probes>")
        if not m:
            return []
        body = m.group(1).strip()
        # Strip a fenced ```json``` if present.
        body = re.sub(r"^```(?:json|JSON)?\s*\n", "", body)
        body = re.sub(r"\n?```$", "", body).strip()

        def probe_object(pairs):
            parsed = dict(pairs)
            if "before" in parsed or "expr" not in parsed:
                return parsed
            expressions = [value for key, value in pairs if key == "expr"]
            if (len(expressions) == 2 and all(isinstance(value, str) for value in expressions)
                    and re.search(r"(?<![\w$.])before\b", expressions[1])
                    and not re.search(r"(?<![\w$.])before\b", expressions[0])):
                parsed["before"] = expressions[0]
            return parsed

        try:
            obj = json.loads(body, object_pairs_hook=probe_object if include_controls else None)
        except Exception:
            return []
        out: list[dict] = []
        if isinstance(obj, list):
            for i, item in enumerate(obj, 1):
                if include_controls and isinstance(item, dict) and "checks" in item and "expr" not in item:
                    item = grouped_p800_probe(item)
                if isinstance(item, dict) and item.get("expr"):
                    out.append({
                        "name": str(item.get("name") or f"probe_{i}")[:60],
                        "expr": str(item["expr"]),
                    })
                    if include_controls:
                        malformed = []
                        if isinstance(item.get("action"), dict):
                            if {"input", "inputs", "control", "controls", "key", "type_from",
                                    *P800_POINTER_ACTIONS}.intersection(item):
                                malformed.append("conflicting actions")
                            else:
                                item = {**item, "input": item["action"]}
                        # One timed action can be nested under inputs. Preserve both
                        # waits and reject ambiguous or multi-action wrappers.
                        actions = item.get("inputs")
                        if (isinstance(actions, list) and len(actions) == 1 and isinstance(actions[0], dict)
                                and not {"input", "controls", "key", "wait_until", "wait_after_input",
                                         *P800_POINTER_ACTIONS, "type_from"}.intersection(item)):
                            act = actions[0]
                            kind = act.get("type")
                            field = "controls" if kind == "key" else "at"
                            if (kind in ("click", "tap", "drag", "key") and field in act
                                    and act.keys() <= {"type", field, "wait_until", "wait_after_input"}):
                                item = {**item, ("controls" if field == "controls" else kind): act[field]}
                                del item["inputs"]
                                for wait in ("wait_until", "wait_after_input"):
                                    if wait in act:
                                        item[wait] = act[wait]
                        if "input" in item and not isinstance(item["input"], dict):
                            malformed.append("input")
                        if isinstance(action := item.get("input"), dict):
                            fields = ("controls", "inputs", "key", "frames", *P800_POINTER_ACTIONS, "type_from",
                                      "wait_until", "wait_after_input", "wait_frames")
                            malformed.extend(sorted(action.keys() - set(fields) - {"keys", "expr"}))
                            if "frames" in action and not {"keys", "key", "controls", "inputs", *P800_POINTER_ACTIONS,
                                                           "type_from"} & action.keys():
                                malformed.append("frames without an action")
                            if "keys" in action and not {"controls", "inputs", "key"} & (action.keys() | item.keys()):
                                keys = action["keys"]
                                # A flat timed sequence includes frame counts. A chord
                                # contains only key names and shares one duration.
                                if (isinstance(keys, list) and keys and len(keys) % 2 == 0
                                        and "frames" not in action
                                        and all(type(n) is int and n > 0 for n in keys[1::2])):
                                    controls = keys
                                else:
                                    controls = {"keys": keys, "frames": action.get("frames", 1)}
                                action = {**action, "controls": controls}
                            item = {**{field: action[field] for field in fields if field in action}, **item}
                        if isinstance(action := item.get("control"), dict):
                            fields = ("key", "frames", *P800_POINTER_ACTIONS, "wait_frames")
                            if "key" in action and action["key"] is None and "frames" in action:
                                action = {**action, "wait_frames": action["frames"]}
                            item = {**{field: action[field] for field in fields if field in action}, **item}
                        if not any(field in item for field in ("controls", "inputs", "key", *P800_POINTER_ACTIONS, "type_from")):
                            expression = out[-1]["expr"].strip()
                            key_step = r"""\{\s*key:\s*(?P<quote>['"])(?P<key>[^'"\\\r\n]+)(?P=quote),\s*frames:\s*(?P<frames>[1-9]\d{0,5})\s*\}"""
                            control = re.fullmatch(r"\(controls:\s*" + key_step + r"\),\s*(?P<result>.+)", expression, re.S)
                            if control is None:
                                control = re.fullmatch(r"\(controls:\s*\[\s*" + key_step + r"\s*\],\s*(?P<result>.+)\)",
                                                       expression, re.S)
                            if control:
                                item = {**item, "controls": [control["key"], int(control["frames"])]}
                                out[-1]["expr"] = control["result"]
                            elif click := re.fullmatch(r"\(click:\s*\{\s*x:\s*(\d+),\s*y:\s*(\d+)\s*\},\s*(.+)\)",
                                                       expression, re.S):
                                item = {**item, "click": [int(click[1]), int(click[2])]}
                                out[-1]["expr"] = click[3]
                        before = item.get("before")
                        if isinstance(before, dict) and len(before) == 1 and "wait_until" not in item:
                            label, start = next(iter(before.items()))
                            comparison = re.fullmatch(
                                r"((?:window\.)?state(?:\.\w+)+)\s*[<>]=?\s*-?\d+(?:\.\d+)?",
                                out[-1]["expr"].strip(),
                            )
                            if comparison and comparison[1].rsplit(".", 1)[-1] == label and type(start) is int:
                                # A literal opening coordinate is a prerequisite for this movement check.
                                item = {**item, "wait_until": f"{comparison[1]} === {start}"}
                                before = None
                        if isinstance(before, dict) and before and all(
                            re.fullmatch(r"(?:window\.)?state(?:\.\w+|\[\d+\])+", field)
                            and re.search(rf"\bbefore\[\s*(['\"]){re.escape(field)}\1\s*\]", out[-1]["expr"])
                            for field in before
                        ):
                            before = "({" + ", ".join(f"{json.dumps(field)}: {field}" for field in before) + "})"
                        elif isinstance(before, dict) and before and all(
                            re.fullmatch(r"[A-Za-z_$][\w$]*", label) and label != "__proto__"
                            and isinstance(field, str)
                            and re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[\d+\])*", field)
                            for label, field in before.items()
                        ):
                            checks = " ".join(str(item.get(k, "")) for k in ("expr", "wait_until", "wait_after_input"))
                            if (all(re.fullmatch(r"(?:window\.)?state(?:\.\w+|\[\d+\])+", field) for field in before.values())
                                    or any(re.search(rf"\bbefore\s*\.\s*{re.escape(label)}(?![\w$])", checks)
                                           for label in before)):
                                fields = ", ".join(f"{json.dumps(label)}: {field}" for label, field in before.items())
                                # Missing fields must stop the replay before it sends the player's input.
                                before = "((s) => Object.values(s).includes(undefined) ? undefined : s)({" + fields + "})"
                        if isinstance(before, str) and before.strip():
                            out[-1]["before"] = before
                        def screen_point(point):
                            return (isinstance(point, list) and len(point) == 2
                                    and all(type(n) in (int, float) for n in point)
                                    and 0 <= point[0] < 800 and 0 <= point[1] < 600)

                        def point_list(point):
                            return [point.get("x"), point.get("y")] if isinstance(point, dict) else point

                        key_names = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp",
                                     "down": "ArrowDown", "space": "Space", "spacebar": "Space", "null": None}

                        def replay_step(step):
                            if not isinstance(step, str):
                                return step
                            if step == "wait_frames":
                                return None
                            action, separator, path = step.partition("@")
                            if separator and action in ("click", "drag"):
                                points = path.split("->")
                                if (len(points) != (2 if action == "drag" else 1)
                                        or not all(re.fullmatch(r"[0-9]{1,3},[0-9]{1,3}", p) for p in points)):
                                    return ""
                                coordinates = [list(map(int, p.split(","))) for p in points]
                                return {action: coordinates if action == "drag" else coordinates[0]}
                            return key_names.get(step.casefold(), step or None)

                        def compound_step(step):
                            if not isinstance(step, dict):
                                return None
                            if step.keys() == {"keys"} and isinstance(keys := step["keys"], list):
                                if keys and all(isinstance(key, str) and key and key.casefold() not in
                                                (*P800_POINTER_ACTIONS, "null", "key", "type_from") for key in keys):
                                    normalized = [key_names.get(key.casefold(), key) for key in keys]
                                    if len(set(normalized)) == len(normalized):
                                        return {"keys": normalized}
                            if step.keys() == {"type", "x", "y"} and step["type"] in ("click", "tap"):
                                point = [step["x"], step["y"]]
                                return {step["type"]: point} if screen_point(point) else None
                            for point_action in ("click", "tap"):
                                if step.keys() == {point_action} and screen_point(point := point_list(step[point_action])):
                                    return {point_action: point}
                            if step.keys() == {"drag"}:
                                points = step["drag"]
                                if isinstance(points, dict):
                                    points = [point_list(points.get("from")), point_list(points.get("to"))]
                                if isinstance(points, list) and len(points) == 2 and all(map(screen_point, points)):
                                    return {"drag": points}
                            return None

                        for point_action in ("click", "tap"):
                            if screen_point(point := point_list(item.get(point_action))):
                                out[-1][point_action] = point
                        drag = item.get("drag")
                        if isinstance(drag, list) and len(drag) == 4:
                            drag = [drag[:2], drag[2:]]
                        if isinstance(drag, list) and len(drag) == 2 and all(map(screen_point, drag)):
                            out[-1]["drag"] = drag
                        for field in ("wait_until", "wait_after_input"):
                            if isinstance(item.get(field), str) and item[field].strip():
                                out[-1][field] = item[field]
                        if type(item.get("wait_frames")) is int and item["wait_frames"] >= 0:
                            out[-1]["wait_frames"] = item["wait_frames"]
                        elif type(item.get("wait_after_input")) is int and item["wait_after_input"] >= 0:
                            out[-1]["wait_frames"] = item["wait_after_input"]
                        if isinstance(item.get("type_from"), str) and item["type_from"].strip():
                            out[-1]["type_from"] = item["type_from"]
                        control_field = next((field for field in ("controls", "inputs") if field in item), None)
                        controls = item.get(control_field)
                        if control_field is None and item.get("key") is not None:
                            control_field = "key"
                            controls = [item["key"], item.get("frames", 1)]
                        if isinstance(controls, dict) and "frames" in controls:
                            if "key" in controls:
                                controls = [controls["key"], controls["frames"]]
                            elif isinstance(keys := controls.get("keys"), list) and len(keys) <= 1:
                                controls = [next(iter(keys), None), controls["frames"]]
                            elif "keys" in controls:
                                controls = [{"keys": controls["keys"]}, controls["frames"]]
                        elif isinstance(controls, dict) and "key" in controls:
                            wait = controls.get("wait_frames")
                            if type(wait) is int and wait >= 0:
                                out[-1].setdefault("wait_frames", wait)
                                if controls["key"] is None:
                                    control_field = None
                                    controls = None
                                else:
                                    controls = [controls["key"], 1]
                        if isinstance(controls, list) and controls and all(isinstance(s, (list, dict)) for s in controls):
                            # Each step may use its own spelling. Validate the whole sequence
                            # before replacing it, so a bad step never drops later input.
                            steps = []
                            for step in controls:
                                if isinstance(step, dict) and step.keys() == {"controls"} and isinstance(step["controls"], list):
                                    step = step["controls"]
                                if isinstance(step, list):
                                    if len(step) == 4 and step[0] in ("click", "tap") and screen_point(step[1:3]):
                                        step = [{step[0]: step[1:3]}, step[3]]
                                    if not step or len(step) % 2:
                                        break
                                    steps.extend(step)
                                elif action := compound_step(step):
                                    steps.extend((action, 1))
                                elif "frames" in step and (action := compound_step(
                                    {k: v for k, v in step.items() if k != "frames"}
                                )):
                                    steps.extend((action, step["frames"]))
                                elif step.keys() == {"wait_frames"}:
                                    steps.extend((None, step["wait_frames"]))
                                elif step.keys() == {"key", "frames"}:
                                    steps.extend((step["key"], step["frames"]))
                                else:
                                    break
                            else:
                                controls = steps
                        # Local planners also put pointer coordinates in the action list.
                        if isinstance(controls, list) and controls[:1] == ["click"]:
                            point = controls[1] if len(controls) == 2 else controls[1:]
                        elif (isinstance(controls, list) and len(controls) == 2
                              and isinstance(controls[0], dict) and controls[1] is None):
                            point = [controls[0].get("x"), controls[0].get("y")]
                        else:
                            point = None
                        has_pointer_action = any(field in item for field in P800_POINTER_ACTIONS)
                        if screen_point(point) and not has_pointer_action:
                            out[-1]["click"] = point
                            control_field = None
                            controls = None
                        elif (isinstance(controls, list) and len(controls) >= 2
                              and len(controls) % 2 == 0 and screen_point(controls[0])
                              and all(key is None for key in controls[2::2])
                              and all(type(frames) is int and frames >= 1 for frames in controls[1::2])
                              and not has_pointer_action):
                            out[-1]["click"] = controls[0]
                            controls = [None, *controls[1:]]
                        if (isinstance(controls, list) and len(controls) > 2 and type(controls[-1]) is int
                                and all(isinstance(k, str) and k for k in controls[:-1])):
                            controls = [part for key in controls[:-1] for part in (key, controls[-1])]
                        if isinstance(controls, list) and (not controls or (
                            controls[0] in P800_POINTER_ACTIONS and controls[0] in out[-1]
                            and all(value is None for value in controls[1:])
                        )):
                            control_field, controls = None, None
                        if isinstance(controls, list) and any(value is None for value in controls[1::2]):
                            # Compact taps in model replies use [key, null, idle frames].
                            steps = []
                            index = 0
                            while index + 1 < len(controls):
                                action, frames = controls[index:index + 2]
                                if type(frames) is int:
                                    steps.extend((action, frames))
                                    index += 2
                                elif isinstance(action, str) and action and frames is None:
                                    if index + 2 < len(controls) and type(controls[index + 2]) is int:
                                        steps.extend((action, 1, None, controls[index + 2]))
                                        index += 3
                                    elif index + 2 == len(controls) and out[-1].get("wait_frames", 0) > 0:
                                        steps.extend((action, 1))
                                        index += 2
                                    else:
                                        break
                                else:
                                    break
                            if index == len(controls):
                                controls = steps
                        if isinstance(controls, list) and len(controls) % 2 == 0:
                            controls = controls.copy()
                            controls[::2] = [replay_step(step) for step in controls[::2]]
                        if (isinstance(controls, list) and controls and len(controls) % 2 == 0
                                and all(k is None or (isinstance(k, str) and k and k.casefold() not in (*P800_POINTER_ACTIONS, "key", "type_from"))
                                        or compound_step(k)
                                        for k in controls[::2])
                                and all(type(n) is int and n >= 1 for n in controls[1::2])):
                            controls[::2] = [compound_step(key) if isinstance(key, dict) else key for key in controls[::2]]
                            out[-1]["controls"] = controls
                        malformed.extend(k for k in P800_POINTER_ACTIONS if k in item and k not in out[-1])
                        if control_field and "controls" not in out[-1]:
                            malformed.append(control_field)
                        if malformed:
                            out[-1]["input_error"] = "Invalid " + ", ".join(malformed) + " in the planned player action."
                        elif before is not None and "before" not in out[-1]:
                            out[-1]["input_error"] = P800_INVALID_SAMPLE
                        elif isinstance(item.get("input_error"), str) and item["input_error"].strip():
                            out[-1]["input_error"] = item["input_error"]
                elif isinstance(item, str):
                    out.append({"name": f"probe_{i}", "expr": item})
        return out if include_controls else out[:8]

    def _eligible_probe_only_replacements(self, proposed: list[dict]) -> dict[str, dict]:
        if not proposed or not self._current_file:
            return {}
        protected = {"auto_no_missing_asset_placeholders", *self._active_visual_playtest_auto_probes}
        model_probes = [
            probe for probe in self._probes
            if not probe.get("harness_authored") and probe["name"] not in protected
        ]
        return self._probe_only_replacements(
            {probe["name"]: probe for probe in proposed},
            model_probes,
            (self._previous_report or {}).get("probes") or [],
        )

    @staticmethod
    def _probe_only_replacements(
        proposed: dict[str, dict], previous: list[dict], last_report: list[dict],
    ) -> dict[str, dict]:
        """Permit edits to failing model probes while keeping the rest of the suite."""
        from tools import _probe_has_side_effects

        failed = {probe.get("name") for probe in last_report if probe.get("ok") is False}
        linted = {item["name"] for item in ProbeHandlingMixin._lint_probes(list(proposed.values()))}
        replacements = {}
        for old in previous:
            name = old["name"]
            if name not in failed or name in linted or name not in proposed:
                continue
            candidate = proposed[name]
            expr = candidate["expr"].strip()
            if expr == old["expr"].strip() or re.fullmatch(r"(?:true|false|[01])\s*;?", expr):
                continue
            if _probe_has_side_effects(old["expr"]) and not _probe_has_side_effects(expr):
                continue
            replacements[name] = candidate
        return replacements

    def _refresh_postbuild_probe_findings(self, unassigned: list, baited: list) -> None:
        """Replace revision-specific findings even when the new scan is clean."""
        self._probe_lint_findings = [
            f for f in self._probe_lint_findings
            if f.get("kind") not in ("unassigned_property_read", "probe_bait_flag")
        ] + unassigned + baited

    def _apply_impossible_probe_downgrade_to_report(self, report: dict[str, Any]) -> None:
        """Demote STRUCTURALLY-IMPOSSIBLE self-probes to non-gating advisories.

        The model authors its own acceptance probes in Phase A. Sometimes a
        probe reads state the game's code NEVER produces (a DOM `<img>` in a
        pure-canvas game, `window.gameState` / `window.game.reset` that were
        never assigned). Such a probe evaluates FALSY every iteration no matter
        how good or broken the build is — it carries zero behavioral signal,
        yet `tools.py` appends a gating `PROBE FAILED` soft_warning for it, so
        `report["ok"]` can never become True. That is the unwinnable-loop shape
        (see `_apply_player_stuck_downgrade` / `_apply_dead_animation_check_to_report`):
        a behaviorally-correct build stays ok=False forever, `_save_best()`
        never runs, and the loop reads the permanent failure as "stuck" and
        burns best-of-N retries instead of honoring the user's next feedback.

        Holochess trace 20260623_204052: the model's `all_piece_images_loaded`
        (queried DOM `<img>` in a canvas game), `loader_has_all_pieces`
        (`window.gameState||window.state`) and `pieces_render_after_reset`
        (`window.game.reset`) read state the game never assigns. `probe_lint`
        ALREADY detected all three every iter (`unassigned_property_read` /
        `probe_bait_flag` findings in `self._probe_lint_findings`) — but the
        finding was advisory-only: it nagged the model, it never removed the
        probe from the gate. This routes those already-detected impossible
        probes into the non-gating `warnings` channel and recomputes `ok`.

        Genre-free: the trigger is purely "the probe references properties the
        code never assigns", a signal the harness already computes. Real
        failures still hard-gate untouched — JS `errors`, `page_errors`,
        `console_errors`, and any probe that reads REAL game state. Eval-error
        probes are left to `_handle_probe_eval_errors` (run just before this).
        """
        if getattr(self.browser, "require_probe_evidence", False) is True:
            return
        findings = self._probe_lint_findings or []
        flagged = {
            str(f.get("name"))
            for f in findings
            if f.get("kind") in ("unassigned_property_read", "probe_bait_flag")
            and f.get("name")
        }
        if not flagged:
            return
        # Only demote probes that are FAILING FALSY this iter (skip eval_error;
        # those are quarantined separately) and whose name probe_lint flagged.
        demote = {
            str(p.get("name"))
            for p in (report.get("probes") or [])
            if not p.get("ok")
            and p.get("kind") != "eval_error"
            and str(p.get("name")) in flagged
        }
        if not demote:
            return
        # Strip the gating `PROBE FAILED [name]` soft_warnings for these probes.
        self._remove_probe_warnings(report, demote)
        names = ", ".join(f"`{n}`" for n in sorted(demote))
        warns = list(report.get("warnings") or [])
        warns.append(
            "IMPOSSIBLE PROBE (advisory — does not block shipping): these "
            f"self-probes read state the game's code never assigns — {names}. "
            "They evaluate falsy regardless of game behavior, so they cannot "
            "test anything real and must NOT gate shipping. If you still want "
            "the check, rewrite the probe to read state the running game "
            "actually exposes; otherwise drop it. Real errors and probes that "
            "read real game state still gate."
        )
        report["warnings"] = warns
        # ok recompute mirrors tools.py: (no errors) and (no soft_warnings).
        report["ok"] = not (report.get("errors") or []) and not report["soft_warnings"]
        self._trace({
            "kind": "impossible_probe_downgraded",
            "names": sorted(demote),
        })

    @staticmethod
    def _probe_shape_key(p: dict[str, Any]) -> str:
        name = str(p.get("name") or "probe").strip().lower()
        expr = str(p.get("expr") or "").strip().lower()
        err_class = str(p.get("error_class") or "eval_error").strip().lower()
        return f"{name}:{err_class}:{expr[:80]}"

    @staticmethod
    def _refresh_probe_error_fields(report: dict[str, Any]) -> None:
        probes = list(report.get("probes") or [])
        report["probe_errors"] = [
            f"{p.get('name','?')}: {p.get('err','')[:160]}"
            for p in probes
            if not p.get("ok") and p.get("err")
        ]
        report["probe_eval_errors"] = [
            {
                "name": p.get("name", "probe"),
                "expr_preview": (p.get("expr") or "")[:120],
                "error_class": p.get("error_class") or "eval_error",
                "err": (p.get("err") or "")[:200],
            }
            for p in probes
            if not p.get("ok") and p.get("kind") == "eval_error"
        ]

    @staticmethod
    def _remove_probe_warnings(report: dict[str, Any], names: set[str]) -> None:
        if not names:
            return
        kept: list[str] = []
        for w in list(report.get("soft_warnings") or []):
            drop = False
            for name in names:
                if (
                    f"PROBE FAILED [{name}]" in w
                    or f"PROBE BROKEN [{name}]" in w
                ):
                    drop = True
                    break
            if not drop:
                kept.append(w)
        report["soft_warnings"] = kept

    # Max iters the all-probes-quarantined gate blocks a clean ship before it
    # downgrades to advisory (so a model that cannot emit a parseable probe
    # still ships on the harness's own input/canvas/error checks, not loops).
    _ALL_PROBES_QUARANTINED_GATE_CAP = 2

    # Max iters the PARTIAL-quarantine gate (serial10 chess game 5) blocks a
    # clean ship when SOME probes survive but a behavioral probe was
    # syntax-quarantined on a recipe-matched game. Bounded so a model that
    # cannot author a parseable replacement does not loop forever.
    # Max iters the partial-quarantine gate blocks a clean ship after a
    # syntax-quarantined probe on a recipe-matched game. Cap=1 (was 2): with
    # tune batches at max_iters=3, two holds left only one iter for real
    # gameplay fixes (run_16 Holochess: 6/6 probes green on iter 2 but still
    # ok=False solely from this gate; local prompt_tokens ~30k). One repair
    # chance is enough; then ship on surviving probes + harness checks.
    _PARTIAL_QUARANTINE_GATE_CAP = 1

    # Name of the single harness-authored self-heal probe (C2). Distinct so it
    # is easy to recognise, reconcile, and never confuse with a model probe.
    _OUTLINE_STATE_PROBE_NAME = "auto_outline_state_present"

    @staticmethod
    def _first_state_field(state_contract: str) -> str | None:
        """Parse the first FIELD name from an outline `state:` contract.

        Contracts look like 'state={player:{x,y,vx,vy},entities[],score,over}
        on window' — we want the first property INSIDE the object ('player'),
        not the variable name ('state'). Falls back to the first identifier in
        a brace-free contract ('score; lives; over' -> 'score'). Returns None
        when there is nothing parseable."""
        import re as _re
        if not state_contract:
            return None
        # Prefer the body of the first {...} object so we read a real field.
        m = _re.search(r"\{(.*)", state_contract, _re.S)
        inner = m.group(1) if m else state_contract
        fm = _re.search(r"[A-Za-z_$][A-Za-z0-9_$]*", inner)
        return fm.group(0) if fm else None

    def _maybe_inject_outline_state_probe(self, iteration: int) -> str | None:
        """Self-heal (C2): when ALL model probes were quarantined, author ONE
        probe from the matched outline's `state:` contract so the build keeps
        at least one behavioral self-check instead of shipping with zero. The
        probe reads a field the outline says the game SHOULD expose
        (`window.state.<field>`). It is advisory (never gates — see
        `_reconcile_harness_authored_probes`) and is dropped automatically once
        the model emits its own probe. Returns the probe name, or None when
        there is no outline state contract to draw from."""
        if self._probes is None:
            self._probes = []
        if any(p.get("name") == self._OUTLINE_STATE_PROBE_NAME for p in self._probes):
            return None
        recipes = getattr(self, "_active_opening_book_recipes", None) or []
        state_str = ""
        for row in recipes:
            if isinstance(row, dict) and row.get("kind") == "outline":
                state_str = str((row.get("recipe") or {}).get("state") or "")
                break
        field = self._first_state_field(state_str)
        if not field:
            return None
        expr = (
            "(()=>{const s=window.state||window.game||window.gameState||{};"
            f"return ('{field}' in s);}})()"
        )
        self._probes.append({
            "name": self._OUTLINE_STATE_PROBE_NAME,
            "expr": expr,
            "harness_authored": True,
            "advisory": True,
        })
        self._trace({
            "kind": "outline_state_probe_injected",
            "iteration": iteration,
            "field": field,
        })
        return self._OUTLINE_STATE_PROBE_NAME

    def _reconcile_harness_authored_probes(self, report: dict[str, Any]) -> None:
        """Keep the C2 self-heal probe advisory and temporary.

        - Once the model supplies its OWN probe again, drop the harness probe
          from both `self._probes` and the report ("until the model replaces
          it").
        - While only the harness probe is present, never let it gate: a falsy
          result is moved out of the gating `soft_warnings` channel into the
          advisory `warnings` channel. A passing result is left as-is so the
          build still has one real green behavioral check.
        """
        probes = list(report.get("probes") or [])
        harness = [p for p in probes if p.get("harness_authored")]
        if not harness:
            return
        names = {str(p.get("name") or "") for p in harness}
        model_probes = [p for p in probes if not p.get("harness_authored")]
        if model_probes:
            # Model authored real probes again — remove the placeholder.
            self._probes = [
                p for p in (self._probes or []) if not p.get("harness_authored")
            ]
            report["probes"] = model_probes
            self._remove_probe_warnings(report, names)
            self._refresh_probe_error_fields(report)
            return
        # Only the harness probe is present: never gate on it.
        failing = [p for p in harness if not p.get("ok")]
        if failing:
            self._remove_probe_warnings(report, names)
            warns = list(report.get("warnings") or [])
            warns.append(
                "Harness-authored state-contract probe is failing (advisory): "
                "the game does not yet expose the field the matched outline "
                "lists in its state contract. Re-emit <probes> reading the real "
                "window.state fields your code assigns."
            )
            report["warnings"] = warns
            self._refresh_probe_error_fields(report)

    def _handle_probe_eval_errors(self, report: dict[str, Any], iteration: int) -> None:
        """Trace, soften, and quarantine probes that fail at eval time.

        Falsy probes are still game failures. Eval-error probes are broken
        probe expressions; after two consecutive eval errors for the same
        name, drop the probe from future iterations so it stops drowning the
        model in stale harness errors.
        """
        if getattr(self.browser, "require_probe_evidence", False) is True:
            return
        probes = list(report.get("probes") or [])
        # C2 reconcile: keep any harness-authored self-heal probe advisory, and
        # drop it the moment the model re-emits its own probe (may mutate
        # report["probes"], so re-read below).
        self._reconcile_harness_authored_probes(report)
        probes = list(report.get("probes") or [])
        if not probes:
            return

        failing = [p for p in probes if not p.get("ok")]
        eval_failing = [
            p for p in failing
            if p.get("kind") == "eval_error"
        ]

        for p in probes:
            name = str(p.get("name") or "probe")
            if p.get("ok"):
                self._probe_names_ever_passed.add(name)
                self._probe_eval_error_streak[name] = 0
                self._probe_eval_error_shape_streak[self._probe_shape_key(p)] = 0
                continue
            if p.get("kind") == "eval_error":
                shape = self._probe_shape_key(p)
                self._probe_eval_error_streak[name] = (
                    self._probe_eval_error_streak.get(name, 0) + 1
                )
                self._probe_eval_error_shape_streak[shape] = (
                    self._probe_eval_error_shape_streak.get(shape, 0) + 1
                )
                self._trace({
                    "kind": "probe_eval_error",
                    "iteration": iteration,
                    "name": name,
                    "expr_preview": (p.get("expr") or "")[:120],
                    "error_class": p.get("error_class") or "eval_error",
                    "streak": self._probe_eval_error_streak[name],
                    "shape_streak": self._probe_eval_error_shape_streak[shape],
                })
            else:
                # A real falsy result breaks the eval-error streak.
                self._probe_eval_error_streak[name] = 0

        # Two-strike rule for general eval errors, ONE-STRIKE for
        # SyntaxError. Syntax errors mean the probe expression itself
        # is malformed JavaScript — re-evaluating it next iter cannot
        # produce a different result; the only way it would "pass" is
        # if the model re-emits a corrected probe. Holding the broken
        # probe in the active set for a second iter just lets the
        # syntax error mask other harness signals (the 2026-05-23
        # chess trace's iter 2/3 chased a `new Promise(r=>{...})`
        # parser error for two iters while the actual
        # ASSETS_LOADED_BUT_UNDRAWN problem was hidden behind it).
        # Model-agnostic: any model that emits unparseable JS triggers
        # the fast-path; legitimate runtime-eval errors still get the
        # tolerant 2-strike treatment.
        def _is_syntax_error(p: dict) -> bool:
            err_class = (p.get("error_class") or "").lower()
            err_text = (p.get("err") or "").lower()
            return (
                "syntaxerror" in err_class
                or "syntaxerror" in err_text
                or "unexpected token" in err_text
                or "unexpected identifier" in err_text
                or "unterminated" in err_text
            )
        quarantine_names: set[str] = set()
        for p in eval_failing:
            name = str(p.get("name") or "probe")
            streak = self._probe_eval_error_streak.get(name, 0)
            if streak >= 2 or _is_syntax_error(p):
                quarantine_names.add(name)
        if quarantine_names:
            for p in eval_failing:
                name = str(p.get("name") or "probe")
                if name not in quarantine_names:
                    continue
                is_syntax = _is_syntax_error(p)
                self._trace({
                    "kind": "probe_quarantined",
                    "iteration": iteration,
                    "name": name,
                    "expr_preview": (p.get("expr") or "")[:120],
                    "eval_error_class": p.get("error_class") or "eval_error",
                    "streak": self._probe_eval_error_streak.get(name, 0),
                    "fast_path": "syntax_error" if is_syntax else None,
                })
                if is_syntax:
                    notice = (
                        f"PROBE {name} QUARANTINED IMMEDIATELY: the "
                        "expression is unparseable JavaScript (syntax "
                        "error). Re-emit <probes>...</probes> with a "
                        "corrected expression — re-running malformed "
                        "JS cannot produce a different result and "
                        "would mask other harness signals."
                    )
                else:
                    notice = (
                        f"PROBE {name} QUARANTINED: had eval errors twice; "
                        "re-emit <probes>...</probes> to replace, or leave it "
                        "dropped if it was not testing real behavior."
                    )
                if notice not in self._pending_probe_quarantine_notices:
                    self._pending_probe_quarantine_notices.append(notice)

            self._probes = [
                p for p in self._probes
                if str(p.get("name") or "probe") not in quarantine_names
            ]
            report["probes"] = [
                p for p in probes
                if str(p.get("name") or "probe") not in quarantine_names
            ]
            self._remove_probe_warnings(report, quarantine_names)
            warnings = list(report.get("warnings") or [])
            warnings.append(
                "Probe quarantine: dropped "
                f"{len(quarantine_names)} probe(s) after repeated eval-time "
                "errors; re-emit <probes> to replace if needed."
            )
            report["warnings"] = warnings
            self._refresh_probe_error_fields(report)

        # Guard: if quarantine emptied the ENTIRE model-authored probe set this
        # iter, the build would otherwise ship "clean" with zero behavioral
        # self-checks (battlezone 20260622 iter 4: 7/7 syntax-quarantined ->
        # probes_total:0, ok:true). Gate the clean ship and ask for one valid
        # probe, but only for a bounded number of iters so a model that cannot
        # author a parseable probe does not loop forever — after the cap we
        # ship on the harness's own input/canvas/error checks (advisory only).
        if quarantine_names and not report.get("probes"):
            if (
                self._all_probes_quarantined_gate_used
                < self._ALL_PROBES_QUARANTINED_GATE_CAP
            ):
                self._all_probes_quarantined_gate_used += 1
                sw = list(report.get("soft_warnings") or [])
                sw.append(
                    "ALL acceptance probes were quarantined as malformed/broken "
                    "— the build has zero behavioral self-checks. Re-emit "
                    "<probes>...</probes> with at least one valid expression "
                    "that reads real game state (e.g. window.state fields your "
                    "code actually assigns) before this can ship clean."
                )
                report["soft_warnings"] = sw
                self._trace({
                    "kind": "all_probes_quarantined_gate",
                    "iteration": iteration,
                    "used": self._all_probes_quarantined_gate_used,
                    "cap": self._ALL_PROBES_QUARANTINED_GATE_CAP,
                })
                # C2: author one advisory probe from the matched outline's
                # state contract so the NEXT iteration has at least one real
                # behavioral self-check instead of zero.
                self._maybe_inject_outline_state_probe(iteration)
            else:
                warns = list(report.get("warnings") or [])
                warns.append(
                    "All acceptance probes remain quarantined after repeated "
                    "attempts; shipping on harness behavioral checks "
                    "(input/canvas/errors). Advisory only — no model probe "
                    "verified this build."
                )
                report["warnings"] = warns
                self._trace({
                    "kind": "all_probes_quarantined_advisory",
                    "iteration": iteration,
                })

        # Partial-quarantine gate (serial10 chess game 5): even when SOME
        # probes survive, if a model-authored probe was quarantined for a
        # SYNTAX error on a recipe-matched game, a behavioral self-check was
        # silently lost. The surviving probes (canvas_present, state_exposed,
        # …) can report a clean 5/6 pass that enables <done/>/<confirm_done/>
        # while the move-commit gate is dead. Hold the clean ship for a
        # BOUNDED number of iters so the model must re-emit a valid
        # replacement probe. Scoped to recipe-matched games (a known genre
        # with behavioral expectations) so novel/unmatched games are
        # untouched; strong models rarely emit syntax errors so this seldom
        # triggers for them = no penalty.
        if quarantine_names and report.get("probes"):
            syntax_quarantined = any(
                _is_syntax_error(p)
                for p in eval_failing
                if str(p.get("name") or "probe") in quarantine_names
            )
            recipe_matched = bool(
                getattr(self, "_active_visual_playtest_recipe_id", None)
            )
            if (
                syntax_quarantined
                and recipe_matched
                and self._partial_quarantine_gate_used
                < self._PARTIAL_QUARANTINE_GATE_CAP
            ):
                self._partial_quarantine_gate_used += 1
                sw = list(report.get("soft_warnings") or [])
                sw.append(
                    "A behavioral acceptance probe was quarantined as "
                    "malformed (syntax error) on a recipe-matched game, so a "
                    "core mechanic is no longer verified. Re-emit "
                    "<probes>...</probes> with a corrected expression that "
                    "reads real window.state fields before this can ship clean."
                )
                report["soft_warnings"] = sw
                self._trace({
                    "kind": "partial_quarantine_gate",
                    "iteration": iteration,
                    "used": self._partial_quarantine_gate_used,
                    "cap": self._PARTIAL_QUARANTINE_GATE_CAP,
                    "quarantined": sorted(quarantine_names),
                })

        # C1: before a probe is quarantined, avoid blocking on eval-error-only
        # probes when the rest of the harness says the game is healthy.
        remaining = list(report.get("probes") or [])
        remaining_failing = [p for p in remaining if not p.get("ok")]
        if remaining_failing and all(
            p.get("kind") == "eval_error" for p in remaining_failing
        ):
            input_test = report.get("input_test") or {}
            canvas = report.get("canvas") or {}
            healthy_page = not (report.get("page_errors") or report.get("console_errors"))
            healthy_harness = (
                input_test.get("ran") is True
                and input_test.get("any_change") is True
                and canvas.get("blank") is False
                and healthy_page
            )
            proven_probe_bug = all(
                (
                    str(p.get("name") or "probe") in self._probe_names_ever_passed
                    or self._probe_eval_error_shape_streak.get(self._probe_shape_key(p), 0) >= 2
                )
                for p in remaining_failing
            )
            if healthy_harness and proven_probe_bug:
                softened = {str(p.get("name") or "probe") for p in remaining_failing}
                for p in remaining_failing:
                    p["ok"] = True
                    p["downgraded"] = (
                        "probe eval error softened: input/canvas/page checks "
                        "were healthy and this probe shape repeatedly failed "
                        "before evaluating"
                    )
                self._remove_probe_warnings(report, softened)
                warnings = list(report.get("warnings") or [])
                warnings.append(
                    "Probe eval errors softened: all remaining probe failures "
                    "were eval-time errors while input/canvas/page checks were healthy."
                )
                report["warnings"] = warnings
                self._refresh_probe_error_fields(report)

        report["ok"] = (
            len(report.get("errors") or []) == 0
            and len(report.get("soft_warnings") or []) == 0
        )
