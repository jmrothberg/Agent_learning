"""Agent_learning target for the single KU5P and its native Chrome player."""

import asyncio
import base64
import hashlib
from html import escape, unescape
from html.parser import HTMLParser
from io import BytesIO
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile
from xml.etree import ElementTree

from durable_files import save_text
from p800_library import p800_package_ready, p800_run_status, retain_package
from agent_probes import P800_INVALID_SAMPLE, P800_POINTER_ACTIONS, require_observed_branch
from assets import (
    _safe_filename,
    generate_assets,
    is_repeating_surface,
    jmr_atlas_layout,
    jmr_title_stem,
    materialize_jmr_png_sheets,
    parse_assets_block,
)
from gpu_status import run_media_job
from p800_sprites import RedrawUnavailable, backdrop_warnings, check_poses, empty_first_person_view, redraw_sheets, scene_frames, split_redraw
from patches import Patch, apply_patches, extract_patches
from prompts_v1 import PLAYER_ROUTE


P800_ART_PIXELS = (16 << 20) - 256 * 3  # Art bank less the RGB palette.
_STATE_FIELD = re.compile(r"(?:window\.)?state(?:\.\w+|\[\d+\])+")
_NUMERIC_OUTCOME = re.compile(rf"({_STATE_FIELD.pattern})\s*(===|==|!==|!=|<=|>=|<|>)\s*(-?\d+(?:\.\d+)?)")


def machine_root():
    return Path(__file__).resolve().parents[1] / "p800_runtime"


def preview_path(source):
    return source.with_suffix(".p800.html")


def failed_preview_path(source):
    return source.with_name(source.stem + "-chrome.p800.html")


class P800ValidationError(ValueError):
    preview = None
    stage = "browser"


class PlayerStartupFault(P800ValidationError):
    """The native Chrome player reported that the program stopped at startup."""


class GameplayFault(P800ValidationError):
    """The running program itself stopped during a player action."""

    stage = "gameplay"
    player_observation = ""


class P800ModelStreamError(RuntimeError):
    """The model connection failed while handling a P800 turn."""


class UnmatchedModelEdits(ValueError):
    def __init__(self, result):
        self.draft = result.text
        details = []
        for index, edit, reason in result.failed:
            anchor = next((line.strip()[:100] for line in edit.search.splitlines() if line.strip()), "")
            problem = re.split(r"[.!?] +| — ", reason, maxsplit=1)[0]
            details.append(f"Edit {index + 1} near {anchor!r}: {problem}.")
        super().__init__("Use the unpublished draft. Fix only the edits that failed.\n" + "\n".join(details))


def recover_restarted_document(html):
    """Take the final complete document after abandoned stream prefixes."""
    class Boundaries(HTMLParser):
        def __init__(self):
            super().__init__()
            self.doctype = None
            self.starts = []
            self.ends = []

        def handle_decl(self, decl):
            if decl.lower().split() == ["doctype", "html"]:
                self.doctype = self.getpos()

        def handle_starttag(self, tag, attrs):
            if tag == "html":
                self.starts.append(self.doctype or self.getpos())
                self.doctype = None

        def handle_endtag(self, tag):
            if tag == "html":
                self.ends.append(self.getpos())

    boundaries = Boundaries()
    boundaries.feed(html)
    if len(boundaries.starts) > 1 and len(boundaries.ends) == 1:
        line, column = boundaries.starts[-1]
        if (line, column) < boundaries.ends[0]:
            lines = html.splitlines(keepends=True)
            return lines[line - 1][column:] + "".join(lines[line:])
    return html


_TAGGED_EDIT = re.compile(
    r"\s*(?P<wrapper><patch>\s*)?<search>(?P<search>.*?)</search>\s*"
    r"<replace>(?P<replace>.*?)</(?P<closing>replace|search)>(?(wrapper)\s*</patch>)",
    re.IGNORECASE | re.DOTALL,
)
_UNWRAPPED_EDIT = re.compile(
    r"\s*(?:<search>|<<<<<<< SEARCH)[ \t]*\r?\n(?P<search>.*?)\r?\n=======[ \t]*\r?\n"
    # A deletion ends on the very next line. Do not swallow the next edit.
    r"(?P<replace>(?=>>>>>>> REPLACE)|.*?\r?\n)>>>>>>> REPLACE[ \t]*(?:</patch>[ \t]*)?(?=\r?\n|$)",
    re.IGNORECASE | re.DOTALL,
)
_EDIT_BOUNDARY = re.compile(
    r"</?(?:patch|search|replace)>|^[ \t]*(?:<<<<<<< SEARCH|=======|>>>>>>> REPLACE)[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)
_MODEL_PATCH_ENVELOPE = re.compile(
    r"<｜DSML｜ calls>(.*?)</｜DSML｜ calls>\s*$",
    re.DOTALL,
)
_MODEL_PATCH_RECORD = re.compile(
    r'''\s*<｜DSML｜ invoke name="patch">\s*(<<<<<<< SEARCH.*?)'''
    r"\s*</｜DSML｜ parameter>\s*</｜DSML｜ invoke>",
    re.DOTALL,
)
_MODEL_DOCUMENT_RESULT = re.compile(
    r"""<result>\s*<name>[a-z0-9]{1,8}\.htm</name>\s*<content>(?P<quote>['"]?)\s*"""
    r"(?P<document>(?:<!doctype\s+html\b[^>]*>\s*)?<html(?:\s|>).*?</html\s*>)"
    r"\s*(?P=quote)</content>\s*</result>\s*$",
    re.DOTALL | re.IGNORECASE,
)
_MODEL_JSON_DOCUMENT = re.compile(
    r'\A(?P<protocol><\|im_start\|>assistant\s*<\|channel\|>commentary to=output_format'
    r'<\|constrain\|>json\s*)?\{\s*"html_file"\s*:\s*'
)


def extract_p800_edits(reply, *, stem=None):
    """Also accept complete tagged edits emitted by the local model."""
    # Ergo sometimes emits an extra divider or a control token between
    # two bare blocks. Require both boundaries and a complete final edit.
    if reply.startswith("<<<<<<< SEARCH\n") and reply.rstrip().endswith(">>>>>>> REPLACE"):
        reply = re.sub(r"(?m)(?<=^>>>>>>> REPLACE\n)(?:=======\n|<ctrl2>)(?=<<<<<<< SEARCH\n)", "", reply)
    # A stray closing separator is protocol text. Only remove it immediately
    # before the real end marker, never from arbitrary source lines.
    reply = re.sub(r"(?m)^[ \t]*</=======>?[ \t]*\r?\n(?=>>>>>>> REPLACE)", "", reply)
    if re.search(r"<patch>\s*<filename>", reply, re.I):
        if not stem:
            return []
        # Named edits all belong to the current card. The reply never selects a path.
        header = rf"<patch>\s*<filename>{re.escape(stem)}\.html?</filename>\s*(?=<<<<<<< SEARCH)"
        reply, named = re.subn(header, "<patch>\n", reply, flags=re.I)
        if (not named or re.search(r"<filename>", reply, re.I)
                or named != reply.lower().count("<patch>") or named != reply.lower().count("</patch>")):
            return []
        edits = extract_patches(reply)
        return edits if len(edits) == named else []
    # Some replies close every replacement with the outer tag alone.
    # Require a uniform, fully closed sequence. Never infer a deletion,
    # a filename or the end of a truncated stream.
    text = reply.strip().replace("\r\n", "\n")
    prefix, opener, rest = text.partition("<patch>")
    # A closed edit must not hide an unfinished edit before its wrapper.
    if opener and ">>>>>>> REPLACE" not in text and _EDIT_BOUNDARY.search(prefix):
        return []
    if opener and prefix and not re.search(r"[<>]|=======|~~~|```", prefix):
        text = opener + rest
    if re.match(r"<patch>\s*<<<<<<< SEARCH\n", text) and ">>>>>>> REPLACE" not in text:
        if not text.endswith("</patch>"):
            return []
        edits = []
        body = text.removeprefix("<patch>").removesuffix("</patch>")
        for block in re.split(r"</patch>\s*<patch>", body):
            block = block.strip("\n")
            if not block.startswith("<<<<<<< SEARCH\n"):
                return []
            old, sep, new = block.removeprefix("<<<<<<< SEARCH\n").partition("\n=======\n")
            # Some closed replies echo the separator immediately before </patch>.
            new = new.removesuffix("\n=======")
            if (not sep or not old.strip() or not new.strip() or _EDIT_BOUNDARY.search(old)
                    or _EDIT_BOUNDARY.search(new) or re.search(r"(?m)^\s*>{3,}", new)):
                return []
            edits.append(Patch(old, new))
        return edits
    edits = extract_patches(reply)
    if edits:
        return edits
    if reply.count("```") == 2:
        prefix, fenced, suffix = reply.split("```")
        language, _, body = fenced.partition("\n")
        if (language.strip().lower() in ("", "html", "diff", "patch")
                and body.startswith("<<<<<<< SEARCH") and body.rstrip().endswith(">>>>>>> REPLACE")
                and not re.search(r"<<<<<<< SEARCH|>>>>>>> REPLACE|</?(?:patch|html_file)>", prefix + suffix, re.I)):
            reply = body
    # The writer sometimes names the enclosing block after the platform.
    # Read only a complete sequence of edits, never toolbox commands.
    if reply.strip().startswith("<toolbox>"):
        blocks = re.split(r"</toolbox>\s*<toolbox>", reply.strip())
        if not blocks[-1].endswith("</toolbox>"):
            return []
        blocks[0] = blocks[0].removeprefix("<toolbox>")
        blocks[-1] = blocks[-1].removesuffix("</toolbox>")
        if not all(block.strip().startswith("<<<<<<< SEARCH") and block.strip().endswith(">>>>>>> REPLACE")
                   and not re.search(r"</?toolbox>", block) for block in blocks):
            return []
        reply = "\n".join(block.strip() for block in blocks)
    if reply.count("<patches>") == reply.count("</patches>") == 1:
        prefix, _, tail = reply.partition("<patches>")
        body, closing, suffix = tail.partition("</patches>")
        if closing and body.lstrip().startswith("<<<<<<< SEARCH") and not re.search(
            r"(?m)^[ \t]*(?:<<<<<<< SEARCH|>>>>>>> REPLACE)", prefix + "\n" + suffix
        ):
            reply = body
    if envelope := _MODEL_PATCH_ENVELOPE.search(reply):
        # The local model emitted edits inside its text protocol. Read the
        # complete payload as patch text without invoking any tools.
        records = envelope[1].strip()
        payloads = []
        position = 0
        while position < len(records):
            record = _MODEL_PATCH_RECORD.match(records, position)
            if not record or "｜DSML｜" in record[1]:
                return []
            payloads.append(record[1])
            position = record.end()
        reply = "\n".join(payloads)
    reply = reply.strip()
    if reply.startswith("<<<<<<< SEARCH") and reply.endswith("</patch>"):
        # Text prefill can leave the opening wrapper out of the visible reply.
        reply = reply.removesuffix("</patch>").rstrip()
    position = 0
    while position < len(reply):
        match = _TAGGED_EDIT.match(reply, position) or _UNWRAPPED_EDIT.match(reply, position)
        if not match:
            if edits and reply[position:].strip() == ">>>>>>> REPLACE":
                break
            return []
        search, replace = match["search"], match["replace"]
        if not search.strip() or _EDIT_BOUNDARY.search(search) or _EDIT_BOUNDARY.search(replace):
            return []
        # In a closed patch wrapper the replacement boundary is unambiguous,
        # even when the model repeats </search> as the final tag.
        if match.re is _TAGGED_EDIT and match["closing"].lower() == "search" and not match["wrapper"]:
            return []
        edits.append(Patch(search.strip("\r\n"), replace.strip("\r\n")))
        position = match.end()
    return edits


def candidate(reply, source, *, stem=None):
    from agent_stream import StreamMaterializeMixin

    edits = extract_p800_edits(reply, stem=stem)
    document_reply = complete_document_wrapper(reply)
    html = None
    if not edits or not source or "<html_file>" in document_reply:
        html = StreamMaterializeMixin._extract_html(document_reply, close_document=False)
    if not html and (result := _MODEL_DOCUMENT_RESULT.search(reply)):
        # Some repair replies include a complete document in their textual
        # result wrapper. The ordinary compiler and play checks still apply.
        html = result["document"]
    if html:
        # A restarted stream can leave partial document prefixes before the
        # coder's final complete document. Keep that document as emitted.
        html = recover_restarted_document(html)
    elif edits and source:
        # Recover a repeated wrapper after unchanged script context. Outside a
        # script, the same closing tag can be part of the requested markup.
        for edit in edits:
            body, newline, tag = edit.replace.rpartition("\n")
            if newline and tag.strip().lower() == "</patch>" and "</patch>" not in source.lower():
                prefix, found, trailing = source.partition(edit.search)
                if (found and edit.search not in trailing and body.strip() and edit.search.strip()
                        and prefix.lower().rfind("<script") > prefix.lower().rfind("</script>")
                        and "<patch" not in body.lower() and "</patch>" not in body.lower()
                        and body.splitlines()[-1] == edit.search.splitlines()[-1]):
                    edit.replace = body
        unique_edits = {(edit.search, edit.replace): edit for edit in edits if edit.search != edit.replace}
        if not unique_edits:
            raise ValueError("The repair reply contained no source changes.")
        result = apply_patches(source, list(unique_edits.values()))
        if result.failed:
            raise UnmatchedModelEdits(result)
        html = result.text
    elif source:
        raise ValueError("No complete edits were recognized. Return each change in a closed <patch> with exact SEARCH and REPLACE sections.")
    else:
        raise ValueError("Return a complete HTML document inside <html_file>.")
    if "jmr-toolbox: resident-v2" not in html:
        html = "<!-- jmr-toolbox: resident-v2 -->\n" + html
    if "jmr-clean-ui:" not in html:
        html = "<!-- jmr-clean-ui: session-v3-explicit -->\n" + html
    return html


def complete_document_wrapper(reply):
    """Recognize complete HTML in the local model's response wrappers."""
    from agent_helpers import _strip_thinking

    visible = _strip_thinking(reply).strip()
    if wrapper := _MODEL_JSON_DOCUMENT.match(visible):
        try:
            value, end = json.JSONDecoder().raw_decode(visible[wrapper.end():])
        except ValueError:
            return ""
        tail = visible[wrapper.end() + end:].strip()
        if wrapper["protocol"]:
            tail = tail.removesuffix("<|im_end|>").rstrip()
        closed = tail == "}" or (not tail and wrapper["protocol"])
        if (closed and isinstance(value, str)
                and re.match(r"\s*(?:<!doctype\s+html\b|<html(?:\s|>))", value, re.I)
                and re.search(r"</html\s*>\s*\Z", value, re.I)):
            return "<html_file>" + value + "</html_file>"
        return ""
    if (re.match(r"(?:<!doctype\s+html\b|<html(?:\s|>))", visible, re.I)
            and re.search(r"</(?:html|body|script)\s*>\s*</html_file>\s*$", visible, re.I)):
        return "<html_file>" + visible
    return reply


def unfinished_document(reply):
    """Keep visible HTML that a model reply ended before completing."""
    from agent_helpers import _HTML_RE, _strip_thinking

    reply = _strip_thinking(complete_document_wrapper(reply))
    start = re.search(r"<!doctype\s+html\b|<html(?:\s|>)", reply, re.I)
    if start is None or re.search(r"</html\s*>", reply[start.start():], re.I):
        return ""
    # A closed response wrapper and bottom-of-body tag can mark a finished
    # document. HTML permits omission of the final body and html tags.
    wrapper = _HTML_RE.search(reply)
    if wrapper and re.search(r"</(?:body|script)\s*>\s*(?:```\s*)?$", wrapper[1], re.I):
        return ""
    return reply[start.start():]


def join_continuation(partial, reply):
    # Repeat the last (possibly half-written) line, so token boundaries and
    # transport-level whitespace stripping cannot change a JS identifier.
    prefix, newline, line = partial.rstrip("\n").rpartition("\n")
    more = re.sub(r"^\s*<continuation>\s*\n?", "", reply).lstrip()
    more = re.sub(r"</continuation>\s*$", "", more, flags=re.I)
    if more.startswith(line.lstrip()) and len(more.rstrip()) > len(line.strip()):
        return prefix + newline + line[:len(line) - len(line.lstrip())] + more
    # Some models echo the entire shown function first. Accept only a
    # byte-for-byte suffix ending at the cut, so earlier lines cannot change.
    first, separator, _ = more.partition("\n")
    if separator and first:
        saved = partial.rstrip("\n")
        for match in re.finditer(r"(?m)^" + re.escape(first) + r"$", saved):
            overlap = saved[match.start():]
            if more.startswith(overlap) and len(more.rstrip()) > len(overlap):
                return saved + more[len(overlap):]
    raise ValueError("Continuation must repeat the last saved line and extend it.")


def canonical_probe_state(expression, *, state_alias="game"):
    """Use the fresh game's state object for the planner's alternate spelling."""
    if state_alias not in expression and "window.__" not in expression and not re.search(r"\bstate\s*\(", expression):
        return expression
    import esprima

    try:
        tokens = esprima.tokenize(expression, range=True)
    except esprima.Error:
        return expression
    edits = []
    for i, token in enumerate(tokens):
        if (token.type == "Identifier" and token.value == "window" and (i == 0 or tokens[i - 1].value != ".")
                and i + 2 < len(tokens) and tokens[i + 1].value == "."
                and tokens[i + 2].type == "Identifier"
                and (tokens[i + 2].value == "game" or re.fullmatch(r"__\w+State", tokens[i + 2].value))):
            edits.append((token.range[0], tokens[i + 2].range[1], "state"))
            continue
        if token.type != "Identifier" or token.value not in (state_alias, "state"):
            continue
        if i and tokens[i - 1].value == ".":
            continue
        if token.value == "state":
            if [part.value for part in tokens[i+1:i+4]] == ["(", ")", "."]:
                edits.append((token.range[1], tokens[i+2].range[1], ""))
            continue
        # A bare root in an existence guard is also a state read.
        if i + 1 == len(tokens) or tokens[i + 1].value not in (".", "[", "&&", "||"):
            return expression
        edits.append((*token.range, "state"))
    for start, end, replacement in reversed(edits):
        expression = expression[:start] + replacement + expression[end:]
    return expression


def reads_probe_baseline(expression):
    """Identify the replay's before binding, excluding quoted labels and game properties."""
    import esprima

    if "before" not in expression:
        return False
    try:
        tokens = esprima.tokenize(expression)
    except esprima.Error:
        return False
    return any(token.type == "Identifier" and token.value == "before"
               and (i == 0 or tokens[i - 1].value != ".")
               and not (i > 0 and tokens[i - 1].value in ("{", ",")
                        and i + 1 < len(tokens) and tokens[i + 1].value == ":")
               for i, token in enumerate(tokens))


_MISSING_REPLAY_STEP = "This change has no replay step. Use the original control or wait for the event."


def needs_replay_step(probe):
    """Catch a requested change between two samples taken without any replay step."""
    sample = probe.get("before", "")
    if (not _STATE_FIELD.fullmatch(sample) or player_action(probe) or probe.get("controls")
            or probe.get("wait_frames") or reads_probe_baseline(probe.get("wait_until", ""))
            or probe.get("wait_after_input")):
        return False
    expr = probe["expr"].strip()
    field = re.escape(sample)
    if re.fullmatch(rf"(?:{field}\s*(?:[<>]|!==?)\s*before|before\s*(?:[<>]|!==?)\s*{field})", expr):
        return True
    # A title-to-play check may spell out the initial and final screen.
    terms = expr.split("&&")
    if len(terms) != 2:
        return False
    required = {}
    for term in terms:
        match = re.fullmatch(rf"""\s*({field}|before)\s*===?\s*(['"])([\w -]+)\2\s*""", term)
        if match:
            required[match[1]] = match[3]
    return len(required) == 2 and required[sample] != required["before"]


def corrected_player_check(previous, proposed, has_actions):
    if (previous and previous.get("input_error") and previous["input_error"] != P800_INVALID_SAMPLE
            and proposed.get("input_error") == P800_INVALID_SAMPLE):
        # Only the proposed input is needed. The original comparison and sample stay in force.
        proposed = {k: v for k, v in proposed.items() if k != "input_error"}
    if proposed.get("input_error"):
        return None
    if not previous:
        return proposed if player_action(proposed) else None

    # A missing action on a read-only plan needs the proposed controls, too.
    # Keep the original outcome in both forms of recovery.
    fixed = previous.copy()
    reason = fixed.pop("input_error", None)
    if reason == P800_INVALID_SAMPLE:
        if "before" not in proposed:
            return None
        fixed["before"] = proposed["before"]
    else:
        if reason != _MISSING_REPLAY_STEP and not player_action(proposed):
            return None
        for key in ("before", *P800_POINTER_ACTIONS, "type_from", "controls", "wait_frames", "wait_until", "wait_after_input"):
            if key in proposed and (key not in fixed or (key == "wait_frames" and fixed[key] == 0)):
                fixed[key] = proposed[key]
        if "before" not in previous and "before" in fixed and not any(
                reads_probe_baseline(fixed.get(k, "")) for k in ("expr", "wait_until", "wait_after_input")):
            del fixed["before"]
    if (needs_replay_step(fixed) or ("before" not in fixed and any(
            reads_probe_baseline(fixed.get(key, "")) for key in ("expr", "wait_until", "wait_after_input")))):
        return None
    return fixed if has_actions or player_action(fixed) else None


def bind_probe_sample(probe):
    """Bind a baseline alias only for a comparison or difference with the sampled property."""
    sample = probe.get("before", "")
    if not re.fullmatch(r"(?:window\.)?state(?:\.\w+|\[\d+\])+", sample):
        return
    import esprima
    edits = []
    for field in ("expr", "wait_after_input"):
        text = probe.get(field, "")
        if "before" not in text and not re.search(r"\bb\d+\b", text):
            continue
        try:
            tokens = esprima.tokenize(text, range=True)
        except esprima.Error:
            return
        for i, token in enumerate(tokens):
            if token.type != "Identifier" or not re.fullmatch(r"b\d+|[_$]before", token.value):
                continue
            if i and tokens[i-1].value == ".":
                continue
            start, end = token.range
            if (not re.search(r"(?<![\w$.])" + re.escape(sample) + r"\s*(?:-|[<>]=?|[!=]==?)\s*$", text[:start])
                    or text[end:].lstrip().startswith((".", "(", "[", "=>"))):
                return
            edits.append((field, start, end, token.value))
    if len({alias for _, _, _, alias in edits}) == 1:
        for field, start, end, _ in reversed(edits):
            probe[field] = probe[field][:start] + "before" + probe[field][end:]


def plan_probes(agent, reply, *, fresh=False):
    probes = agent._extract_probes(reply, include_controls=True)
    if not probes:
        # Small coders sometimes return the same plan as a JSON object or array.
        for block in re.findall(r"```(?:json)?\s*(.*?)```", reply, re.S):
            try:
                doc = json.loads(block)
            except ValueError:
                continue
            items = doc.get("probes") if isinstance(doc, dict) else doc
            if isinstance(items, list):
                probes = agent._extract_probes("<probes>" + json.dumps(items) + "</probes>", include_controls=True)
                if probes:
                    break
    # A constant result provides no replay evidence.
    probes = [probe for probe in probes
              if not re.fullmatch(r"\s*\(*\s*(?:true|false)\s*\)*\s*;?\s*", probe["expr"])]
    # Accept the planner's expanded spelling of the native canvas-size check.
    for probe in probes:
        if ("before" not in probe and (player_action(probe) or probe.get("controls") or probe.get("wait_frames"))
                and (snapshot := re.fullmatch(
                    r"\(\(\s*\)\s*=>\s*\{\s*const\s+before\s*=\s*([^;{}]+);\s*return\s+([^;{}]+);?\s*\}\)\(\s*\)",
                    probe["expr"].strip(),
                ))):
            probe["before"], probe["expr"] = (part.strip() for part in snapshot.groups())
        if fresh and (player_action(probe) or probe.get("wait_frames")):
            bind_probe_sample(probe)
            # Only a direct comparison with one unambiguous sampled field.
            # Leave property names, strings and callback bindings untouched.
            for field in ("expr", "wait_after_input"):
                comparison = re.fullmatch(
                    r"\s*(?:[a-zA-Z0-9_.$\[\] >]+&&\s*)?((?:window\.)?state(?:\.\w+|\[\d+\])+)"
                    r"\s*(?:[<>]=?|[!=]==?)\s*(_before)\s*;?\s*", probe.get(field, ""))
                if comparison and (field == "expr" or "before" in probe):
                    probe.setdefault("before", comparison[1])
                    probe[field] = probe[field][:comparison.start(2)] + probe[field][comparison.start(2)+1:]
        if "before" not in probe and player_action(probe) and (comparison := re.fullmatch(
            r"\s*((?:window\.)?state(?:\.\w+|\[\d+\])+)\s*(?:[<>]=?|[!=]==?)\s*before\s*;?\s*",
            probe["expr"],
        )):
            probe["before"] = comparison[1]
        # A read-only opening check has no baseline to sample unless its result
        # compares one. An unused planner label can otherwise prevent the check.
        if "before" in probe and not player_action(probe) and not any(
                reads_probe_baseline(probe.get(key, "")) for key in ("expr", "wait_until", "wait_after_input")):
            probe.pop("before")
        if fresh:
            for field in ("expr", "before", "wait_until", "wait_after_input", "type_from"):
                if field in probe:
                    probe[field] = canonical_probe_state(probe[field])
                    # A free s.field is shorthand for state in some plans.
                    # canonical_probe_state leaves locally bound names alone.
                    if re.search(r"\bs\s*\.", probe[field]):
                        probe[field] = canonical_probe_state(probe[field], state_alias="s")
        if not probe.get("input_error") and needs_replay_step(probe):
            probe["input_error"] = _MISSING_REPLAY_STEP
        if probe["expr"].strip() == "!!p800.canvas" or re.fullmatch(
            r"""\s*(?:typeof\s+p800\s*!==?\s*(['"])undefined\1\s*&&\s*)?"""
            r"(?:(?:!!)?p800\.canvas\s*&&\s*)?p800\.canvas\.width\s*===?\s*800\s*&&\s*"
            r"p800\.canvas\.height\s*===?\s*600\s*;?\s*", probe["expr"]
        ):
            probe["expr"] = "p800.canvas"
    # A planner can put the start button's own outcome in its prerequisites.
    # Only reorder the first input's exact state comparison. Preserve independent
    # prerequisites (for example, waiting for a countdown before accelerating).
    first = next((check for check in probes if player_action(check)), None)
    if (first and first.get("controls") and (prerequisite := first.get("wait_until"))
            and re.fullmatch(r"state(?:\.\w+)+", first.get("before", ""))
            and re.fullmatch(re.escape(first["before"]) + r"""\s*===?\s*(?:['"][\w -]+['"]|\d+|true|false)""",
                             prerequisite.strip())
            and re.match(re.escape(prerequisite.strip()) + r"(?:\s*&&|$)", first["expr"].strip())):
        first["wait_after_input"] = first.pop("wait_until")
    return probes


def probe_identifiers(expression):
    """Potential unqualified reads. A binding inside the check still takes precedence."""
    import esprima
    try:
        tokens = esprima.tokenize(expression)
    except esprima.Error:
        return set()
    return {token.value for i, token in enumerate(tokens)
            if token.type == "Identifier" and (i == 0 or tokens[i - 1].value != ".")
            and re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", token.value)
            and token.value not in {"state", "window", "before", "arguments", "eval", "undefined",
                                    "await", "yield", "let", "static", "implements", "interface",
                                    "package", "private", "protected", "public"}}


async def published_probe_fields(game, probes):
    names = set()
    for probe in probes:
        for field in ("expr", "before", "wait_until", "wait_after_input", "type_from"):
            names.update(probe_identifiers(probe.get(field, "")))
    if not names:
        return set()
    # Respect real globals, including lexical bindings outside window. Never
    # invent a field or map one game-specific name to another.
    tests = [f'(typeof {name} === "undefined" && Object.hasOwn(window.state, "{name}") ? "{name}" : null)'
             for name in sorted(names)]
    return set(await game.evaluate("() => window.state ? [" + ",".join(tests) + "].filter(Boolean) : []"))


def read_published_fields(expression, fields):
    names = sorted(probe_identifiers(expression) & fields) if fields else []
    if not names:
        return expression
    return "(({" + ",".join(names) + "}) => (" + expression + "))(window.state)"


async def run_probe(page, game, expr, evidence=None):
    if expr == "p800.canvas":
        return await game.evaluate("""() => {
            const canvas = document.querySelector('canvas');
            return canvas.width === 800 && canvas.height === 600;
        }""")
    if expr == "p800.moveRight":
        # Sample equal frame counts so automatic scrolling cannot pass as input.
        sample = """async () => {
            for (let i = 0; i < 4; i++) await new Promise(requestAnimationFrame);
            return state.player.x;
        }"""
        start = await game.evaluate("state.player.x")
        idle = await game.evaluate(sample)
        await page.keyboard.down("ArrowRight")
        try:
            if evidence is not None:
                evidence["input_sent"] = True
                evidence.setdefault("sent_actions", []).append("ArrowRight")
            moved = await game.evaluate(sample)
        finally:
            await page.keyboard.up("ArrowRight")
        return moved > idle and moved - idle > idle - start
    if evidence is not None and evidence.get("input_sent") and (check := _NUMERIC_OUTCOME.fullmatch(expr)):
        field, operator, target = check.groups()
        # Use the same sample for the comparison and the repair note, even while the game animates.
        actual, passed = await game.evaluate(
            f"(value => [typeof value === 'number' && Number.isFinite(value) ? value : null, "
            f"value {operator} {target}])({field})"
        )
        if not passed and actual is not None:
            evidence["numeric_outcome"] = {"field": field, "actual": actual, "operator": operator, "target": target}
        return passed
    return await game.evaluate(expr)


def probe_expression(text):
    """Accept a planner's read-only sample written as a function body."""
    if not re.match(r"\s*(?:var|let|const|return)\b", text) or "return" not in text:
        return text
    import esprima
    wrapped = "(() => {\n" + text + "\n})()"
    try:
        script = esprima.parseScript(wrapped)
        if len(script.body) != 1:
            return text
        statements = script.body[0].expression.callee.body.body
    except (esprima.Error, RecursionError, AttributeError):
        return text
    if (statements and statements[-1].type == "ReturnStatement" and statements[-1].argument
            and all(s.type == "VariableDeclaration" for s in statements[:-1])):
        return wrapped
    return text


def probe_writes_game(expression):
    import esprima

    try:
        tree = esprima.parseScript(f"({expression})").toDict()
    except (esprima.Error, RecursionError):
        try:
            tree = esprima.parseScript(expression).toDict()
        except (esprima.Error, RecursionError):
            return False
    nodes = [tree]
    while nodes:
        node = nodes.pop()
        if isinstance(node, list):
            nodes.extend(node)
        elif isinstance(node, dict):
            kind = node.get("type")
            target = node.get("left") if kind == "AssignmentExpression" else None
            if kind == "UpdateExpression" or (kind == "UnaryExpression" and node.get("operator") == "delete"):
                target = node.get("argument")
            if target and (target.get("type") == "MemberExpression" or target.get("name") == "state"):
                return True
            nodes.extend(value for value in node.values() if isinstance(value, (dict, list)))
    return False


def probe_baseline(value, expressions):
    """Restore an explicitly serialized record only for direct field reads."""
    if not isinstance(value, str) or not re.match(r"^JSON\.stringify\(\s*\{", expressions.get("before", "").strip()):
        return value
    checks = " ".join(expressions.get(k, "") for k in ("expr", "wait_until", "wait_after_input"))
    # A string comparison or explicit parsing must keep the original string.
    if re.search(r"\bbefore\b(?!\s*\.)", checks):
        return value
    fields = set(re.findall(r"\bbefore\s*\.\s*([\w$]+)", checks))
    if not fields:
        return value
    try:
        record = json.loads(value)
    except ValueError:
        return value
    return record if isinstance(record, dict) and fields <= record.keys() else value


async def check_probe(page, game, probe, evidence=None, *, published_fields=(), observe_hold=None, observe_before=None):
    from tools import _normalize_probe_expr, _probe_has_side_effects

    if probe.get("input_error"):
        raise ValueError(probe["input_error"])
    # Planning replies sometimes encode comparison operators as HTML entities
    # inside JSON. Restore the expression before wrapping it in JavaScript.
    expressions = {}
    for field in ("expr", "before", "wait_until", "wait_after_input", "type_from"):
        if field in probe:
            expression = probe_expression(_normalize_probe_expr(unescape(probe[field])))
            if field == "before" and re.fullmatch(r"state\s*=\s*snapshot\(\s*\)\s*;?", expression):
                # Playwright returns the pre-input state by value. Never assign it to the game.
                expression = "state"
            if field == "before" and (sample := re.fullmatch(
                r"\(\s*function\s*\(\s*\)\s*\{\s*((?:window\.)?state(?:\.\w+|\[\d+\])+)\s*;\s*\}\s*\)\s*\(\s*\)",
                expression,
            )):
                expression = sample[1]
            if _probe_has_side_effects(expression) or probe_writes_game(expression):
                raise ValueError("The planned check must read gameplay. Change it only with the player controls.")
            expressions[field] = read_published_fields(
                require_observed_branch(expression) if field == "expr" else expression, published_fields,
            )
    expr = expressions["expr"]
    async def wait_for_condition(field, marker, sample=None):
        condition = expressions.get(field)
        if not condition:
            return
        if evidence is not None:
            evidence[marker] = condition
        if reads_probe_baseline(condition):
            if "before" not in expressions:
                raise ValueError("The planned wait compares a starting value without specifying a sample.")
            await game.wait_for_function("before => (" + condition + ")", arg=sample)
        else:
            await game.wait_for_function(condition)
        if evidence is not None:
            evidence.pop(marker, None)

    wait_needs_sample = reads_probe_baseline(expressions.get("wait_until", ""))
    if not wait_needs_sample:
        await wait_for_condition("wait_until", "waiting_for")

    async def wait_frames(count):
        await game.evaluate("""async n => {
            for (let i = 0; i < n; i++) await new Promise(requestAnimationFrame);
        }""", count)

    controls = probe.get("controls", ())
    if not wait_needs_sample and "before" in probe and not any(key in probe for key in (*P800_POINTER_ACTIONS, "type_from")):
        # The starting sample belongs to the action, after any planned idle time.
        while len(controls) >= 2 and controls[0] is None and any(key is not None for key in controls[::2]):
            await wait_frames(controls[1])
            controls = controls[2:]
    before = await game.evaluate(expressions["before"]) if "before" in expressions else None
    before = probe_baseline(before, expressions)
    if "before" in probe and before is None:
        # Playwright maps both JS null and undefined to None. A null
        # selection is a valid initial state, an absent field is not.
        field = expressions["before"]
        if await game.evaluate(f"typeof ({field}) === 'undefined'"):
            if evidence is not None:
                evidence["missing_start_value"] = True
            raise ValueError(f"Missing starting value for {field} before input.")
    if evidence is not None and "before" in probe:
        evidence["before_value"] = before
    if wait_needs_sample:
        await wait_for_condition("wait_until", "waiting_for", before)

    def input_sent(label):
        if evidence is not None:
            evidence["input_sent"] = True
            actions = evidence.setdefault("sent_actions", [])
            if label not in actions:
                actions.append(label)

    async def send_pointer(action):
        screen = page.locator("#screen")
        await screen.scroll_into_view_if_needed()
        box = await screen.bounding_box()
        if box is None:
            raise ValueError("The game screen is hidden.")
        def screen_xy(point):
            return (box["x"] + point[0] * box["width"] / 800,
                    box["y"] + point[1] * box["height"] / 600)
        if "click" in action:
            await page.mouse.click(*screen_xy(action["click"]))
            input_sent(f"click at {tuple(action['click'])}")
        if "tap" in action:
            await page.touchscreen.tap(*screen_xy(action["tap"]))
            input_sent(f"tap at {tuple(action['tap'])}")
        if "drag" in action:
            start, end = action["drag"]
            gesture = (f"drag from {tuple(start)} to {tuple(end)}",)
            if observe_before:
                await observe_before(gesture)
            await page.mouse.move(*screen_xy(start))
            await page.mouse.down()
            try:
                input_sent(f"press at {tuple(start)}")
                await page.mouse.move(*screen_xy(end), steps=8)
                input_sent(f"drag to {tuple(end)}")
                if observe_hold:
                    await observe_hold(gesture)
            finally:
                await page.mouse.up()

    if any(action in probe for action in P800_POINTER_ACTIONS):
        await send_pointer(probe)
    if "type_from" in probe:
        word = await game.evaluate(expressions["type_from"])
        if not isinstance(word, str) or not word:
            raise ValueError("The displayed text for the typing action is empty or unavailable.")
        for char in word:
            await page.keyboard.press("Space" if char == " " else char)
            input_sent("typing")
        if evidence is not None:
            evidence["typed_text"] = word
    held = []

    async def release_keys():
        while held:
            await page.keyboard.up(held.pop())

    try:
        for action, frames in zip(controls[::2], controls[1::2]):
            await release_keys()
            if isinstance(action, dict):
                keys = action.get("keys", ())
                if not keys:
                    await send_pointer(action)
            else:
                keys = (action,) if action is not None else ()
            if keys and observe_before:
                await observe_before(tuple(key.removeprefix("Key") for key in keys))
            for key in keys:
                if key.startswith("${") and key.endswith("}") and _STATE_FIELD.fullmatch(key[2:-1]):
                    key = await game.evaluate(key[2:-1])
                    if not isinstance(key, str) or len(key) != 1 or not key.isascii() or not key.isprintable():
                        raise ValueError("The displayed character for this replay is unavailable.")
                    key = "Space" if key == " " else key
                elif re.fullmatch(r"[A-Za-z]", key):
                    key = "Key" + key.upper()
                await page.keyboard.down(key)
                held.append(key)
                input_sent("Space" if key == " " else key.removeprefix("Key"))
            await wait_frames(frames)
            if held and observe_hold:
                await observe_hold(tuple(key.removeprefix("Key") for key in held))
        if probe.get("wait_frames") or probe.get("wait_after_input"):
            await release_keys()
        await wait_for_condition("wait_after_input", "waiting_after_input", before)
        if probe.get("wait_frames"):
            await wait_frames(probe["wait_frames"])
        if "before" in probe:
            passed = await game.evaluate("before => (" + expr + ")", before)
            field = expressions["before"]
            if (evidence is not None and evidence.get("input_sent") and type(before) in (int, float)
                    and _STATE_FIELD.fullmatch(field) and (passed is False or checks_visible_movement(probe))):
                after = await game.evaluate(field)
                if type(after) in (int, float):
                    evidence["after_value"] = after
            return passed
        return await run_probe(page, game, expr, evidence)
    finally:
        await release_keys()


def player_action(check):
    return not check.get("input_error") and (
        any(key in check for key in (*P800_POINTER_ACTIONS, "type_from"))
        or any(key is not None for key in check.get("controls", ())[::2])
        or check["expr"] == "p800.moveRight")


async def replay_unobserved_controls(page, game, checked, capture, require_running, observe, *,
                                     observe_hold=None, observe_before=None):
    """Play each distinct control sequence that no original check reached."""
    played = set()
    blocked = {}
    for event in checked:
        probe = event["probe"]
        if not player_action(probe):
            continue
        actions = {key: probe[key] for key in ("controls", *P800_POINTER_ACTIONS, "type_from") if key in probe}
        if probe["expr"] == "p800.moveRight" and not actions:
            actions = {"controls": ["ArrowRight", 4]}
        signature = json.dumps(actions, sort_keys=True)
        if event.get("input_sent"):
            played.add(signature)
        elif actions:
            blocked.setdefault(signature, (actions, probe["name"]))
    sent = False
    for signature, (actions, name) in blocked.items():
        if signature in played:
            continue
        evidence = {"kind": "p800_controls_only", "name": name}
        try:
            frames = sum(actions.get("controls", [])[1::2])
            await asyncio.wait_for(
                check_probe(page, game, dict(actions, expr="null"), evidence,
                            observe_hold=observe_hold, observe_before=observe_before),
                12 + frames / 30,
            )
        except Exception as exc:
            evidence["error"] = str(exc) or "Timed out replaying controls."
        if observe is not None:
            observe(evidence)
        if evidence.get("input_sent"):
            sent = True
            await capture("Played " + ", ".join(evidence["sent_actions"]), evidence["sent_actions"])
            await require_running()
    return sent


def repair_observation(event):
    """Describe what the replay could establish, without sending the probe code."""
    if "ReferenceError: state is not defined" in event.get("error", ""):
        return "Chrome opened the game, but the checks could not read the global gameplay state."
    probe = event["probe"]
    label = probe["name"].replace("_", " ")
    keys = [pointer for pointer in P800_POINTER_ACTIONS if pointer in probe]
    if "type_from" in probe:
        keys.append("type")
    for key in probe.get("controls", ())[::2]:
        if isinstance(key, dict):
            keys.extend(key.get("keys", key))
        elif isinstance(key, str):
            keys.append("Space" if key == " " else key.removeprefix("Key"))
    if probe["expr"] == "p800.moveRight":
        keys.append("ArrowRight")
    action = ", ".join(event.get("sent_actions", dict.fromkeys(keys)))
    if "after_value" in event:
        field = re.sub(r"([a-z])([A-Z])", r"\1 \2", probe["before"].rsplit(".", 1)[-1]).replace("_", " ")
        return f"Replayed {action} for {label}. The {field} reading was {event['before_value']:.5g} before and {event['after_value']:.5g} after. The check did not confirm the result."
    if result := event.get("numeric_outcome"):
        field = re.sub(r"^(?:window\.)?state\.", "", result["field"]).replace(".", " ").replace("_", " ")
        field = re.sub(r"([a-z])([A-Z])", r"\1 \2", field).lower()
        relation = {"===": "", "==": "", "!==": "a value other than ", "!=": "a value other than ",
                    "<": "less than ", ">": "more than ", "<=": "at most ", ">=": "at least "}[result["operator"]]
        return f"After {action}, {field} was {result['actual']:.5g}. The {label} check expected {relation}{result['target']}."
    if event.get("missing_start_value"):
        return f"The original check for {label} could not read its starting values before input."
    if "waiting_for" in event:
        if action and not event.get("input_sent") and event["waiting_for"] == probe["expr"]:
            return f"The original check waited for {label} before sending {action}. The result is unverified."
        return f"The replay never reached the starting condition for {label}. This behavior is unverified."
    if "The replay did not reach the condition for this check." in event.get("error", ""):
        return f"The replay did not reach the condition for {label}. This behavior is unverified."
    if event.get("error"):
        if event.get("sent_actions"):
            return f"Chrome replayed {action}. The browser check could not verify {label}."
        return f"The browser check could not verify {label}."
    if event.get("input_sent") and action:
        return f"Chrome replayed {action}. The check did not confirm {label}."
    return f"The browser check did not confirm {label}."


def _state_contract_expression(expression):
    # A short probe may name the state once, then read its fields through that alias.
    alias = re.fullmatch(
        r"\s*\(\s*\(\s*\)\s*=>\s*\{\s*const\s+([A-Za-z_$][\w$]*)\s*=\s*(?:window\.)?state"
        r"\s*;\s*return\s+([^{};]+?)\s*;?\s*\}\s*\)\s*\(\s*\)\s*;?\s*", expression,
    )
    if not alias or "=>" in alias[2]:
        return expression
    return canonical_probe_state(alias[2], state_alias=alias[1])


def probe_state_contract(probes):
    fields = {}
    read_methods = {"includes", "startsWith", "endsWith", "indexOf", "some", "every", "find", "filter", "slice"}
    for probe in probes:
        if probe.get("input_error"):
            continue
        for key in ("expr", "before", "wait_until", "wait_after_input", "type_from"):
            expression = _state_contract_expression(probe.get(key, ""))
            for match in re.finditer(r"\bstate(?:\.\w+|\[\d+\])+", expression):
                path = match[0]
                parent, _, member = path.rpartition(".")
                if parent != "state" and (member == "length" or
                                           (member in read_methods and expression[match.end():].lstrip().startswith("("))):
                    path = parent
                fields.setdefault(path, set())
            for match in re.finditer(r"""\b(state(?:\.\w+|\[\d+\])+)\s*={2,3}\s*(['"])([\w -]+)\2""", expression):
                if not re.search(r"\btypeof\s*$", expression[:match.start()]):
                    fields.setdefault(match[1], set()).add(match[3])
    return ", ".join(path + (" (" + "/".join(sorted(labels)) + ")" if labels else "")
                     for path, labels in sorted(fields.items()))


def blank_playfield(png):
    from PIL import Image

    with Image.open(BytesIO(png)) as image:
        # Omit the resident menu and the first text row directly below it.
        colors = image.convert("RGB").crop((0, 32, image.width, image.height)).getextrema()
        return all(dark == light for dark, light in colors)


def checks_visible_movement(probe):
    position = probe.get("before", "").removeprefix("window.")
    if not re.fullmatch(r"state(?:\.\w+)*(?:\.(?:x|y|z|heading)|\.(?:player|car)[XYZ])", position):
        return False
    if "drag" in probe:
        return True
    for action in probe.get("controls", ())[::2]:
        if isinstance(action, dict) and "drag" in action:
            return True
        keys = action.get("keys", ()) if isinstance(action, dict) else (action,)
        if any(key in ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight") for key in keys):
            return True
    return False


def sustained_action(probes):
    """Find a documented hold action for a second, uninterrupted playthrough."""
    for probe in probes:
        name = probe.get("name", "").replace("_", " ")
        if not re.search(r"\b(?:fire|firing|shoot\w*|shots?|thrust|accelerat\w*)\b", name, re.I):
            continue
        keys = [key for key in probe.get("controls", ())[::2] if key]
        if len(keys) == 1 and keys[0] in ("Space", "ArrowUp", "KeyW", "KeyZ", "KeyX"):
            return keys[0]


async def playtest(preview, probes, stem, on_ready, warnings, observe=None, *, capture_root=None,
                   startup_only=False, camera=False):
    """Run probes in the game realm, where the resident Toolbox is linked."""
    from playwright.async_api import async_playwright, Error as BrowserError

    page_errors = []
    touch = any("tap" in probe or any(isinstance(action, dict) and "tap" in action
                                     for action in probe.get("controls", ())[::2]) for probe in probes)
    async with async_playwright() as pw:
        chrome = shutil.which("google-chrome") or shutil.which("google-chrome-stable")
        mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        if not chrome and mac_chrome.is_file():
            chrome = str(mac_chrome)
        browser = await pw.chromium.launch(executable_path=chrome)
        try:
            page = await browser.new_page(has_touch=touch)
            def on_page_error(exc):
                page_errors.append(str(exc))

            page.on("pageerror", on_page_error)
            page.on("console", lambda msg: warnings.append(msg.text) if msg.type == "error" else None)
            await page.goto(preview.resolve().as_uri(), wait_until="domcontentloaded")
            status = page.locator("#status")
            try:
                await page.wait_for_function("""() => {
                    const status = document.querySelector('#status');
                    const realm = document.querySelector('iframe')?.contentWindow;
                    return status?.classList.contains('error') || realm?._tbSRole === 8;
                }""")
            except BrowserError as exc:
                detail = " | ".join(page_errors or [await status.inner_text()])
                role = await page.evaluate("document.querySelector('iframe')?.contentWindow?._tbSRole ?? null")
                if role is not None:
                    detail += f". Resident role remained {role}."
                raise ValueError(f"P800 startup did not reach game role 8. Player reported: {detail}") from exc
            game = page.frames[-1]

            async def require_running_game(fault_type=GameplayFault):
                if await status.evaluate("el => el.classList.contains('error')"):
                    raise fault_type(await status.inner_text())
                fault = await game.evaluate("""() => {
                    if (window._ku_pending !== true) return null;
                    const error = window._ku_error;
                    const read = document.querySelector('canvas')?.getContext('2d')?._unboundReads?.get(error);
                    const name = error?.name || 'runtime error';
                    return read ? name + ': versioned script line ' + read.line + ' read "' +
                        read.name + '" without a binding' : name;
                }""")
                if fault:
                    raise fault_type(f"KU5P game logic stopped in Chrome with {fault}.")

            if startup_only:
                await page.evaluate("""async () => {
                    for (let i = 0; i < 3; i++) await new Promise(requestAnimationFrame);
                }""")
                await require_running_game(PlayerStartupFault)
                return
            if await status.evaluate("el => el.classList.contains('error')"):
                raise PlayerStartupFault(await status.inner_text())
            ready = await game.evaluate("""() => {
                const c = document.querySelector('canvas');
                return c.width === 800 && c.height === 600 && _tbSViewport === 0 &&
                    typeof tbCopyBits === 'function' && toolbox(0,0,0,0) === 0x17fff;
            }""")
            if not ready:
                raise ValueError("Use game role 8, viewport 0 and the 800 × 600 resident Toolbox.")
            if page_errors:
                raise ValueError("P800 startup: " + "; ".join(page_errors))
            page.remove_listener("pageerror", on_page_error)
            page.on("pageerror", lambda exc: warnings.append(str(exc)))
            registered = await game.evaluate("_tbSProgram.toUpperCase()")
            if registered != stem + ".HTM":
                raise ValueError(f"Game → Restart opens {registered or 'no title'}. "
                                 f"The exported game is {stem}.HTM. Register that exact filename.")
            await game.evaluate("document.querySelector('canvas').getContext('2d')._controlLabelReview = new Map()")
            # Read the visible player surface, not the game's emulated canvas.
            # Keep evidence local to this build, even when the preview is replaced.
            frames_dir = None
            frame_count = 0

            async def screen_png(metadata=None):
                data, scene = await page.evaluate("""() => {
                    const surface = document.querySelector('iframe')?.contentDocument?.querySelector('canvas');
                    return [document.querySelector('#screen').toDataURL('image/png'),
                            surface?.getContext('2d')?._reviewBackdrop];
                }""")
                if metadata is not None and scene:
                    metadata["backdrop"] = scene
                return base64.b64decode(data.split(",", 1)[1])

            async def capture(label, sent_actions=(), *, passed=False):
                nonlocal frames_dir, frame_count
                if capture_root is None:
                    return
                try:
                    metadata = {}
                    pixels = await screen_png(metadata)
                    if frame_count >= 9:
                        return pixels
                    if frames_dir is None:
                        frames_dir = Path(tempfile.mkdtemp(prefix="play-", dir=capture_root))
                    tag = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:48]
                    path = frames_dir / f"{frame_count:02d}-{tag}.png"
                    path.write_bytes(pixels)
                except (BrowserError, OSError, ValueError, IndexError) as exc:
                    warnings.append(f"Could not save the play frames: {exc}")
                    frame_count = 9
                    return
                frame_count += 1
                if observe is not None:
                    observe({"kind": "p800_frame", "label": label, "path": str(path), **metadata,
                             "sent_actions": list(sent_actions), "confirmed_actions": list(sent_actions) if passed else []})
                return pixels

            if capture_root is not None:
                await page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
            opening = await capture("Opening")
            unchanged_inputs = 0
            blank_inputs = 0
            invisible_moves = 0
            unchanged_reading = ""
            sent_any_input = False
            all_input_frames_match = opening is not None
            opening_clock = await game.evaluate("window._tbSClock") if opening else None

            async def capture_input(label, sent_actions=(), *, passed=False):
                nonlocal blank_inputs, unchanged_inputs, all_input_frames_match
                frame = await capture(label, sent_actions, passed=passed)
                blank_inputs = blank_inputs + 1 if frame is not None and blank_playfield(frame) else 0
                if frame is not None and frame == opening:
                    unchanged_inputs += 1
                else:
                    all_input_frames_match = False

            captured_holds = set()
            before_view = None

            async def observe_before(keys):
                nonlocal before_view
                before_view = None
                if frames_dir is None or keys in captured_holds:
                    return
                movement = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "W", "A", "S", "D", "w", "a", "s", "d"}
                if not keys[0].startswith("drag from ") and not (camera and movement.intersection(keys)):
                    return
                try:
                    before_view = await screen_png()
                except (BrowserError, OSError, ValueError, IndexError):
                    pass

            async def observe_hold(keys):
                # A sample after a whole sequence can hide an earlier input.
                # Capture before release without sending any extra controls.
                if frames_dir is None or observe is None or keys in captured_holds:
                    return
                try:
                    frame = frames_dir / f"held-{len(captured_holds):02d}.png"
                    metadata = {}
                    frame.write_bytes(await screen_png(metadata))
                    if before_view:
                        start = frames_dir / f"before-{len(captured_holds):02d}.png"
                        start.write_bytes(before_view)
                        observe({"kind": "p800_before_key", "path": str(start), "sent_actions": [],
                                 "label": "Before " + " + ".join(keys), "held": False})
                except (BrowserError, OSError, ValueError, IndexError):
                    return
                captured_holds.add(keys)
                observe({"kind": "p800_held_frame", "path": str(frame), "sent_actions": list(keys), **metadata,
                         "label": "Holding " + " + ".join(keys), "held": True})

            await require_running_game(PlayerStartupFault)
            await on_ready()
            # The plan predates the finished game's title screen. Honor a
            # visible start instruction before probing gameplay behind it.
            opening_key = await game.evaluate("document.querySelector('canvas').getContext('2d')._openingKey")
            if opening_key in ("Enter", "Space") and opening_key != opening_input(probes):
                await page.keyboard.press(opening_key, delay=90)
                await page.wait_for_timeout(400)
                sent_any_input = True
                await capture_input("Start from title", (opening_key,))
                try:
                    await require_running_game()
                except GameplayFault as exc:
                    exc.player_observation = f"The title asks for {opening_key}, but the game stopped when I pressed it."
                    raise
            published_fields = await published_probe_fields(game, probes)
            checked = []
            for probe in probes:
                evidence = {"kind": "p800_player_check", "probe": probe, "passed": False}
                before_move = await screen_png() if capture_root is not None and checks_visible_movement(probe) else None
                try:
                    frames = sum(probe.get("controls", [])[1::2]) + probe.get("wait_frames", 0)
                    passed = await asyncio.wait_for(
                        check_probe(page, game, probe, evidence, published_fields=published_fields,
                                    observe_hold=observe_hold, observe_before=observe_before), 12 + frames / 30,
                    )
                    evidence["passed"] = passed is True
                    if passed is False:
                        warnings.append(f"Gameplay check did not confirm {probe['name']}.")
                    elif passed is not True:
                        evidence["error"] = "The check returned a value instead of true or false."
                        warnings.append(f"Unusable gameplay check {probe['name']}: {evidence['error']}")
                except Exception as exc:
                    if not str(exc) and "waiting_for" in evidence:
                        evidence["error"] = f"Timed out before input waiting for {evidence['waiting_for']}."
                    elif not str(exc) and "waiting_after_input" in evidence:
                        evidence["error"] = f"Timed out after input waiting for {evidence['waiting_after_input']}."
                    else:
                        evidence["error"] = str(exc) or "Timed out waiting for game frames."
                    # Keep the complete browser stack in the trace. The player
                    # needs to know whether the test or the game stopped.
                    detail = evidence["error"].splitlines()[0]
                    if missing := re.search(r"ReferenceError: ([\w$]+) is not defined", detail):
                        warnings.append(f"Could not verify {probe['name']}. The check looked for "
                                        f"{missing[1]}, which the game does not expose.")
                    else:
                        warnings.append(f"Could not run gameplay check {probe['name']}: {detail}")
                try:
                    await require_running_game()
                except GameplayFault as exc:
                    label = probe["name"].replace("_", " ")
                    evidence.update(passed=False, error=str(exc))
                    if observe is not None:
                        observe(evidence)
                    await capture("Stopped after " + label)
                    fault = GameplayFault(f"After {probe['name']}: {exc}")
                    fault.player_observation = f"The game stopped during the check for {label}."
                    raise fault from exc
                if observe is not None:
                    observe(evidence)
                checked.append(evidence)
                if evidence.get("input_sent"):
                    sent_any_input = True
                    if before_move is not None:
                        await page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                        same_frame = before_move == await screen_png()
                        invisible_moves = invisible_moves + 1 if same_frame else 0
                        if (same_frame and evidence["passed"] and "after_value" in evidence
                                and evidence["after_value"] == evidence["before_value"]):
                            actions = ", ".join(evidence["sent_actions"])
                            unchanged_reading = (f"After {actions}, the sampled position stayed at "
                                                 f"{evidence['after_value']:.5g} and the picture was unchanged.")
                    await capture_input(probe["name"], evidence["sent_actions"], passed=evidence["passed"])
            replayed = await replay_unobserved_controls(
                page, game, checked, capture_input, require_running_game, observe,
                observe_hold=observe_hold, observe_before=observe_before,
            )
            sent_any_input = sent_any_input or replayed
            warning = ""
            if blank_inputs >= 2:
                await page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                if blank_playfield(await screen_png()):
                    warning = "The playfield stayed blank after the replayed controls."
            elif invisible_moves >= 2:
                warning = "The playfield did not visibly respond to the replayed movement controls."
            elif all_input_frames_match and unchanged_inputs >= 2:
                await page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                if await capture("After controls") == opening:
                    warning = "The visible screen stayed unchanged through the replayed controls."
            if warning:
                stopped_clock = None
                if type(opening_clock) is int and opening_clock > 0:
                    clock, pending = await game.evaluate("[window._tbSClock, window._tbSFrames?.length]")
                    if clock == opening_clock and pending == 0:
                        stopped_clock = clock
                if unchanged_reading:
                    warning += " " + unchanged_reading
                warnings.append(warning)
                if observe is not None:
                    observe({"kind": "p800_screen_static", "observation": warning, "stopped_frame_clock": stopped_clock})
            labels = await game.evaluate("""() => Array.from(
                document.querySelector('canvas').getContext('2d')._controlLabelReview || []
            ).filter(([, reading]) => reading.confirmed)
              .map(([label, reading]) => [reading.label || label, reading.issue, reading.x, reading.y,
                                         reading.width, reading.height])""")
            menu_labels = set()
            direction_positions = set()
            for label, issue, x, y, *size in labels:
                if issue == "direction":
                    direction_positions.add((x, y))
                    continue
                if issue == "overlap":
                    warning = f'The HUD labels "{label}" overlap during play.'
                    if len(size) == 2 and all(size):
                        warning = f'The HUD labels "{label}" overlap in a {size[0]} × {size[1]} pixel area.'
                elif issue in ("menu", "systemIcon"):
                    position_and_caption = (x, y, re.sub(r"\d+", "#", label))
                    if position_and_caption in menu_labels:
                        continue
                    menu_labels.add(position_and_caption)
                    warning = (f'The system menu icon covers lettering in "{label}".' if issue == "systemIcon"
                               else f'The label "{label}" crosses into the menu bar.')
                else:
                    warning = f'Part of the control label "{label}" was outside the screen.'
                warnings.append(warning)
                if observe is not None:
                    kind = "p800_clipped_control" if issue == "edge" else "p800_hud_label"
                    observe({"kind": kind, "observation": warning})
            # Each reading has a distinct label. Ignore a single animated indicator.
            if len(direction_positions) >= 2:
                warning = "Different direction arrows rendered as identical question marks."
                warnings.append(warning)
                if observe is not None:
                    observe({"kind": "p800_control_glyphs", "observation": warning})
            missing_art = await game.evaluate("""played => {
                const ctx = document.querySelector('canvas').getContext('2d');
                if (ctx._packedImageLoaded) {
                    if (played && ctx._packedImageDrawn === false)
                        return "Artwork loaded, but no sprite pixels were drawn directly to the display before or during the replay.";
                    return null;
                }
                if (ctx._missingPng) return `The game requested ${ctx._missingPng}, but none of its image requests loaded from the packed artwork.`;
                if (played && ctx._packedImageLoaded === false) return "None of the supplied artwork loaded during the replayed controls.";
            }""", sent_any_input)
            if missing_art:
                warnings.append(missing_art)
                if observe is not None:
                    observe({"kind": "p800_missing_art", "observation": missing_art})
            sound_button = page.locator("#sound")
            await sound_button.click()
            await page.wait_for_function(
                "document.querySelector('#sound').textContent === 'Sound on'", timeout=3000
            )
            await sound_button.click()
            await require_running_game()
            # Short controls interleaved with resets can miss a crash when the
            # first wave reaches the player. Replay from a clean launch.
            key = sustained_action(probes)
            start = opening_key or opening_input(probes)
            if key and start in ("Enter", "Space", key):
                await page.reload(wait_until="domcontentloaded")
                await page.wait_for_function("""() => document.querySelector('#status').classList.contains('error')
                    || document.querySelector('iframe')?.contentWindow?._tbSRole === 8""")
                game = page.frames[-1]
                await require_running_game(PlayerStartupFault)
                await page.keyboard.press(start, delay=90)
                await page.wait_for_timeout(1000)
                await page.keyboard.down(key)
                try:
                    for _ in range(9):
                        await page.wait_for_timeout(1000)
                        await require_running_game()
                except GameplayFault as exc:
                    await capture("Stopped while holding " + key)
                    fault = GameplayFault(f"After {start}, holding {key}: {exc}")
                    fault.player_observation = f"The game stopped when I pressed {start} and held {key}."
                    raise fault from exc
                finally:
                    await page.keyboard.up(key)
                if observe:
                    observe({"kind": "p800_sustained_input", "start": start, "held_key": key})
        except BrowserError as exc:
            raise ValueError(f"P800 Chrome check: {exc}") from exc
        finally:
            await browser.close()


def logic_boundary_warning(html):
    """Flag collections passed from the versioned logic to the drawing script."""
    if "data-ku5p-logic" not in html.lower():
        return ""
    import esprima

    def nodes(tree, *, nested=False):
        stack = [tree]
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, dict):
                yield item
                if nested or item.get("type") not in ("FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"):
                    stack.extend(item.values())

    collections, calls = set(), set()
    for script in re.finditer(r"<script\b([^>]*)>(.*?)</script>", html, re.S | re.I):
        try:
            body = esprima.parseScript(script[2]).toDict()["body"]
        except (esprima.Error, RecursionError, ValueError):
            continue
        if "data-ku5p-logic" in script[1].lower():
            for fn in body:
                if fn["type"] != "FunctionDeclaration":
                    continue
                local, reassigned, returned = set(), set(), set()
                literals = ("ArrayExpression", "ObjectExpression")
                for node in nodes(fn["body"]):
                    kind = node.get("type")
                    if kind == "VariableDeclarator" and (node.get("init") or {}).get("type") in literals:
                        if node["id"]["type"] == "Identifier":
                            local.add(node["id"]["name"])
                    elif kind == "AssignmentExpression" and node["left"]["type"] == "Identifier":
                        reassigned.add(node["left"]["name"])
                    elif kind == "ReturnStatement":
                        value = node.get("argument") or {}
                        if value.get("type") in literals:
                            collections.add(fn["id"]["name"])
                        elif value.get("type") == "Identifier":
                            returned.add(value["name"])
                if returned & (local - reassigned):
                    collections.add(fn["id"]["name"])
        else:
            # Include calls inside the game's main loop and closures.
            calls.update(node["callee"]["name"] for node in nodes(body, nested=True)
                         if node.get("type") == "CallExpression" and node["callee"]["type"] == "Identifier")
    if affected := sorted(collections & calls):
        return ("Check " + ", ".join(affected) + ". A collection returned by versioned logic "
                "is opaque to the drawing script. Reading its items there can silently give undefined. "
                "Exchange only numbers and booleans between these scripts.")
    return ""


def named_array_locations(html, length):
    """Locate original native array literals matching a hardware-model fault."""
    import esprima

    matches = []
    for script in re.finditer(r"<script\b([^>]*)>(.*?)</script>", html, re.S | re.I):
        if re.search(r"""data-ku5p-logic|data-host\s*=\s*["']chrome["']""", script[1], re.I):
            continue
        try:
            tree = esprima.parseScript(script[2], loc=True).toDict()
        except (esprima.Error, RecursionError):
            continue
        offset = html.count("\n", 0, script.start(2))
        nodes = [tree]
        while nodes:
            node = nodes.pop()
            if isinstance(node, list):
                nodes.extend(node)
            elif isinstance(node, dict):
                array = node.get("init") or {}
                if (node.get("type") == "VariableDeclarator" and array.get("type") == "ArrayExpression"
                        and len(array["elements"]) == length and node["id"].get("name")):
                    matches.append(f'{node["id"]["name"]} at HTML line {offset + array["loc"]["start"]["line"]}')
                nodes.extend(value for value in node.values() if isinstance(value, (dict, list)))
    return matches


def board_headroom(certification):
    """Give repairs the current build's nearly exhausted resources, never a new cap."""
    usage = certification.get("usage", {})
    limits = certification.get("limits", {})
    tight = []
    for key, label in (("variables", "variable slots"), ("names", "compiled names"),
                       ("code_bytes_including_trailers", "program bytes"), ("name_bytes", "name bytes")):
        used, limit = usage.get(key), limits.get(key)
        if type(used) is int and type(limit) is int and limit > 0 and 9 * limit <= 10 * used <= 10 * limit:
            tight.append(f"{limit - used} {label} left out of {limit}")
    return "KU5P has " + ", ".join(tight) + "." if tight else ""


def capacity_feedback(diagnostic):
    """Send precise resource failures back through the local agent's repair loop."""
    limits = (
        (r"executable (\d+) words > CODE_WORDS (\d+)", "compiled program words",
         "Consolidate repeated operations and data. Removing comments or shortening identifiers "
         "will not reduce the instruction count. Preserve gameplay, animation and controls."),
        (r"n_vars (\d+) > MAX_VARS (\d+)", "variable slots",
         "The limit includes the resident Toolbox. Preserve the game and its original controls."),
        (r"name count (\d+) > NAME_CAP (\d+)", "compiled names", "Reuse names and constant labels."),
        (r"string table overflow \((\d+) > (\d+)\)", "native name-table entries",
         "Reuse a fixed palette." if "part of an RGB color" in diagnostic else "Reuse text values generated during play."),
        (r"name bytes (\d+) > NAME_BYTES (\d+)", "string bytes",
         "Shorten long strings and avoid retaining changing text."),
        (r"object slots (\d+) > (\d+)", "object fields",
         "Group related fields into smaller records."),
        (r"array length (\d+) > (\d+)", "array elements",
         "Use a packed numeric buffer for large grids or split the collection."),
    )
    if heap := re.search(r"object heap overflow \((\d+) > (\d+)\)", diagnostic):
        return (f"\nThe live-object pool was full at {heap[2]}. Allocation {heap[1]} was the first to fail. "
                "The run stopped before the total demand could be measured. "
                "Keep the original scene and gameplay.")
    for pattern, unit, advice in limits:
        if match := re.search(pattern, diagnostic):
            used, limit = map(int, match.groups())
            if unit == "object fields" and re.search(r"writing key ['\"]\d+['\"]", diagnostic):
                advice = ("An indexed collection filled this record. Keep large numeric collections packed "
                          "and expose only the live fields needed for playback.")
            return f"\n{used} {unit}, {used-limit} over the {limit} limit. {advice}"
    return ""


def release_name_check(certification, capabilities):
    """Compare the linked image with the selected physical release."""
    if capabilities is None:
        return None
    used = certification.get("usage", {}).get("names")
    limit = capabilities["limits"]["names"]
    release = capabilities.get("source_commit", "unknown release")
    if type(used) is not int:
        return f"KU5P release {release[:12]}: compiled native name count is unavailable."
    if used > limit:
        return (f"KU5P release {release[:12]} supports {limit:,} native names. "
                f"This linked game uses {used:,}.")
    runtime_used = certification.get("model_native_names")
    if type(runtime_used) is int and runtime_used > limit:
        return (f"KU5P release {release[:12]} supports {limit:,} native names. "
                f"The model used {runtime_used:,} during startup and input checks.")
    return None


def opening_input(probes):
    """Return the first unconditional player control for the board model."""
    probe = next((probe for probe in probes if player_action(probe)), None)
    if probe is None or "wait_until" in probe or "type_from" in probe:
        return None
    for action in P800_POINTER_ACTIONS:
        if action in probe:
            return {"click" if action == "tap" else action: probe[action]}
    if probe["expr"] == "p800.moveRight":
        return "ArrowRight"
    action = next((key for key in probe.get("controls", ())[::2] if key is not None), None)
    return {"click": action["tap"]} if isinstance(action, dict) and "tap" in action else action


# A real 800png opening completed the model and first input in about
# three minutes with no scanline heartbeat during its slowest interval.
FULL_MODEL_IDLE_SECONDS = 480


async def full_model_output(proc, *, idle_seconds=FULL_MODEL_IDLE_SECONDS):
    """Give each completed KU5P frame its own time to run on the host CPU."""
    async def read_diagnostics():
        chunks = []
        while chunk := await asyncio.wait_for(proc.stderr.read(8192), timeout=idle_seconds):
            chunks.append(chunk)
        await asyncio.wait_for(proc.wait(), timeout=idle_seconds)
        return b"".join(chunks)

    output, error = await asyncio.gather(proc.stdout.read(), read_diagnostics())
    return output, b"\n".join(line for line in error.splitlines() if line not in {
        b"KU5P model loaded the image.", b"KU5P model completed a frame.",
        b"KU5P model advanced across 100 new scanlines."
    })


async def validate(source, stem, probes, root, sheets=(), *, browser=None, observe=None, board_capabilities=None,
                   camera=False):
    """Open the portable game on startup. Run gameplay probes in a separate browser."""
    from tools import native_canvas_runtime_error

    runtime_error = native_canvas_runtime_error(source.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        preview = Path(tmp) / "preview.html"
        export = Path(tmp) / "for_storage"
        first_input = opening_input(probes)

        def save_failed_preview(error, candidate, heading):
            if not candidate.is_file():
                return
            banner = (
                '<aside role="status" style="padding:6px 12px;background:#632b13;color:#fff">'
                f'<strong>{escape(heading)}</strong> · '
                f'{escape(str(error).splitlines()[0])}</aside>'
            )
            marked = Path(tmp) / "failed.html"
            marked.write_text(candidate.read_text().replace("<body>", "<body>\n" + banner, 1))
            error.preview = marked.replace(failed_preview_path(source))

        async def run_board_check(target, *, full=False, chrome_only=False):
            mode = ("--chrome-only",) if chrome_only else (
                "--export-dir", str(export.resolve()), "--preview-on-inconclusive", "--preview-on-failure")
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(root / "tools/p800_preview.py"), str(source.resolve()), str(target),
                "--stem", stem, *mode,
                *(("--full-model-check",) if full else ()),
                *(("--first-input", json.dumps(first_input)) if first_input is not None else ()),
                *(arg for sheet in sheets for arg in ("--sheet", sheet)),
                cwd=root, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await full_model_output(proc) if full else await proc.communicate()
                return proc.returncode, out, err
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

        if runtime_error:
            error = P800ValidationError(runtime_error)
            error.stage = "board"
            if not (await run_board_check(preview, chrome_only=True))[0]:
                save_failed_preview(error, preview, "Chrome only · KU5P validation failed")
            raise error
        code, out, err = await run_board_check(preview)
        full_check_stalled = False
        if not code and json.loads(out)["model_status"] == "inconclusive":
            full_preview = Path(tmp) / "full-preview.html"
            try:
                code, out, err = await run_board_check(full_preview, full=True)
            except TimeoutError:
                full_check_stalled = True
                if observe is not None:
                    observe({"kind": "p800_full_model_check", "result": "timed_out"})
            else:
                if observe is not None:
                    observe({"kind": "p800_full_model_check", "result": "failed" if code else "completed"})
                if full_preview.is_file():
                    full_preview.replace(preview)
        board_error = None
        if code:
            diagnostic = (err or out).decode(errors="replace").strip()
            pending_feature = re.search(
                r"Unsupported constructor in (?:versioned )?game logic: new Float32Array\b"
                r"|\.(?:width|height|naturalWidth|naturalHeight|complete) is unavailable on KU5P\b"
                r"|\barray length \d+ > 128 at IP \d+\b",
                diagnostic,
            )
            if not pending_feature:
                diagnostic += capacity_feedback(diagnostic)
            if "16-slot call scope" in diagnostic and " parameters (name " in diagnostic:
                diagnostic += "\nReduce the named function’s parameter count. Group related arguments."
            size = re.search(r"array length (\d+) > \d+", diagnostic)
            if size:
                matches = named_array_locations(source.read_text(), int(size[1]))
                if matches:
                    diagnostic += "\nMatching native array literals: " + ", ".join(matches)
            if preview.is_file() and not pending_feature:
                try:
                    # Let Chrome finish its 30-second role check and report
                    # the status it saw, even if the KU5P model failed first.
                    await asyncio.wait_for(playtest(preview, [], stem, None, [], startup_only=True), 45)
                except PlayerStartupFault as exc:
                    diagnostic += f"\nChrome startup: {exc}"
                    if observe is not None:
                        observe({"kind": "p800_draft_startup", "status": "stopped"})
                except Exception as exc:
                    # An optional browser diagnostic must preserve the original board fault.
                    detail = str(exc) or type(exc).__name__
                    if detail.startswith("P800 startup did not reach game role 8."):
                        diagnostic += f"\nChrome startup unverified: {detail}"
                    if observe is not None:
                        observe({"kind": "p800_diagnostic_unavailable", "detail": detail})
                else:
                    if observe is not None:
                        observe({"kind": "p800_draft_startup", "status": "opened"})
            board_error = P800ValidationError("KU5P compile/model: " + diagnostic)
            board_error.stage = "board"
            save_failed_preview(board_error, preview, "Chrome only · KU5P validation failed")
            if not board_error.preview or not pending_feature:
                raise board_error
            certification = {"model_status": "rejected", "diagnostic": diagnostic}
        else:
            certification = json.loads(out.decode())
            if full_check_stalled:
                certification["model_warning"] = (
                    f"KU5P startup unverified: full verification made no reported progress for {FULL_MODEL_IDLE_SECONDS} seconds."
                )
        if observe is not None:
            observe({"kind": "p800_board_check", "model_status": certification["model_status"],
                     "headroom": board_headroom(certification),
                     "usage": certification.get("usage", {}),
                     "first_input": certification.get("first_input"),
                     "model_native_names": certification.get("model_native_names"),
                     "program_sha256": certification.get("program_sha256"),
                     "verifier_sha256": certification.get("verifier_sha256"),
                     "model_warning": certification.get("model_warning"),
                     "diagnostic": certification.get("diagnostic")})
        published = False
        target = board_error.preview if board_error else preview_path(source)

        async def publish():
            nonlocal published
            if not board_error:
                preview.replace(target)
            published = True
            if observe is not None:
                observe({"kind": "p800_browser_ready"})
            if browser is not None:
                await browser.open_url(target.resolve().as_uri())

        warnings = [certification["model_warning"]] if "model_warning" in certification else []
        browser_failure_heading = f"KU5P model {certification['model_status']} · Chrome check failed"
        if not board_error and (release_warning := release_name_check(certification, board_capabilities)):
            warnings.append(release_warning)
        try:
            await playtest(preview, probes, stem, publish, warnings, observe,
                           capture_root=source.parent if observe is not None else None, camera=camera)
        except GameplayFault as exc:
            if board_error:
                exc.preview = target
            else:
                candidate = target if published else preview
                save_failed_preview(exc, candidate, browser_failure_heading)
                if published and exc.preview:
                    candidate.unlink()
            raise
        except (ValueError, TimeoutError) as exc:
            if not published:
                error = P800ValidationError(str(exc) or "Chrome startup timed out.")
                error.runtime_stopped = isinstance(exc, PlayerStartupFault)
                if board_error:
                    error.preview = target
                else:
                    save_failed_preview(error, preview, browser_failure_heading)
                raise error from exc
            warnings.append(f"Gameplay checks incomplete: {exc or 'timed out'}")
        destination = source.parent / "for_storage"
        if export.is_dir():
            # A new revision can remove art or audio. Keep only its files.
            previous = Path(tmp) / "previous-storage"
            if destination.is_dir():
                destination.rename(previous)
            try:
                export.replace(destination)
            except OSError:
                if previous.is_dir():
                    previous.rename(destination)
                raise
            if observe is not None:
                observe({"kind": "p800_board_export"})
        return warnings


def seed_sheets(seed, output, stem):
    """Restore pack order and crop names when a saved game is opened for editing."""
    seed_stem = jmr_title_stem(seed.stem)
    manifest = seed.with_suffix(".p800-atlas.json")
    if manifest.is_file():
        layout = json.loads(manifest.read_text())
    else:
        # Builds predating the manifest have numbered sheets alongside the game.
        files = sorted((int(m[1]), f) for f in seed.parent.glob(f"{seed_stem}-*.png")
                       if (m := re.fullmatch(re.escape(seed_stem) + r"-(\d+)\.png", f.name)))
        layout = [{"file": f.name, "names": [f.stem]} for _, f in files]
    sheets = {}
    for index, item in enumerate(layout):
        filename = item["file"]
        if filename != f"{seed_stem}-{index}.png":
            raise ValueError(f"Expected sheet {seed_stem}-{index}.png, found {filename}.")
        src = seed.parent / filename
        dst = output / f"{stem}-{index}.png"
        if not src.is_file():
            raise ValueError(f"Missing saved P800 sheet: {filename}")
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        for name in item["names"]:
            sheets[name] = dst
    return sheets


_OPENING_CONTROL = "If a start key is needed and the brief leaves it open, show and use Enter."

P800_PROBE_RULES = PLAYER_ROUTE + " " + _OPENING_CONTROL + """
Return <probes> containing a short JSON array. Each check continues from the last. Start once if required, make progress with the original controls, then restart. Each check needs a name for the visible outcome and a boolean expr reading live window.state.
Use single expressions with direct state.field reads in every check and sample. Choose one field per fact and keep its type consistent. Avoid declarations, loops, return statements, alternative field names and tests of the desktop's text. Check the effect of a control against the value just before the input, especially if the game also changes on its own.
Include the actual input in each action check alongside name and expr. Checks without inputs only observe.
• For keys supply controls, a flat list alternating actual key and positive frame count. A tap such as ["Space",1] lasts one frame. A null key waits after release. A chord uses keys and frames.
• click or tap holds a pixel pair inside the 800 × 600 screen. drag holds two pairs.
Optional fields are siblings of expr. before is a string expression reading the value to compare. Its result is already a snapshot. Read a value or an object directly without converting it to text. wait_until waits before pressing a key. Use wait_after_input for the expected result of the action. Check only fields the game actually exposes. Do not predict random positions. wait_frames is a delay after release. Omit it to check while held."""

P800_ASSET_RULES = """Return <assets> containing a single JSON array of images. Each entry needs name, size, view and prompt. In view, describe the camera angle and the visible side of the subject. Keep the ground, playing surface and borders separate from moving sprites. Match the scale and alignment of related poses. For a moving subject, say where its front points on screen. Repeat the view on every pose, scenery image and tile. Use prompt for the subject, action and art style.
The artist receives the view and prompt together for each single image. In both fields describe only what belongs in that image. For a playable backdrop describe only a distant surface, palette, light and texture. Anything the player can touch, land on, collect or collide with belongs in a separate layer. Even empty platforms and hazards must line up with real collisions. Omit titles and avoid lists of excluded objects. Give each sprite a single large silhouette filling the crop. One pose means one figure, never successive poses side by side.
Request a separate image for every pose. The exporter packs the sheets. Give related poses the same size and name prefix. Use from_image for their shared reference pose and bg_ for scenery.
Reuse scenery. The art bank holds 16 MiB."""

P800_BUILD_RULES = """The game is one offline HTML file with inline scripts and one 800 × 600 canvas. Follow the brief's name, cast, stages, rules and art direction.
Use the resident KU5P Toolbox for input and timing. Its functions are already loaded. Call them directly without importing a script. The desktop covers rows 0–21. Fit every letter below the menu, including the part above its baseline. Leave a full line of clearance before the first score baseline. Keep all play and controls in rows 22–599. Use ASCII labels. Each bitmap character occupies one square at the font size rounded to 8 pixels. Give labels room and split long lines.
Draw scenery, text, effects and packed art directly on the board’s single framebuffer with one named 2D context. Canvas-to-canvas copies are unavailable. Leave card registration, game role and viewport setup to the exporter. Keep the About title short.
tbSessionListen takes an event name and handler. The keyboard handler receives an event object. Read its key property on keydown and keyup. A pointer press uses the position of that press, even before the next frame. tbSessionFrame runs its callback once. For continuous play, each frame must request the next one. Support restart.
Use the game clock and a reusable palette. Ordinary scripts support native Math.sin, cos, tan, asin, acos, atan, atan2, sqrt, hypot, pow, exp, log, abs, min, max, floor, ceil, round, trunc, sign, random, imul and clz32. Use Math.pow for powers. Number.isFinite, isInteger, isNaN, isSafeInteger and try/catch/finally/throw work across calls.
Keep drawing, input, sprites and live window.state in ordinary script. Initialize the state object before the first reset, publish the same object on window.state and update its plain data fields in place. Avoid object accessors and methods inside state records. All eight native buffers are available here (Uint8Array, Int8Array, Uint16Array, Int16Array, Uint32Array, Int32Array, Float32Array, Float64Array). Use fill, set and subarray. Allocate maps, depth buffers and queues once and reuse them.
Preserve the requested level size. HyperRAM supports more than 960 live objects and records wider than 64 fields. Preallocate new Array(n) for up to 65,535 mixed entries and avoid stretching a small list with .length. The compiler handles more than 16 locals. Ordinary games can use Object.keys, Object.entries, list.shift() and padStart.
For destructuring, spread, Set or collection callbacks, optionally place <script data-ku5p-logic> before the drawing script and begin it with the directive "use ku5p 1". Within that versioned script declare named functions at top level only. Exchange numbers and booleans between blocks. In versioned logic call Math functions directly. Use ordinary script for Int8Array, Float64Array, subarray and set.
Use data-ku5p-canvas for nested transform saves, rotations or clipping. Repaint moving scenes opaquely.
Card sprites expose width, height, naturalWidth, naturalHeight and complete. Web Audio and AudioContext are unavailable, even as fallbacks. For requested audio call the global native function sound directly or use supplied PCM WAV clips. The Toolbox has no sound method. The sound arguments in order are channel (0–2 square, 3 noise), frequency in Hz, volume (0–15), duration in frames and pitch change in Hz per frame."""


def build_game_task(request, probes, layout, *, continuing):
    """Keep the brief, the observable state contract, and the actual art in the build request."""
    lines = [request]
    if continuing:
        lines.append("Preserve the current controls, opening and gameplay unless the player requests a change.")
    else:
        lines.append(_OPENING_CONTROL)
        lines.append("Make the first challenge readable at play size. Show where to act, the response to the original control, and the resulting progress.")
        if contract := probe_state_contract(probes):
            lines.append("Expose these live fields on window.state: " + contract)
    if not continuing and any(probe["expr"] == "p800.moveRight" for probe in probes):
        lines.append("The movement check reads state.player.x.")
    if layout:
        sheets = []
        for index, sheet in enumerate(layout):
            width, height = sheet["cell_w"], sheet["cell_h"]
            crops = {name: [frame * width, 0, width, height] for frame, name in enumerate(sheet["names"])}
            sheets.append({"src": f"jmr:spr:{index}", "crops": crops})
        lines.append("Packed sprites (crop x, y, width, height): " + json.dumps(sheets, separators=(",", ":")))
        lines.append("In the game script create one Image per sheet and assign its src the exact quoted card address. "
                     "The board needs all addresses as complete string literals at compile time. "
                     "HTML image tags alone are invisible to the board. Draw each crop for its named pose or scene.")
    return "\n".join(lines) + "\n"


def describe_asset(spec, art_reference, *, surface, scene=False):
    """Select the right art pipeline without copying scene props into every pose."""
    backdrop = re.match(r"(?:(?:opening|title|menu|loading|ending|full)[- ]screen |full[- ]bleed )"
                        r"(?:backdrop|background)\b", spec.get("view", ""), re.I)
    spec["_p800_art"] = "tile" if surface else "scene" if scene or backdrop or spec["name"].startswith("bg_") else "sprite"
    if art_reference:
        spec["art_reference"] = art_reference


def clean_asset_roster(reply):
    """Normalize complete rosters without changing their names, sizes, or descriptions."""
    tag = re.search(r"<assets>\s*(.*?)\s*</assets>", reply, re.I | re.S)
    if tag is None:
        return reply
    body = tag[1]
    if body.startswith("<asset "):
        try:
            records = ElementTree.fromstring(tag[0])
        except ElementTree.ParseError:
            return reply
        if len(records) and all(record.tag == "asset" and not len(record) and not (record.text or "").strip()
                                for record in records):
            body = json.dumps([record.attrib for record in records], ensure_ascii=False)
    if body.startswith("{") and body.endswith("}"):
        # Distinguish a complete container from a sequence of individual poses.
        # Only tolerate a redundant closer after a fully decoded roster.
        try:
            wrapper, end = json.JSONDecoder().raw_decode(body)
        except ValueError:
            wrapper, end = {}, 0
        arrays = [wrapper[key] for key in ("images", "sprites", "assets", "items", "list")
                  if isinstance(wrapper.get(key), list)]
        if arrays:
            if len(arrays) != 1 or not arrays[0] or body[end:].strip() not in ("", "}"):
                return reply
            body = json.dumps(arrays[0], ensure_ascii=False)
        else:
            body = "[" + body + "]"
    token = re.compile(
        r'"(?:[^"\\]|\\.)*"|(?P<key>\b(?:name|size|view|prompt|from_image)\b)(?=\s*:)'
        r'|(?P<extra>,)(?=\s*[}\]])|(?P<missing>})(?=\s*{)'
    )

    def replacement(match):
        if match["key"]:
            return json.dumps(match["key"])
        if match["extra"]:
            return ""
        return "}," if match["missing"] else match[0]

    body = token.sub(replacement, body)
    try:
        json.loads(body)
    except ValueError:
        return reply
    return reply[:tag.start(1)] + body + reply[tag.end(1):]


async def run_game(agent, goal, *, continuation=False, plan_only=False, patch_only=False):
    from contextlib import aclosing

    tasks = []
    try:
        agent.out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=agent.out_path.parent) as scratch:
            run = _run_game(agent, goal, continuation, plan_only, patch_only, tasks, Path(scratch))
            async with aclosing(run) as events:
                async for event in events:
                    yield event
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def _run_game(agent, goal, continuation, plan_only, patch_only, review_tasks, scratch):
    from agent import AgentEvent
    from backend import _DEEPSEEK_PREFIXES, _mlx_cluster_prefix, classify_model_modality, managed_ada_model
    from p800_library import pending_repair_key, read_pending_repair, save_pending_repair
    from player_review import p800_art_digest, p800_feedback_frames, p800_player_retest, saved_p800_retest

    root = machine_root()
    path = agent.out_path
    stem = jmr_title_stem(path.stem)
    if stem == "FINDER":
        stem = "FINDGAME"
    board_rules = f"{P800_BUILD_RULES}\nUse {stem}.HTM on the card and the game's requested name on screen."
    backend = agent.get_backend("coder")
    info = backend.info
    parallel_review = _mlx_cluster_prefix(info.model, getattr(info, "endpoint", None)) in _DEEPSEEK_PREFIXES
    ada_qwen = info.name == "vllm" and managed_ada_model(info.model, info.endpoint)
    retry_empty_build = False
    stop = agent._ensure_stop_event()
    stop.clear()

    token_callback = agent._role_token_cb("coder")
    token_callback.on_thinking = agent._thinking_cb_wrapper

    async def ask(task, instructions, *, stream=False, stage="p800_probe", retry=False, frames=(),
                  player_edit=False):
        nonlocal retry_empty_build
        if stop.is_set():
            raise asyncio.CancelledError
        message = {"role": "user", "content": task}
        attachment = agent._next_image_bytes if stage == "p800_build" else None
        if attachment and not ada_qwen and classify_model_modality(info.model) == "vlm":
            message["images"] = [attachment]
            message["content"] += "\nAttached image from the player."
            if player_notes and needs_guide(brief, player_notes[-1:]):
                reference = await capture_reference(path.parent, layout, frames, attachment)
                if reference:
                    guide, caption = reference
                    message["images"] = [guide, attachment]
                    message["content"] += "\nFirst image: " + caption + " Second image: original player view."
                    agent._trace({"kind": "scene_guide", "label": caption})
            agent._next_image_bytes = None
            agent._trace({"kind": "p800_player_image", "stage": stage})
        elif stage == "p800_build" and classify_model_modality(info.model) == "vlm" and not ada_qwen:
            pictures = []
            labels = []
            for frame in frames:
                try:
                    pixels = Path(frame["path"]).read_bytes()
                except OSError:
                    continue
                pictures.append(pixels)
                actions = frame.get("sent_actions")
                labels.append("After " + ", ".join(actions) if actions and not frame.get("held") else frame["label"])
            if layout and (pictures or not source and attempt == 1) and needs_guide(brief, player_notes):
                reference = await scene_reference(path.parent, layout, frames)
                if reference:
                    guide, caption = reference
                    pictures = [guide, *pictures[-1:]]
                    labels = ["Backdrop guide", *labels[-1:]]
                    message["content"] += "\n" + caption
                    agent._trace({"kind": "scene_guide", "label": caption})
            if pictures:
                message["images"] = pictures
                if frames:
                    message["content"] += "\nChrome frames in order: " + " → ".join(labels) + "."
                    if len(frames) == len(pictures) == 2 and labels[0] != "Backdrop guide":
                        from player_review import frame_evidence
                        evidence = frame_evidence(frames[0]["path"], frames[1]["path"])
                        if evidence:
                            message["content"] += "\n" + evidence
                agent._trace({"kind": "p800_repair_frames", "labels": labels})
        if getattr(agent, "_document_paths", None):
            from document_refs import preview
            message["content"] += await asyncio.to_thread(preview, agent)
        messages = [dict(role="system", content=instructions), message]
        if ada_qwen and stream:
            stream_stage = "p800_plan"
            if stage == "p800_build":
                stream_stage = "fix" if source else "first_build"
                if retry_empty_build:
                    stream_stage = "p800_direct_retry"
            if stage in ("p800_continue", "p800_plan_retry", "p800_probe"):
                stream_stage = "p800_direct_retry"
            agent._messages = messages
            text = await agent._stream(token_callback, stage=stream_stage)
            if stop.is_set():
                raise asyncio.CancelledError
            agent._trace({"kind": "assistant_reply", "stage": stage, "content": text})
            if stage == "p800_build":
                retry_empty_build = not text.strip()
                if retry_empty_build:
                    raise ValueError("The model returned no visible code.")
            return text
        options = {"num_ctx": agent.num_ctx, "_stage": stage, "_p800_mode": True}
        if stage == "p800_plan" and native_art:
            options["_controls_only"] = True
        if player_edit:
            options["_p800_player_edit"] = True
        elif retry:
            options["_p800_retry"] = True
        if (stage in ("p800_plan", "p800_plan_retry", "p800_probe")
                and (limit := agent._plan_stage_max_tokens(use_default=False))):
            options["max_tokens"] = limit
        if getattr(agent, "_p800_batch", False):
            options["_p800_batch"] = True
            if hasattr(agent, "_p800_queue"):
                agent._p800_queue(stage)
        if stop.is_set():
            raise asyncio.CancelledError

        def progress(label, current, total):
            agent._stream_progress_stage = label
            agent._stream_progress_current = current
            agent._stream_progress_total = total

        progress("", 0, 0)
        response = await backend.stream_chat(
            messages, options=options, cancel_event=stop,
            on_token=token_callback if stream else None,
            **({"on_progress": progress} if info.name == "mlx" else {}),
        )
        agent._archive_reply(getattr(response, "text", ""))
        if stop.is_set():
            raise asyncio.CancelledError
        failure = next((flag for flag in ("connection_failed", "crashed", "looped", "stalled")
                        if getattr(response, flag, False)), None)
        if failure:
            detail = getattr(response, "error_message", None) or getattr(response, "loop_kind", None)
            agent._trace({
                "kind": "p800_stream_diagnostic", "stage": stage, "reason": failure, "detail": detail,
                "duration_s": getattr(response, "duration_s", None),
                "content_chunks": getattr(response, "tokens", None),
                "thinking_chunks": getattr(response, "thinking_tokens", None),
            })
            reason = failure.replace("_", " ")
            raise P800ModelStreamError(f"{stage} {reason}" + (f": {detail}" if detail else "."))
        agent._trace({
            "kind": "assistant_reply", "stage": stage, "content": response.text,
            "prompt_chars": len(instructions) + len(task),
            "completion_tokens": getattr(response, "completion_tokens", None),
            "thinking_chunks": getattr(response, "thinking_tokens", None),
            "max_tokens_hit": getattr(response, "max_tokens_hit", None),
        })
        if stage == "p800_build" and not response.text.strip():
            reason = "The model returned no visible output."
            if getattr(response, "max_tokens_hit", False):
                reason = "The model reached its output limit before returning any visible output."
            raise ValueError(reason)
        return response.text

    if not continuation:
        agent._goal = goal
        agent._p800_sheets = {}
        agent._p800_poses = {}
        agent._p800_retained_source = None
    source = ""
    seed_retest = ""
    sheets = dict(getattr(agent, "_p800_sheets", {}))
    if continuation or patch_only or agent.seed_file:
        kept = getattr(agent, "_p800_retained_source", None) if continuation else None
        seed = (kept or path) if continuation else (agent.seed_file or path)
        source = seed.read_text()
        if kept or not sheets:
            seed_assets = kept or getattr(agent, "_p800_seed_assets", seed)
            art = seed_assets
            archive = seed.with_suffix(".p800-art")
            if archive.is_dir():
                manifest, = archive.glob("*.p800-atlas.json")
                art = archive / (manifest.name.removesuffix(".p800-atlas.json") + ".html")
            sheets = seed_sheets(art, path.parent, stem)
            if seed_assets.parent != path.parent:
                for wav in seed_assets.parent.glob("*"):
                    if wav.is_file() and wav.suffix.lower() == ".wav":
                        shutil.copyfile(wav, path.parent / wav.name)
        if parallel_review and not plan_only:
            seed_retest = saved_p800_retest(seed, sheets.values())
    brief = agent._goal if continuation else goal
    yield AgentEvent("phase", "Preparing P800 controls and art")
    request = brief.strip()
    from prompt_library import catalog_record
    record = catalog_record(request, p800_mode=True)
    art_method = record.get("p800_art_mode")
    # Older sessions stored these fields in the request itself.
    game_class = re.search(r"\bGame class: ([a-z0-9-]+)\.\s*$", request)
    game_request = "Game request: " + (request[:game_class.start()].rstrip() if game_class else request)
    if continuation:
        game_request += "\nRequested change: " + goal
    art_match = re.search(r"\bArt reference: (.+?)(?:\. Game class:|$)", request)
    art_reference = art_match[1].strip().rstrip(".") if art_match else ""
    art_reference = record.get("p800_art_reference") or art_reference
    outline_id = record.get("p800_outline") or record.get("expect", {}).get("outline")
    if game_class:
        outline_id = "outline-" + game_class[1]
    replay_request = game_request
    art_view = ""
    if outline_id and (outline := agent._memory._outline_item_by_id(outline_id)):
        replay_goal = outline.item.recipe.get("p800_playtest")
        if isinstance(replay_goal, str) and replay_goal:
            replay_request += "\nChoose tests from the brief and its original controls. Optional category ideas, when relevant: " + replay_goal
        art_view = outline.item.recipe.get("p800_art_view", "")
    plan_request = replay_request
    if source:
        plan_request += ("\nTest the existing controls and state fields. Preserve the actual opening. "
                         "Only dismiss an intro if the current game has one.\nCurrent game source for designing the probes:\n" + source)
    if sheets:
        plan_request += ("\nExisting packed sheets: " + json.dumps(jmr_atlas_layout(sheets, stem))
                         + "\nRequest only new art needed for the player's change. Preserve the existing handles.")
    plan_request += "\nReturn only the requested planning tags."
    plan = getattr(agent, "_p800_resume_plan", "")
    recheck_source = bool(source and plan)
    native_art = not continuation and (art_method == "native drawing" or "Artwork method: native drawing." in brief)
    from scene_review import capture_reference, needs_guide, scene_brief, scene_reference, sprite_padding
    alignment = scene_brief(brief)
    input_rules = P800_PROBE_RULES
    if re.search(r"\b(?:typing|typed letters|type (?:the |a )?(?:word|letter|text)|text entry)\b", brief, re.I):
        input_rules += (
            "\nFor displayed text, use type_from instead of controls. Put it beside expr. "
            "Read the next letter or remaining word from the current display's live state field. "
            "Never guess a letter. Use ordinary keys only for fixed commands or a deliberate wrong press."
        )
    planning_rules = input_rules if native_art else input_rules + "\n" + P800_ASSET_RULES
    if art_reference and record and not native_art:
        art_view = (art_view + "\nVisual reference: " + art_reference).strip()
    if alignment and not native_art:
        planning_rules += "\n" + alignment
    if art_view and not native_art:
        planning_rules += "\n" + art_view
    if not plan:
        yield AgentEvent("activity", "streaming", {"role": "coder", "label": "P800 controls and art"})
        studio_brief = getattr(agent, "_studio_game_brief", None)
        if studio_brief:
            if notes := await studio_brief(brief, "p800"):
                planning_rules += "\n" + notes.strip()
                # The implementation is a separate model request. Carry the
                # selected gameplay checks without importing browser libraries
                # or putting Studio instructions into the player's request.
                from game_guidance import select
                for check in select(brief).checks:
                    if check in notes:
                        board_rules += "\n" + check
        plan = await ask(plan_request, planning_rules, stream=True, stage="p800_plan")
    needs_art = (art_method == "generated PNGs" or "Artwork method: generated PNGs." in brief) and not sheets
    if not plan.strip():
        yield AgentEvent("activity", "streaming", {"role": "coder", "label": "Requesting P800 controls and art"})
        plan = await ask(plan_request + "\nYour last reply contained no visible plan. Return the planning tags directly.",
                         planning_rules, stream=True, stage="p800_plan_retry", retry=True)
    if not plan.strip():
        yield AgentEvent("error", "The model returned no P800 controls or art description on retry.")
        return
    if native_art:
        plan = re.sub(r"<assets>.*?(?:</assets>|$)", "", plan, flags=re.I | re.S).strip()
    elif not recheck_source:
        plan = clean_asset_roster(plan)
    specs = [] if native_art or recheck_source else parse_assets_block(plan, max_assets="all")
    planned_pixels = sum(spec["size"][0] * spec["size"][1] for spec in specs)
    if not recheck_source and ((needs_art and not specs) or planned_pixels > P800_ART_PIXELS):
        roster_task = game_request
        oversized = planned_pixels > P800_ART_PIXELS
        if oversized:
            roster_task += (f"\nThe requested roster uses {planned_pixels:,} pixels. The art bank fits {P800_ART_PIXELS:,}. "
                            "Keep the requested subjects and poses. Reuse scenery where the setting stays the same.\n"
                            + json.dumps(specs, ensure_ascii=False))
        roster_request = "Return only the revised sprite roster. " if oversized else "Return only the missing sprite roster. "
        yield AgentEvent("activity", "streaming", {"role": "coder", "label": "Checking sprite roster"})
        roster = await ask(roster_task, roster_request + P800_ASSET_RULES + ("\n" + art_view if art_view else ""),
                           stream=True, stage="p800_plan_retry")
        block = re.search(r"<assets>.*?(?:</assets>|$)", roster, re.I | re.S)
        roster = block[0] if block else f"<assets>{roster.strip()}</assets>"
        roster = clean_asset_roster(roster)
        specs = parse_assets_block(roster, max_assets="all")
        if not specs:
            yield AgentEvent("error", "The model did not supply the requested sprite roster on retry.")
            return
        planned_pixels = sum(spec["size"][0] * spec["size"][1] for spec in specs)
        if planned_pixels > P800_ART_PIXELS:
            yield AgentEvent("error", f"The revised sprite roster needs {planned_pixels:,} pixels. KU5P holds {P800_ART_PIXELS:,}.")
            return
        plan = re.sub(r"<assets>.*?(?:</assets>|$)", "", plan, flags=re.I | re.S) + "\n" + roster
    missing_views = [spec for spec in specs if _safe_filename(spec["name"]) not in sheets and not spec.get("view")]
    if missing_views:
        descriptions = {spec["name"]: spec["prompt"] for spec in missing_views}
        yield AgentEvent("activity", "streaming", {"role": "coder", "label": "Completing image views"})
        reply = await ask(game_request + "\n" + json.dumps(descriptions, ensure_ascii=False),
                          "Return one JSON object mapping each supplied image name to its camera view. "
                          "State the visible surface and the direction a moving subject points. " + art_view,
                          stream=True, stage="p800_plan_retry")
        body = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", reply, re.S | re.I)
        try:
            supplied = json.loads(body[1] if body else reply)
        except ValueError:
            supplied = {}
        for spec in missing_views:
            view = supplied.get(spec["name"]) if isinstance(supplied, dict) else None
            if isinstance(view, str) and view.strip():
                spec["view"] = view.strip()
        absent = [spec["name"] for spec in missing_views if not spec.get("view")]
        if absent:
            yield AgentEvent("error", "Missing camera view for requested artwork: " + ", ".join(absent))
            return
        plan = re.sub(r"<assets>.*?(?:</assets>|$)", lambda _: "<assets>" + json.dumps(specs, ensure_ascii=False) + "</assets>",
                      plan, count=1, flags=re.I | re.S)
    yield agent._activity_idle_event()
    probes = plan_probes(agent, plan, fresh=not source or recheck_source)
    has_actions = any(player_action(probe) for probe in probes)
    invalid = {probe["name"] for probe in probes if probe.get("input_error")}
    # A saved revision must replay the same checks that produced its evidence.
    if (plan_only or not recheck_source) and (not has_actions or invalid):
        yield AgentEvent("activity", "streaming", {"role": "coder", "label": "Correcting player checks"})
        for deliberate in (True,) if has_actions else (False, True):
            if probes:
                needed = [probe for probe in probes if probe.get("input_error")] if has_actions else probes
                request = replay_request + "\nCorrect the reported replay errors. Keep each name, original controls and success condition."
                if any(probe.get("input_error") == P800_INVALID_SAMPLE for probe in needed):
                    request += " Supply the missing starting sample for each check that requests one."
                request += " Return <probes>.\n"
                request += json.dumps(needed, ensure_ascii=False)
            else:
                request = plan_request + "\nReturn only the missing player checks in <probes> with the original controls."
            try:
                extra = await ask(request, input_rules, stream=True, stage="p800_probe", retry=deliberate)
            except P800ModelStreamError as exc:
                agent._trace({"kind": "p800_probe_recovery_failed", "error": str(exc)})
                break
            proposed = plan_probes(agent, extra, fresh=not source or recheck_source)
            if not probes:
                # This is the entire recovered plan. Opening checks and unusable
                # actions must still reach the gate alongside the working inputs.
                probes = proposed
                has_actions = any(player_action(probe) for probe in probes)
                invalid = {probe["name"] for probe in probes if probe.get("input_error")}
                if has_actions and not invalid:
                    break
                continue
            previous = {probe["name"]: probe for probe in probes}
            actions = [fixed for probe in proposed
                       if (not has_actions or probe["name"] in invalid)
                       and (fixed := corrected_player_check(previous.get(probe["name"]), probe, has_actions))]
            if actions:
                by_name = {probe["name"]: probe for probe in actions}
                probes = [by_name.pop(probe["name"], probe) for probe in probes] + list(by_name.values())
                break
        yield agent._activity_idle_event()
        if probes:
            plan = re.sub(r"<probes>.*?(?:</probes>|(?=<(?:assets|art_reference|controls|plan)>)|\Z)",
                          "", plan, flags=re.I | re.S)
            plan += "\n<probes>" + json.dumps(probes) + "</probes>"
    plan_warnings = []
    if not probes:
        note = "No usable gameplay probes in the plan. Manual play is available after startup."
        plan_warnings.append(note)
        yield AgentEvent("info", note)
    elif not any(player_action(probe) for probe in probes):
        plan_warnings.append("The plan did not exercise player input. Try the controls in the preview.")
    agent._checkpoint_plan = plan
    yield AgentEvent("plan", plan)
    if plan_only:
        return
    for spec in specs:
        spec["name"] = _safe_filename(spec["name"])
        if spec.get("from_image"):
            spec["from_image"] = _safe_filename(spec["from_image"])
    existing_specs = parse_assets_block(plan, max_assets="all") if recheck_source and not native_art else specs
    scenes = scene_frames(existing_specs)
    tiles = {spec["name"] for spec in existing_specs if is_repeating_surface(spec)}
    opaque_surfaces = scenes | tiles
    specs = [spec for spec in specs if spec["name"] not in sheets]
    for spec in specs:
        describe_asset(spec, art_reference, surface=spec["name"] in tiles, scene=spec["name"] in scenes)
    if specs:
        yield AgentEvent("activity", "generating_assets", {
            "role": "coder", "label": f"Generating {len(specs)} P800 sprite poses",
        })
        render_errors = {}
        try:
            poses = await asyncio.to_thread(run_media_job, generate_assets, specs, path.parent / "p800_poses",
                                            errors=render_errors)
            rejected = set(poses)
            poses = await asyncio.to_thread(check_poses, poses, render_errors, opaque_surfaces=opaque_surfaces)
            rejected.difference_update(poses)
            missing_poses = [spec for spec in specs if spec["name"] not in poses]
            if missing_poses:
                names = [spec["name"] for spec in missing_poses]
                agent._trace({"kind": "p800_art_retry", "missing": names, "causes": render_errors.copy()})
                yield AgentEvent("info", "Retrying missing sprite poses: " + ", ".join(names))
                # Derived frames need the original parent descriptions. Successful
                # poses are exact cache hits when resubmitting that dependency list.
                retry_specs = specs if any(spec.get("from_image") for spec in missing_poses) else missing_poses
                retry_specs = [dict(spec, _p800_retry_art=True)
                               if spec["name"] in rejected else spec for spec in retry_specs]
                recovered = await asyncio.to_thread(run_media_job, generate_assets, retry_specs, path.parent / "p800_poses",
                                                    errors=render_errors)
                poses.update(await asyncio.to_thread(check_poses, recovered, render_errors, opaque_surfaces=opaque_surfaces))
                poses = {spec["name"]: poses[spec["name"]] for spec in specs if spec["name"] in poses}
        except TimeoutError as exc:
            yield agent._activity_idle_event()
            yield AgentEvent("error", f"P800 artwork timed out. {exc}")
            return
        # A continuation keeps the indices of every previously published sheet.
        if sheets:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                extra = materialize_jmr_png_sheets(poses, tmp, stem)
                ordered = list(dict.fromkeys(extra.values()))
                index = len(set(sheets.values()))
                if index + len(ordered) > 16:
                    raise ValueError("The combined art needs more than the KU5P's 16 sheet handles.")
                for i, old in enumerate(ordered, index):
                    dst = path.parent / f"{stem}-{i}.png"
                    shutil.copyfile(old, dst)
                    sheets.update({k: dst for k, v in extra.items() if v == old})
        else:
            sheets = materialize_jmr_png_sheets(poses, path.parent, stem)
        yield agent._activity_idle_event()
        failed = [spec["name"] for spec in specs if spec["name"] not in poses]
        if failed:
            details = [name + ": " + render_errors.get(name, "no PNG returned") for name in failed]
            yield AgentEvent("error", "Could not generate requested sprites. " + " | ".join(details))
            return
    agent._p800_sheets = sheets
    layout = jmr_atlas_layout(sheets, stem)
    if layout or path.with_suffix(".p800-atlas.json").exists():
        path.with_suffix(".p800-atlas.json").write_text(json.dumps(layout, indent=2))
    sheet_names = [item["file"] for item in layout]
    review_title = getattr(agent, "_p800_review_title", None)
    if review_title and recheck_source:
        game_request = (
            f"Repair the supplied game, {review_title}. Keep its name, original controls, scenes, "
            "characters and style. Make only the requested repairs to this revision. "
            "Preserve the supplied artwork. Do not recreate another game or copy outside assets."
        )
    from modality import camera_brief
    view = camera_brief(brief)
    task = build_game_task(game_request, probes, layout, continuing=bool(source))
    if alignment:
        task += alignment + "\n"
    if view:
        task += view + "\n"
    if layout and art_view:
        task += art_view + "\n"
    missing = [item["name"] for item in specs if item["name"] not in sheets]
    if missing:
        yield AgentEvent(
            "error", "Could not generate or pack requested PNG poses: " + ", ".join(missing)
        )
        return
    errors = []
    source_diagnostic = ""
    reply_diagnostic = ""
    partial = ""
    draft = None
    pending_path = path.with_suffix(".p800-repair.json")
    pending = None
    if recheck_source:
        previous = getattr(agent, "_p800_seed_assets", seed).with_suffix(".p800-repair.json")
        if previous.is_file():
            key = pending_repair_key(source, brief, plan, p800_art_digest(sheets.values()))
            pending = read_pending_repair(previous, key)
    seed_iteration = getattr(agent, "_p800_seed_iteration", 1) if recheck_source else 1
    attempt = seed_iteration - 1
    attempts_available = agent.max_iters
    player_notes = []
    retained = None
    while attempt < attempts_available:
        previous = agent._last_test_report if attempt >= seed_iteration else None
        attempt += 1
        replay_seed = recheck_source and attempt == seed_iteration
        phase = "Rechecking saved P800 build" if replay_seed else f"P800 build {attempt}/{attempts_available}"
        yield AgentEvent("phase", phase)
        if pending and not replay_seed:
            draft, reply_diagnostic = pending
            pending = None
        prompt = task
        if source_diagnostic:
            prompt += "\nCurrent build findings:\n" + source_diagnostic
        if draft is not None:
            prompt += "\nYour unpublished draft with the edits that matched:\n" + draft
        elif source:
            prompt += "\nCurrent HTML:\n" + source
        if reply_diagnostic:
            prompt += "\nPrevious reply could not be used:\n" + reply_diagnostic
        checked = (previous or {}).get("p800_review", {})
        if checked.get("logic_warning") and draft is None:
            prompt += "\nScript compatibility check: " + checked["logic_warning"]
        if checked.get("headroom") and draft is None:
            prompt += "\n" + checked["headroom"]
        if player_notes:
            if issue := checked.get("board_diagnostic"):
                if issue != source_diagnostic:
                    prompt += "\nKU5P rejected this build. " + issue
            feedback = "\n".join(player_notes)
            earlier = list(dict.fromkeys(note for note in player_notes[:-1] if note != player_notes[-1]))
            if earlier:
                prompt += "\nEarlier playtests for context. Some issues may already be fixed.\n" + "\n".join(earlier)
            prompt += "\nLatest player feedback. Prioritize this correction and preserve what works.\n" + player_notes[-1]
            if layout and needs_guide(brief, player_notes[-1:]):
                if padding := sprite_padding(path.parent, layout, player_notes[-1]):
                    prompt += "\n" + padding
            observations = dict.fromkeys(note for note in checked.get("player_observations", ()) if note not in feedback)
            if observations:
                prompt += "\nChrome replay: " + " ".join(observations)
            if checked.get("board") == "rejected":
                prompt += "\nCorrect the board startup failure first. Reuse the packed artwork. A redraw alone cannot repair the rejected game script."
            elif layout and not review_title:
                prompt += ("\nTo redraw packed art, start with <redraw> containing a JSON list of existing names, "
                           "using the fields name, view and prompt, then </redraw>. Describe the camera in view. An art-only repair needs no HTML.")
        if source or draft is not None:
            if (clock := checked.get("stopped_frame_clock")) is not None:
                prompt += f"\nThe P800 frame counter stayed at {clock} throughout the inputs, with no next frame queued."
            edits = "exact <patch> edits with <<<<<<< SEARCH, =======, and >>>>>>> REPLACE."
            if review_title:
                prompt += "\nKeep working features and original content. Return only " + edits
            elif previous and previous.get("ok") and checked.get("board") == "passed" and checked.get("browser_ready"):
                prompt += "\nThis revision passed KU5P and opened in Chrome. Keep all working features."
                if layout and player_notes:
                    prompt += " For an artwork-only request, return just the requested redraw."
                prompt += " For source changes use " + edits
            else:
                prompt += ("\nRepair the supplied source. For a focused change, return " + edits
                           + "\nFor a broader repair, return the complete corrected document in <html_file>.")
            prompt += ("\nApply the correction in this reply. Return the actual changes without a preamble or progress report. "
                       "Check that every replacement differs from its original and addresses the reported problem.")
        else:
            prompt += ("\nCheck layout before writing. The desktop covers the top 22 pixels. "
                       "For a 16-pixel score row, use a baseline around y=48 and budget 16 pixels per letter. "
                       "Leave the full playfield visible between the score and controls."
                       "\nReturn the complete playable HTML. Begin with <html_file> and end with </html_file>.")
        if not replay_seed:
            yield AgentEvent("activity", "streaming", {"role": "coder", "label": f"P800 build {attempt}"})
        warnings = plan_warnings.copy()
        wrote_source = False
        failure_preview = None
        last_preview = getattr(agent, "_p800_published_preview", None) or preview_path(path)
        review = {"preview": "previous" if last_preview.is_file() else "unavailable",
                  "board": "not_checked", "exported": False,
                  "passed": 0, "unconfirmed": 0, "unusable": 0}
        missed_checks = []
        separate_replays = []

        review_task = None
        sent_actions = []
        empty_navigation = []

        def record_check(event):
            nonlocal review_task, sent_actions
            agent._trace(event)
            kind = event["kind"]
            if kind == "p800_board_check":
                review["board"] = event["model_status"]
                for field in ("program_sha256", "verifier_sha256", "model_warning", "headroom"):
                    if event.get(field):
                        review[field] = event[field]
                if event.get("diagnostic"):
                    review["board_diagnostic"] = event["diagnostic"]
                if event.get("first_input") is not None:
                    review["board_first_input"] = event["first_input"]
            elif kind == "p800_browser_ready":
                review["preview"] = "ready"
                review["browser_ready"] = True
                review["inputs_replayed"] = review["inputs_passed"] = 0
            elif kind == "p800_draft_startup":
                review["chrome_draft_startup"] = event["status"]
            elif kind in ("p800_screen_static", "p800_missing_art", "p800_hud_label",
                          "p800_control_glyphs", "p800_clipped_control"):
                review.setdefault("player_observations", []).append(event["observation"])
                if event.get("stopped_frame_clock") is not None:
                    review["stopped_frame_clock"] = event["stopped_frame_clock"]
            elif kind == "p800_board_export":
                review["exported"] = True
            elif kind in ("p800_held_frame", "p800_before_key"):
                review.setdefault("play_sequence", []).append(
                    {key: event[key] for key in ("label", "path", "sent_actions", "held", "backdrop") if key in event}
                )
            elif kind == "p800_frame":
                frame = {key: event[key] for key in ("label", "path", "sent_actions", "backdrop") if key in event}
                review.setdefault("frames", []).append(frame)
                review.setdefault("play_sequence", []).append(frame)
                frames = review["frames"]
                navigation = [key for key in event.get("sent_actions", event.get("confirmed_actions", ()))
                              if key in {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "W", "A", "S", "D"}]
                if navigation and re.search(r"\bfirst[- ]person\b", brief, re.I) and not review.get("empty_world_frames"):
                    if empty_first_person_view(event["path"]):
                        empty_navigation.append((navigation, frames[-1]))
                    else:
                        empty_navigation.clear()
                    if len(empty_navigation) == 2:
                        actions = " then ".join(", ".join(keys) for keys, _ in empty_navigation)
                        note = f"After {actions}, both sides of the first-person view were a single flat color. No scenery was visible on either side."
                        warnings.append(note)
                        review.setdefault("player_observations", []).append(note)
                        review["empty_world_frames"] = [frame for _, frame in empty_navigation]
                if parallel_review and not review_tasks and sent_actions and len(frames) >= 2:
                    paths = [Path(frame["path"]) for frame in frames[-2:]]
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    review_task = asyncio.create_task(
                        p800_player_retest(backend, brief, paths, sent_actions, digest, stop, p800_art_digest(sheets.values()))
                    )
                    review_tasks.append(review_task)
                sent_actions = []
            elif kind == "p800_controls_only":
                if event.get("input_sent"):
                    review["inputs_replayed"] += 1
                    review["controls_only_replays"] = review.get("controls_only_replays", 0) + 1
                    separate_replays.extend(event["sent_actions"])
            elif kind == "p800_player_check":
                sent_actions = (list(event.get("sent_actions") or [])
                                if event.get("input_sent") and not event["passed"] else [])
                outcome = "unusable" if event.get("error") else "passed" if event["passed"] else "unconfirmed"
                review[outcome] += 1
                if "ReferenceError: state is not defined" in event.get("error", ""):
                    review["state_unavailable"] = True
                if outcome != "passed" and not event["probe"].get("input_error"):
                    missed_checks.append(event)
                if event.get("input_sent"):
                    review["inputs_replayed"] += 1
                    if outcome == "passed":
                        review["inputs_passed"] += 1
        try:
            if not replay_seed:
                # Try a focused edit before escalating a repeated failure to reasoning.
                needs_reasoning = attempt > 2 or (attempt > 1 and bool(player_notes))
                if not partial:
                    frames = []
                    if attempt > 1 and player_notes and not draft and not reply_diagnostic:
                        prior_review = (agent._last_test_report or {}).get("p800_review", {})
                        frames = p800_feedback_frames(prior_review, player_notes)
                    # A reviewer already isolated one visible issue in this
                    # verified revision. Keep reasoning on for failed builds.
                    player_edit = bool(review_title and player_notes and previous and
                                       p800_package_ready(previous) and not draft and not reply_diagnostic)
                    from studio_workflow import choices, guidance, resolve, notify_agent
                    current_preview = preview_path(path)
                    page = None
                    if (source and not draft and path.is_file() and current_preview.is_file()
                            and current_preview.stat().st_mtime_ns >= path.stat().st_mtime_ns):
                        page = current_preview
                    options = choices(agent, page, board=True, extra=" ".join([goal, *player_notes]))
                    if draft or review_title or not source:
                        options = {k:v for k,v in options.items() if k == "read_reference"}
                    build_rules = board_rules
                    if source or draft is not None:
                        build_rules += ("\nFor edits copy each original section exactly, including indentation. "
                                        "Use one separate block per change. Do not overlap sections. "
                                        "Put <patch>, <<<<<<< SEARCH, =======, >>>>>>> REPLACE and </patch> on separate lines. "
                                        "Use exactly one divider per block. Place the original lines before it and only the "
                                        "replacement for those lines after it. Close the block before any unchanged "
                                        "continuation of the file.")
                    reply = await ask(prompt + guidance(options), build_rules, stream=True, stage="p800_build",
                                      retry=needs_reasoning, frames=frames, player_edit=player_edit)
                    if options:
                        observations = []

                        async def follow(request, result, image):
                            observations.append(request + "\n" + result)
                            tool_frames = frames
                            if image:
                                shot = scratch / "motion.png"
                                shot.write_bytes(image)
                                tool_frames = [{"path": str(shot), "label": "Preview motion review"}]
                            return await ask(prompt + "\n" + "\n".join(observations) + guidance(options),
                                             build_rules, stream=True, stage="p800_build",
                                             frames=tool_frames, player_edit=True)

                        reply = await resolve(agent, page, options, reply, follow,
                                              lambda name, status: notify_agent(agent, name, status))
                    partial = unfinished_document(reply) if not extract_p800_edits(reply, stem=stem) else ""
                while partial:
                    yield AgentEvent("info", "Continuing the saved P800 source from its last line.")
                    # Keep the saved prefix intact and send only the current function and index.
                    functions = list(re.finditer(r"^function\s+\w+\s*\([^)]*\)", partial, re.M))
                    tail = partial[functions[-1].start():] if functions else partial
                    resume = (task + "\nDefined functions: " + ", ".join(m[0] for m in functions)
                              + "\nSaved source ending:\n" + tail
                              + "\nReturn <continuation> followed by the last saved line in full, "
                              "starting with its exact characters. Then finish the remaining source "
                              "through </html>. End with </continuation>.")
                    if reply_diagnostic:
                        resume += "\n" + reply_diagnostic
                    more = await ask(resume, board_rules, stream=True, stage="p800_continue", retry=needs_reasoning)
                    reply = join_continuation(partial, more)
                    partial = unfinished_document(reply)

                yield agent._activity_idle_event()
                try:
                    artwork_warnings = []
                    updates, body = split_redraw(reply, layout, warnings=artwork_warnings) if player_notes and layout else ([], reply)
                    next_source = draft if draft is not None else source
                    if body.strip() or not updates:
                        next_source = candidate(body, next_source, stem=stem)
                    if updates:
                        for spec in updates:
                            describe_asset(spec, art_reference, surface=spec["name"] in tiles, scene=spec["name"] in scenes)
                        yield AgentEvent("activity", "generating_assets", {"role": "coder", "label": "Redrawing requested artwork"})
                        prior = path.parent.glob(f"snapshots/{path.stem}__run_*/iter_*.html")
                        try:
                            changed = await asyncio.to_thread(run_media_job, redraw_sheets, path, layout, updates,
                                                              generate_assets, agent.best_path, prior)
                        except RedrawUnavailable as exc:
                            if not body.strip():
                                raise
                            artwork_warnings.append(str(exc))
                        except OSError as exc:
                            raise ValueError(f"Could not stage the requested artwork: {exc}") from exc
                        else:
                            review["redrawn_images"] = changed
                            yield AgentEvent("info", "Redrew " + ", ".join(changed) + "." if changed else "The requested artwork was already identical.")
                    if artwork_warnings:
                        review["artwork_issue"] = artwork_warnings[0]
                        warnings.extend(artwork_warnings)
                        yield AgentEvent("info", artwork_warnings[0])
                    source = next_source
                except UnmatchedModelEdits as exc:
                    draft = exc.draft
                    raise
            draft = None
            save_text(path, source)
            if not replay_seed:
                pending_path.unlink(missing_ok=True)
            wrote_source = True
            reply_diagnostic = ""
            source_diagnostic = ""
            agent._current_file = source
            if warning := logic_boundary_warning(source):
                review["logic_warning"] = warning
                warnings.append(warning)
            warnings.extend(backdrop_warnings(layout, path.parent, opaque_surfaces=opaque_surfaces))
            agent._save_snapshot(source)
            yield AgentEvent("code", str(path), {"size": len(source.encode())})
            yield AgentEvent("activity", "testing", {"role": "coder", "label": "Checking P800 build and controls"})
            warnings.extend(await validate(path, stem, probes, root, sheet_names, browser=agent.browser,
                                           observe=record_check,
                                           **({"camera": True} if view else {}),
                                           board_capabilities=getattr(agent, "_p800_board_capabilities", None)))
            errors = []
        except (ValueError, TimeoutError, P800ModelStreamError) as exc:
            # In a reviewed batch a looped repair is an unsuccessful turn.
            # Keep the stored source and count the turn against the same budget.
            repair_loop = (agent._step_mode and source and " looped" in str(exc))
            if isinstance(exc, P800ModelStreamError) and not repair_loop:
                if not retained:
                    raise
                attempts_available = attempt
            diagnostic = f"P800 check: {str(exc) or 'timed out'}"
            failure_preview = getattr(exc, "preview", None)
            review["failure"] = getattr(exc, "stage", "browser") if wrote_source else "reply"
            if getattr(exc, "runtime_stopped", False):
                review["runtime_stopped"] = True
            if review["failure"] == "board":
                review["board"] = "rejected"
            if wrote_source:
                source_diagnostic = getattr(exc, "player_observation", "") or diagnostic
            else:
                reply_diagnostic = diagnostic
                if draft is not None and draft != source:
                    key = pending_repair_key(source, brief, plan, p800_art_digest(sheets.values()))
                    save_pending_repair(pending_path, key, draft, reply_diagnostic)
            errors = [diagnostic]
        yield agent._activity_idle_event()
        report = {"ok": not errors and review["board"] != "rejected", "errors": errors, "soft_warnings": warnings,
                  "iteration": attempt, "p800_review": review}
        report["p800_run_status"] = p800_run_status(report)
        ready = p800_package_ready(report)
        if ready:
            if best := agent._save_best(source):
                best.with_suffix(".p800-art").unlink(missing_ok=True)
        if warnings or missed_checks:
            retest = seed_retest if replay_seed else ""
            if review_task is not None and review_task.done() and not review_task.cancelled() and review_task.exception() is None:
                retest = review_task.result() or retest
            review["control_findings"] = [repair_observation(check) for check in missed_checks
                                          if check.get("input_sent") and not check.get("error")]
            notes = list(dict.fromkeys(warnings + [repair_observation(check) for check in missed_checks]))
            if separate_replays:
                notes.append("Chrome also replayed these controls separately: " + ", ".join(dict.fromkeys(separate_replays)) + ".")
            if retest:
                notes.append("Suggested player retest: " + retest)
            notes_path = path.parent / "p800-improvement-notes.md"
            with notes_path.open("a", encoding="utf-8") as log:
                log.write(f"\n## {path.stem} · build {attempt} · {hashlib.sha256(source.encode()).hexdigest()[:12]}\n\n")
                log.writelines(f"- {note}\n" for note in notes)
        if failure_preview:
            review["preview"] = "draft"
            report["failed_preview"] = str(failure_preview)
            agent._p800_published_preview = failure_preview
            directory = getattr(agent, "_p800_public_folder", None)
            if directory:
                from game_portal import after_save, is_project
                if is_project(directory.parent):
                    after_save(failure_preview, folder=directory)
        # Freeze before yielding control. A redraw can replace art even if the
        # next model response never produces a testable document.
        if ready and (agent._step_mode or attempt < attempts_available):
            retained = None
            try:
                if saved := retain_package(path, report, sheet_names, stem, scratch):
                    retained = (saved, report)
            except OSError as exc:
                yield AgentEvent("info", f"Could not preserve a copy of this verified build: {exc}")
        agent._last_test_report = report
        agent._trace({"kind": "p800_validation", **report})
        result = "\n".join(errors or warnings)
        if review.get("board_diagnostic"):
            result = (result or "Chrome gameplay checks passed.") + "\nKU5P held this build. " + review["board_diagnostic"]
        yield AgentEvent(
            "test",
            result or "KU5P compile/model and native Chrome probes passed.",
            report,
        )
        if failure_preview:
            yield AgentEvent("info", f"Chrome-only preview of failed build: {failure_preview} (use /open).")
        if agent._step_mode:
            yield AgentEvent("await_user", "Try the game if it opened. Press Enter to continue, or describe what happened.", {"just_finished_iter": attempt, "materialized": wrote_source})
            while agent._step_mode and agent._step_pause_should_wait() and not stop.is_set():
                await asyncio.sleep(0.1)
            if stop.is_set():
                raise asyncio.CancelledError
            agent._step_continue = False
            if agent._user_force_done and errors and not retained:
                yield AgentEvent("error", "Stopped before this build passed startup.",
                                 {"p800_run_status": p800_run_status(report)})
                return
        player_review = agent.has_pending_user_input() and not agent._user_force_done
        if player_review and (agent._step_mode or attempt < attempts_available):
            if review_title:
                player_notes.clear()
            player_notes.extend(agent._pending_feedback)
            if agent._pending_answer:
                player_notes.append(agent._pending_answer)
            agent._pending_feedback.clear()
            agent._pending_answer = None
            if agent._step_mode:
                attempts_available = max(attempts_available, attempt + 1)
                continue
        if errors and attempt < attempts_available and not agent._user_force_done:
            continue
        if not errors or retained:
            if not agent._step_mode and not agent._user_force_done and attempt < attempts_available:
                if player_review:
                    continue
                if review.get("artwork_issue"):
                    source_diagnostic = review["artwork_issue"]
                    continue
                if ready and not player_notes and review.get("player_observations"):
                    observation = "\n".join(review["player_observations"])
                    player_notes.append(observation)
                    yield AgentEvent("player_feedback", observation, {"source": "chrome_replay", "iteration": attempt})
                    continue
                if report["p800_run_status"] != "passed":
                    source_diagnostic = review.get("board_diagnostic") or "\n".join(
                        note for note in warnings if note.startswith(("KU5P ", "P800 startup"))
                    ) or "P800 execution could not be verified."
                    yield AgentEvent("info", "Retrying the P800 execution check.")
                    continue
            selected = path
            delivery = {}
            if not ready and retained:
                saved, accepted = retained
                # Only a selected fallback survives cleanup of the run's scratch files.
                folder = path.parent / ("verified-" + scratch.name)
                saved.parent.rename(folder)
                selected = folder / saved.name
                delivery = {"retained_iteration": accepted["iteration"], "retained_source": str(selected),
                            "latest_status": report["p800_run_status"]}
                label = (f"Build {attempt} {report['p800_run_status']}. "
                         f"Kept verified build {accepted['iteration']}")
                ready = True
            else:
                label = "P800 preview with warnings" if warnings else "P800 preview"
            preview = failed_preview_path(path) if not ready and review.get("board_diagnostic") else preview_path(selected)
            directory = getattr(agent, "_p800_public_folder", None)
            working_export = selected.parent / "for_storage"
            if ready and directory is not None:
                from p800_library import publish as publish_game

                publish_game(working_export, directory, selected, sheets=sheet_names)
                preview = directory.with_suffix(".p800.html")
                from game_portal import after_save
                after_save(preview, getattr(agent, "model", None), folder=directory)
            agent._p800_published_preview = preview
            agent._p800_retained_source = selected if delivery else None
            message = f"{label}: {preview}"
            if ready:
                message += f"\nFiles to copy to storage: {directory or working_export}"
                if warnings:
                    message += f"\nImprovement notes: {path.parent / 'p800-improvement-notes.md'}"
            elif review["exported"]:
                message += f"\nHeld by the harness. Working KU5P files: {working_export}"
            elif review.get("board_diagnostic"):
                message += "\nHeld by the harness. The installed KU5P compiler rejected this build."
            else:
                message += f"\nP800 execution {report['p800_run_status']}. See the build checks for details."
            yield AgentEvent("done", message, delivery)
            return
    yield AgentEvent("error", "P800 reached its iteration count. " + "\n".join(errors),
                     {"p800_run_status": p800_run_status(agent._last_test_report)})
