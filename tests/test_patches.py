"""Tests for patches.py.

Covers the pi-mono-inspired upgrades:
  - Char-preserving fuzzy normalization (smart quotes, dashes, unicode spaces)
  - Uniqueness check: >1 source match → ambiguous failure
  - Cross-patch non-overlap validation
  - Reverse-order application preserves offsets
  - Repair layer (BOM, CRLF, internal fence stripping)

Plus regression tests for the pre-existing behavior we preserve:
  - Exact match
  - Whitespace-collapse lenient match
  - Trimmed match
  - Embedded-marker rejection
  - Prepend (empty SEARCH)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Run from project root: `.venv/bin/python -m pytest tests/test_patches.py`
sys.path.insert(0, str(Path(__file__).parent.parent))

import patches  # noqa: E402
from patches import Patch, apply_patches, extract_patches, find_anchor, repair_reply  # noqa: E402


# ---------------------------------------------------------------------------
# find_anchor — used by the patch retry prompt to show the model the
# region of the file it was probably aiming at when its SEARCH didn't
# match. The most useful failure mode to fix is "model edited from a
# stale copy of the line."
# ---------------------------------------------------------------------------


def test_find_anchor_returns_window_around_longest_matching_line():
    source = "\n".join([
        "function foo() {",
        "  const x = 1;",
        "  const y = computeWidget(x);",
        "  return y * 2;",
        "}",
    ])
    # The model's SEARCH copied a stale version of line 3 — but line 4
    # is unchanged, so we anchor on it.
    search = "\n".join([
        "  const y = oldCompute(x);",
        "  return y * 2;",
    ])
    anchor = find_anchor(source, search, ctx_lines=1)
    assert anchor is not None
    assert "return y * 2" in anchor
    # The closest hit gets the > marker.
    assert ">" in anchor


def test_find_anchor_returns_none_when_search_is_alien():
    source = "alpha\nbeta\ngamma\n"
    # No line of SEARCH appears in source; nothing to anchor on.
    assert find_anchor(source, "completely_unrelated_token_xyzzy") is None


def test_find_anchor_handles_empty_inputs():
    assert find_anchor("", "anything") is None
    assert find_anchor("anything", "") is None


# ---------------------------------------------------------------------------
# extract_patches / repair_reply
# ---------------------------------------------------------------------------


def test_extract_patches_basic():
    reply = (
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "old line\n"
        "=======\n"
        "new line\n"
        ">>>>>>> REPLACE\n"
        "</patch>\n"
    )
    out = extract_patches(reply)
    assert len(out) == 1
    assert out[0].search == "old line"
    assert out[0].replace == "new line"


def test_patch_divider_must_occupy_its_own_line():
    heading = "/* =================================\n   section\n   ================================= */"
    old = f"{heading}\nold value"
    new = f"{heading}\nnew value"
    reply = f"<patch>\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n</patch>"
    edit, = extract_patches(reply)
    assert (edit.search, edit.replace) == (old, new)
    assert apply_patches(old, [edit]).text == new


def test_empty_replacement_stays_separate_from_the_following_edit():
    reply = (
        "<patch>\n<<<<<<< SEARCH\nobsolete\n=======\n>>>>>>> REPLACE\n</patch>\n"
        "<patch>\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n</patch>"
    )
    deletion, update = extract_patches(reply)
    assert deletion.is_delete and deletion.search == "obsolete"
    result = apply_patches("obsolete\nold", [deletion, update])
    assert result.applied == 2 and result.text.strip() == "new"


def test_extract_grouped_patches_applies_both_edits_and_rejects_extra_marker():
    reply = (
        "<patch>\n"
        "<<<<<<< SEARCH\nconst price = 20;\n=======\nconst price = 25;\n>>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\nconst size = 20;\n=======\nconst size = 28;\n>>>>>>> REPLACE\n"
        "</patch>"
    )
    source = "const price = 20;\nconst size = 20;\n"
    result = apply_patches(source, extract_patches(reply))
    assert result.applied == 2
    assert result.text == "const price = 25;\nconst size = 28;\n"

    malformed = reply.replace("const size = 28;\n", "const size = 28;\n=======\nconst stray = 1;\n")
    result = apply_patches(source, extract_patches(malformed))
    assert result.applied == 0
    assert result.text == source


def test_deepseek_tool_wrapper_preserves_complete_edits():
    reply = (
        'The edits are below.\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="patch">\n'
        '<<<<<<< SEARCH\nconst x = 0;\n=======\nconst x = 1;\n>>>>>>> REPLACE\n</patch>\n'
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="patch">\n'
        '<<<<<<< SEARCH\nconst y = 0;\n=======\nconst y = 2;\n>>>>>>> REPLACE\n</patch>'
    )
    edits = extract_patches(reply)
    result = apply_patches("const x = 0;\nconst y = 0;", edits)
    assert result.applied == 2
    assert result.text == "const x = 1;\nconst y = 2;"


def test_extract_patches_strips_internal_fence():
    """Model wrapped its SEARCH/REPLACE body in ```html fences — repair
    layer should strip them so the literal match works."""
    reply = (
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "```html\n"
        "<div>old</div>\n"
        "```\n"
        "=======\n"
        "```html\n"
        "<div>new</div>\n"
        "```\n"
        ">>>>>>> REPLACE\n"
        "</patch>\n"
    )
    out = extract_patches(reply)
    assert len(out) == 1
    assert "```" not in out[0].search
    assert "```" not in out[0].replace
    assert "<div>old</div>" in out[0].search
    assert "<div>new</div>" in out[0].replace


def test_normalize_markdown_search_replace_basic():
    """Fieldrunners iter-5 class: model emits patches as markdown
    SEARCH:/REPLACE: fenced blocks instead of the <patch> envelope, so the
    parser saved nothing. repair_reply must rewrite them into real <patch>
    blocks the extractor can apply."""
    reply = (
        "Here are the patches.\n\n"
        "Patch 1: tweak stats\n\n"
        "SEARCH:\n"
        "```js\n"
        "const HP = 30;\n"
        "```\n\n"
        "REPLACE:\n"
        "```js\n"
        "const HP = 45;\n"
        "```\n"
    )
    assert "<patch>" not in reply.lower()
    out = extract_patches(repair_reply(reply))
    assert len(out) == 1
    assert out[0].search == "const HP = 30;"
    assert out[0].replace == "const HP = 45;"


def test_normalize_markdown_search_replace_multiple():
    """Multiple markdown SEARCH/REPLACE pairs in one reply all convert."""
    reply = (
        "SEARCH:\n```\nA\n```\nREPLACE:\n```\nB\n```\n\n"
        "**SEARCH:**\n```python\nC\n```\n**REPLACE:**\n```python\nD\n```\n"
    )
    out = extract_patches(repair_reply(reply))
    assert len(out) == 2
    assert (out[0].search, out[0].replace) == ("A", "B")
    assert (out[1].search, out[1].replace) == ("C", "D")


def test_normalize_markdown_does_not_touch_real_patch():
    """If a canonical <patch> is already present, the markdown normalizer is a
    no-op (idempotent) — never disturb a well-formed patch."""
    reply = (
        "<patch>\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n</patch>\n"
    )
    out = extract_patches(repair_reply(reply))
    assert len(out) == 1
    assert out[0].search == "old"
    assert out[0].replace == "new"


def test_repair_reply_normalizes_crlf():
    s = "line1\r\nline2\r\nline3"
    out = repair_reply(s)
    assert out == "line1\nline2\nline3"


def test_repair_reply_strips_bom():
    s = "﻿foo bar"
    out = repair_reply(s)
    assert out == "foo bar"
    assert not out.startswith("﻿")


def test_repair_reply_handles_bare_cr():
    s = "line1\rline2"
    out = repair_reply(s)
    assert out == "line1\nline2"


# ---------------------------------------------------------------------------
# apply_patches — exact match (regression)
# ---------------------------------------------------------------------------


def test_apply_exact_match():
    src = "hello world\nfoo bar\nbaz qux\n"
    patch = Patch(search="foo bar", replace="FOO BAR")
    result = apply_patches(src, [patch])
    assert result.applied == 1
    assert result.failed == []
    assert "FOO BAR" in result.text
    assert "foo bar" not in result.text


def test_apply_multiple_non_overlapping():
    src = "alpha\nbeta\ngamma\ndelta\n"
    patches_ = [
        Patch(search="alpha", replace="ALPHA"),
        Patch(search="gamma", replace="GAMMA"),
    ]
    result = apply_patches(src, patches_)
    assert result.applied == 2
    assert result.failed == []
    assert "ALPHA" in result.text
    assert "GAMMA" in result.text
    assert "beta" in result.text


# ---------------------------------------------------------------------------
# Char-preserving fuzzy match — pi-mono #1
# ---------------------------------------------------------------------------


def test_apply_smart_quote_match():
    """Model emits ASCII apostrophe; file has a curly apostrophe (or
    vice-versa). Char-preserving normalization should rescue this."""
    src = "const greeting = ‘hello’;\n"  # curly quotes in file
    patch = Patch(
        search="const greeting = 'hello';",  # ASCII quotes in patch
        replace="const greeting = 'goodbye';",
    )
    result = apply_patches(src, [patch])
    assert result.applied == 1
    assert "goodbye" in result.text


def test_apply_em_dash_match():
    """File has ASCII hyphen; model emits em-dash."""
    src = "const x = a - b;\n"
    patch = Patch(
        search="const x = a — b;",  # em-dash
        replace="const x = a + b;",
    )
    result = apply_patches(src, [patch])
    assert result.applied == 1
    assert "a + b" in result.text


def test_apply_nbsp_match():
    """File has NBSP; model emits regular space."""
    src = "ship speed = 5;\n"  # NBSP between "ship" and "speed"
    patch = Patch(
        search="ship speed = 5;",  # regular space
        replace="ship speed = 10;",
    )
    result = apply_patches(src, [patch])
    assert result.applied == 1
    assert "= 10" in result.text


def test_normalize_chars_is_length_preserving():
    """Each entry in our normalization tables must map a single char to a
    single ASCII char so positions in normalized space map directly to
    positions in original space."""
    samples = [
        "foo ‘bar’",
        "a — b",
        "ship speed",
        "“double” quotes",
        "′prime″ marks",
    ]
    for s in samples:
        n = patches._normalize_chars(s)
        assert len(n) == len(s), f"length changed: {s!r} → {n!r}"


# ---------------------------------------------------------------------------
# Uniqueness check — pi-mono #2 (part 1)
# ---------------------------------------------------------------------------


def test_apply_ambiguous_search_rejected():
    """SEARCH that matches twice in the file is ambiguous — must reject
    with a prescriptive 'add more context' error."""
    src = "var x = 1;\nvar y = 2;\nvar x = 1;\n"  # "var x = 1;" appears twice
    patch = Patch(search="var x = 1;", replace="var x = 99;")
    result = apply_patches(src, [patch])
    assert result.applied == 0
    assert len(result.failed) == 1
    reason = result.failed[0][2]
    assert "ambiguous" in reason.lower() or "2 places" in reason or "add more" in reason.lower()


def test_apply_unique_search_passes():
    """Negative-pair to the ambiguous test: when SEARCH appears once, apply."""
    src = "var x = 1;\nvar y = 2;\n"
    patch = Patch(search="var x = 1;", replace="var x = 99;")
    result = apply_patches(src, [patch])
    assert result.applied == 1
    assert result.failed == []
    assert "var x = 99;" in result.text


# ---------------------------------------------------------------------------
# Non-overlap validation — pi-mono #2 (part 2)
# ---------------------------------------------------------------------------


def test_repeated_edit_with_more_context_has_one_exact_effect():
    source = "first second third last"
    small = Patch("second", "middle word")
    for large in (Patch("first second", "first middle word"), Patch("second third", "middle word third")):
        for pair in ([small, large], [large, small]):
            result = apply_patches(source, pair + [Patch("last", "end")])
            assert not result.failed and result.applied == 2
            assert result.text == "first middle word third end"
    result = apply_patches(source, [Patch("first second third", "changed"), small, Patch("third", "other")])
    assert len(result.failed) == 3 and result.text == source


def test_apply_overlapping_patches_rejected():
    """Two patches whose SEARCH matches overlap in the source must both fail
    with a 'merge' instruction; surviving non-overlap patches still apply."""
    src = "alpha beta gamma delta\n"
    patches_ = [
        Patch(search="alpha beta gamma", replace="X"),
        Patch(search="beta gamma delta", replace="Y"),
    ]
    result = apply_patches(src, patches_)
    assert result.applied == 0
    assert len(result.failed) == 2
    for (_i, _p, reason) in result.failed:
        assert "overlap" in reason.lower() or "merge" in reason.lower()


def test_apply_overlapping_with_third_clean_patch():
    """Mix: two overlapping (rejected) + one independent (applies)."""
    src = "alpha beta gamma\n\nstandalone line\n"
    patches_ = [
        Patch(search="alpha beta", replace="X"),
        Patch(search="beta gamma", replace="Y"),
        Patch(search="standalone line", replace="LANDED"),
    ]
    result = apply_patches(src, patches_)
    assert result.applied == 1
    assert len(result.failed) == 2
    assert "LANDED" in result.text


# ---------------------------------------------------------------------------
# Reverse-order application — pi-mono #2 (part 3)
# ---------------------------------------------------------------------------


def test_apply_reverse_order_preserves_offsets():
    """Two patches in document order where the FIRST patch's REPLACE has
    a different length than its SEARCH must not invalidate the SECOND
    patch's offsets. The pi-mono pattern: collect all spans, then apply
    in reverse source-order."""
    src = "AAAAA xxx BBBBB yyy CCCCC\n"
    patches_ = [
        Patch(search="AAAAA", replace="A_REPLACED_LONG"),  # grows
        Patch(search="CCCCC", replace="C_REPL"),            # shrinks
    ]
    result = apply_patches(src, patches_)
    assert result.applied == 2
    assert "A_REPLACED_LONG" in result.text
    assert "C_REPL" in result.text
    assert "BBBBB" in result.text


def test_apply_reverse_with_growth_then_shrink():
    """First patch grows; second (later in source) shrinks. Sanity that
    both edits land at the right locations."""
    src = "FIRST middle LAST"
    patches_ = [
        Patch(search="FIRST", replace="FIRST_GREW_BIGGER"),
        Patch(search="LAST", replace="L"),
    ]
    result = apply_patches(src, patches_)
    assert result.applied == 2
    assert result.text == "FIRST_GREW_BIGGER middle L"


# ---------------------------------------------------------------------------
# Pre-existing behavior we preserve
# ---------------------------------------------------------------------------


def test_lenient_whitespace_match():
    """Two-space indent in file vs four-space indent in patch should match
    via the whitespace-collapse layer."""
    src = "function foo() {\n  return 42;\n}\n"
    patch = Patch(
        search="function foo() {\n    return 42;\n}",  # 4-space indent
        replace="function foo() {\n    return 99;\n}",
    )
    result = apply_patches(src, [patch])
    assert result.applied == 1
    assert "return 99" in result.text


def test_indented_search_block_at_left_margin():
    src = "before\nstart\n  middle\nend\nafter"
    patch = Patch(search="  start\n    middle\n  end", replace="  chosen")
    result = apply_patches(src, [patch])
    assert result.applied == 1 and result.text == "before\n  chosen\nafter"
    for invalid in (src + "\n" + src, src.replace("start", "restart"), src.replace("end", "ending")):
        result = apply_patches(invalid, [patch])
        assert result.applied == 0 and result.text == invalid


def test_trimmed_match():
    """Search with extra leading newline should still match."""
    src = "line\n"
    patch = Patch(search="\n\n  line  \n\n", replace="newline")
    result = apply_patches(src, [patch])
    assert result.applied == 1
    assert "newline" in result.text


def test_embedded_marker_still_rejected():
    """Patches whose body contains a SEARCH/REPLACE marker on a standalone
    line are malformed and must be rejected, not applied."""
    src = "real content\n"
    bad = Patch(
        search="real content",
        replace="new\n>>>>>>> REPLACE\nstuff",  # embedded marker in REPLACE
    )
    result = apply_patches(src, [bad])
    assert result.applied == 0
    assert len(result.failed) == 1
    assert "embedded" in result.failed[0][2].lower() or "marker" in result.failed[0][2].lower()


def test_prepend_with_empty_search():
    src = "existing line\n"
    p = Patch(search="", replace="prepended line")
    result = apply_patches(src, [p])
    assert result.applied == 1
    assert result.text.startswith("prepended line\n")
    assert "existing line" in result.text


def test_search_not_found_returns_failure():
    src = "alpha\n"
    p = Patch(search="missing pattern", replace="replacement")
    result = apply_patches(src, [p])
    assert result.applied == 0
    assert len(result.failed) == 1
    assert "not found" in result.failed[0][2].lower()
    # File unchanged.
    assert result.text == "alpha\n"


# ---------------------------------------------------------------------------
# End-to-end via extract_patches
# ---------------------------------------------------------------------------


def test_end_to_end_smart_quote():
    """Full path: model emits a patch with smart quotes; file has ASCII.
    extract_patches → apply_patches should still land the change."""
    reply = (
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "msg = “hello”;\n"  # smart quotes in patch
        "=======\n"
        "msg = \"goodbye\";\n"
        ">>>>>>> REPLACE\n"
        "</patch>\n"
    )
    src = 'msg = "hello";\n'  # ASCII quotes in file
    p = extract_patches(reply)
    assert len(p) == 1
    result = apply_patches(src, p)
    assert result.applied == 1
    assert "goodbye" in result.text


def test_end_to_end_overlap_error_surfaces():
    """Two overlapping patches in one reply — both should land in failed
    with prescriptive merge text, file unchanged."""
    reply = (
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "alpha beta gamma\n"
        "=======\n"
        "X\n"
        ">>>>>>> REPLACE\n"
        "</patch>\n"
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "beta gamma delta\n"
        "=======\n"
        "Y\n"
        ">>>>>>> REPLACE\n"
        "</patch>\n"
    )
    src = "alpha beta gamma delta\n"
    parsed = extract_patches(reply)
    assert len(parsed) == 2
    result = apply_patches(src, parsed)
    assert result.applied == 0
    assert len(result.failed) == 2
    assert result.text == src


def test_repair_reply_duplicate_dividers():
    """Consecutive or duplicate ======= dividers are collapsed."""
    reply = (
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "old code\n"
        "=======\n"
        "=======\n"
        "new code\n"
        ">>>>>>> REPLACE\n"
        "</patch>"
    )
    repaired = repair_reply(reply)
    # Count how many divider lines are left
    assert repaired.count("=======") == 1
    
    # Extract should now succeed perfectly
    parsed = extract_patches(reply)
    assert len(parsed) == 1
    assert parsed[0].search.strip() == "old code"
    assert parsed[0].replace.strip() == "new code"


def test_repair_reply_unclosed_patch():
    """An unclosed <patch> ending with a REPLACE marker is auto-closed."""
    reply = (
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "old code\n"
        "=======\n"
        "new code\n"
        ">>>>>>> REPLACE"
    )
    repaired = repair_reply(reply)
    assert "</patch>" in repaired
    
    parsed = extract_patches(reply)
    assert len(parsed) == 1
    assert parsed[0].search.strip() == "old code"
    assert parsed[0].replace.strip() == "new code"


def test_repair_reply_marker_spaces():
    """Spaces around SEARCH/REPLACE/DIVIDER markers are normalized."""
    reply = (
        "<patch>\n"
        "  <<<<<<<      SEARCH  \n"
        "old code\n"
        "   =======   \n"
        "new code\n"
        "   >>>>>>>   REPLACE  \n"
        "</patch>"
    )
    parsed = extract_patches(reply)
    assert len(parsed) == 1
    assert parsed[0].search.strip() == "old code"
    assert parsed[0].replace.strip() == "new code"



# ---------------------------------------------------------------------------
# Codex `@@ breadcrumb` anchor (slice 1.1 from Codex review)
# ---------------------------------------------------------------------------


from patches import _parse_breadcrumb_lines, apply_patches  # noqa: E402


def test_parse_breadcrumb_lines_strips_leading_anchors():
    """Leading `@@ identifier` lines are split off the SEARCH and
    surfaced as breadcrumbs; the residual SEARCH starts at the first
    non-breadcrumb, non-blank line.
    """
    search = "@@ function reset\n@@ inner block\n  state.score = 0;\n"
    residual, breadcrumbs = _parse_breadcrumb_lines(search)
    assert breadcrumbs == ["function reset", "inner block"]
    assert residual == "  state.score = 0;\n"


def test_parse_breadcrumb_no_anchors_returns_search_unchanged():
    """No leading `@@` lines means no breadcrumbs and SEARCH is
    returned verbatim.
    """
    search = "foo bar\nbaz\n"
    residual, breadcrumbs = _parse_breadcrumb_lines(search)
    assert breadcrumbs == []
    assert residual == search


def test_parse_breadcrumb_malformed_anchor_not_consumed():
    """`@@` without an identifier following is not a valid breadcrumb
    — treat as part of SEARCH text (graceful degrade).
    """
    search = "@@\nfoo\n"
    residual, breadcrumbs = _parse_breadcrumb_lines(search)
    assert breadcrumbs == []
    assert residual == search


def test_breadcrumb_resolves_ambiguous_search():
    """Two identical code blocks; SEARCH alone would match both. With
    a `@@ function_name` breadcrumb, the matcher narrows to the
    function's scope and the patch applies cleanly.
    """
    source = (
        "function setup() {\n"
        "  state.score = 0;\n"
        "  state.player.x = 0;\n"
        "}\n"
        "\n"
        "function resetGame() {\n"
        "  state.score = 0;\n"
        "  state.player.x = 0;\n"
        "}\n"
    )
    patch_with_breadcrumb = Patch(
        search="@@ function resetGame\n  state.score = 0;\n  state.player.x = 0;\n",
        replace="  state.score = 0;\n  state.player.x = 100;\n",
    )
    res = apply_patches(source, [patch_with_breadcrumb])
    assert res.applied == 1, f"failed: {res.failed}"
    assert "state.player.x = 100" in res.text
    # The setup() copy must remain untouched.
    setup_block = res.text.split("function setup()")[1].split("function resetGame")[0]
    assert "state.player.x = 0" in setup_block
    assert "state.player.x = 100" not in setup_block


def test_breadcrumb_without_match_falls_back_gracefully():
    """If the breadcrumb identifier isn't found in source, normal
    matching proceeds against the residual SEARCH. A unique residual
    still applies; an ambiguous residual fails normally.
    """
    source = "function foo() {\n  return 42;\n}\n"
    patch = Patch(
        search="@@ function bar\n  return 42;\n",  # bar doesn't exist
        replace="  return 99;\n",
    )
    res = apply_patches(source, [patch])
    assert res.applied == 1, f"failed: {res.failed}"
    assert "return 99" in res.text


def test_breadcrumb_residual_ambiguity_still_fails_with_helpful_hint():
    """When breadcrumb narrowing kills all matches, fall back to
    original matches and surface the standard ambiguity error. The
    rejection should NOT suggest emitting another `@@` line (the
    model already did) and should still be actionable.
    """
    source = (
        "function a() {\n  x = 1;\n}\n"
        "function b() {\n  x = 1;\n}\n"
    )
    patch = Patch(
        search="@@ function nonexistent\n  x = 1;\n",
        replace="  x = 2;\n",
    )
    res = apply_patches(source, [patch])
    # Breadcrumb didn't resolve; residual matches twice; expect ambiguity.
    assert res.applied == 0
    assert len(res.failed) == 1
    _, _, msg = res.failed[0]
    assert "ambiguous" in msg.lower() or "matched" in msg.lower()


def test_no_breadcrumb_ambiguous_search_suggests_breadcrumb_in_error():
    """When the model didn't use a breadcrumb AND the SEARCH is
    ambiguous, the error message should mention the `@@` option so
    the model knows the tool exists for next turn.
    """
    source = (
        "function a() {\n  x = 1;\n}\n"
        "function b() {\n  x = 1;\n}\n"
    )
    patch = Patch(search="  x = 1;\n", replace="  x = 2;\n")
    res = apply_patches(source, [patch])
    assert res.applied == 0
    _, _, msg = res.failed[0]
    assert "@@" in msg, f"error should mention @@ breadcrumb option; got: {msg!r}"


def test_salvage_nested_search_after_diagnose_inside_prefill():
    """DOOM3DFI 20260902_131715 iter 2: patch-first prefill opened SEARCH,
    model nested <diagnose> + a second SEARCH/REPLACE. Without salvage the
    turn was 'no usable code' despite a valid inner edit."""
    reply = (
        "<patch>\n<<<<<<< SEARCH\n\n\n"
        "<diagnose>step uses gRDX instead of (gRDX-gLX)</diagnose>\n\n"
        "<patch>\n<<<<<<< SEARCH\n"
        "var stepX=rowDist*gRDX/W,stepY=rowDist*gRDY/W;\n"
        "=======\n"
        "var stepX=rowDist*(gRDX-gLX)/W,stepY=rowDist*(gRDY-gLY)/W;\n"
        ">>>>>>> REPLACE\n</patch>\n"
    )
    source = (
        "function castRow(){\n"
        "var stepX=rowDist*gRDX/W,stepY=rowDist*gRDY/W;\n"
        "}\n"
    )
    ps = extract_patches(reply)
    assert len(ps) == 1
    assert ps[0].salvage_reason is not None
    assert "diagnose" not in ps[0].search.lower()
    assert "<<<<<<<" not in ps[0].search
    assert "gRDX-gLX" in ps[0].replace or "(gRDX-gLX)" in ps[0].replace
    res = apply_patches(source, ps)
    assert res.applied == 1, res.failed
    assert "(gRDX-gLX)" in res.text or "gRDX-gLX" in res.text


def test_embedded_marker_in_replace_still_rejected_when_unsalvageable():
    """Salvage must not hide a REPLACE body that still has marker lines."""
    source = "ALPHA\n"
    patch = Patch(
        search="ALPHA\n",
        replace="new\n>>>>>>> REPLACE\nstuff\n",
    )
    res = apply_patches(source, [patch])
    assert res.applied == 0
    assert "embedded" in res.failed[0][2].lower() or "marker" in res.failed[0][2].lower()


def test_focused_slice_marker_in_search_is_stripped_before_matching():
    """DOOM3DF3 20260911 iter 4: the model copied the harness header
    `// --- function `update` (focused slice) ---` into SEARCH. That line is
    prompt prose, not file text — the patch must still apply, and the marker
    must never be written into the game via REPLACE."""
    source = (
        "function update(dt){\n"
        "  if(state.phase!=='play') return;\n"
        "  p.yaw=camera.rotation.y; p.pitch=camera.rotation.x;\n"
        "  syncCamera();\n"
        "}\n"
    )
    patch = Patch(
        search=(
            "// --- function `update` (focused slice: marker line, NOT in file"
            " — never put it in SEARCH) ---\n"
            "function update(dt){\n"
            "  if(state.phase!=='play') return;\n"
            "  p.yaw=camera.rotation.y; p.pitch=camera.rotation.x;\n"
        ),
        replace=(
            "// --- function `update` (focused slice) ---\n"
            "function update(dt){\n"
            "  if(state.phase!=='play') return;\n"
        ),
    )
    res = apply_patches(source, [patch])
    assert res.applied == 1, res.failed
    assert "p.yaw=camera.rotation.y" not in res.text
    assert "focused slice" not in res.text
    assert "syncCamera();" in res.text


def test_focused_slice_marker_strip_leaves_real_comments_alone():
    """Only the harness marker shape is removed; ordinary `// ---` comments
    in game code stay."""
    src = "// --- Update ---\nfunction update(){}\n"
    assert patches._strip_focused_slice_markers(src) == src
    marked = (
        "// --- related state assignments (focused slice: marker line, NOT in file) ---\n"
        "state.score=0;\n"
    )
    assert patches._strip_focused_slice_markers(marked) == "state.score=0;\n"

def test_separately_fenced_model_edits_are_one_complete_reply():
    first = "```html\n<<<<<<< SEARCH\nleft\n=======\nright\n>>>>>>> REPLACE\n```"
    second = first.replace("left", "dark").replace("right", "bright")
    reply = f"Two edits follow.\n{first}\nThe second changes the other label.\n{second}\nDone."
    edits = extract_patches(reply)
    assert [(edit.search, edit.replace) for edit in edits] == [("left", "right"), ("dark", "bright")]
    assert apply_patches("dark left", edits).text == "bright right"
    assert not extract_patches(reply.replace(second, second.replace(">>>>>>> REPLACE", "")))
    assert not extract_patches(reply + "\n<<<<<<< SEARCH\nunfinished")


def test_named_edits_keep_all_siblings_and_reject_an_incomplete_set():
    body = "<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE"
    def named(label, text):
        return f'<patch name="{label}">\n{text}\n</patch>'
    reply = "<patches>\n" + named("1-audio", body) + "\n" + named("2-art", body.replace("old", "older")) + "\n</patches>"
    edits = extract_patches(reply)
    assert [(p.search, p.replace) for p in edits] == [("old", "new"), ("older", "new")]
    nested = reply.replace('<patch name="1-audio">', '<patch>\n<name>Repair the sound</name>')
    assert extract_patches(nested) == edits
    assert not extract_patches(nested.replace("</name>", ""))
    assert not extract_patches(reply.replace("2-art", "../other-file"))
    assert not extract_patches(reply.replace("older\n=======\nnew\n>>>>>>> REPLACE", "unfinished"))
