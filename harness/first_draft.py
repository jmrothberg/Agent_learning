"""Extra work on the first browser build, before it is saved. Off unless AGENT_FIRST_DRAFT is set.

    mend   A page that ends in the middle does not start at all: the model writes on from there. A whole
           page with a syntax error: the model gets the error and the lines around it and sends small edits.
           The same if the page is complete but dies in the browser, or its picture never starts: then the
           model gets the error with the lines around it and answers with a few edits, at most twice.
    grow   mend, then: if the page runs in the browser, the model gets one turn to make a fuller game out
           of it. The larger page is used only if the browser test finds nothing worse than before.

Only the coding model writes game code here. The harness cuts its text, applies its own patches and tests.
The conversation is left as it was, so that the rest of the session sees one ordinary first reply.
Three.js, canvas and plain pages alike; not for /640, /640png and P800 builds.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path

import glance
from patches import apply_patches, extract_patches
from tools import browser_script_error, score_test_report

BACK = (0, 6, 30)   # lines given up at the end of a page that was cut, attempt by attempt
_OPEN = re.compile(r"<html_file[^>]*>[ \t]*\n?", re.I)
_LINE = re.compile(r"HTML line (\d+)")

FULLER = """Your first version runs. Keep what works in it and make it a fuller game in this one turn.

1. Compare it with my request. Add what I asked for and cannot see or do yet.
2. Play it in your mind from the first screen to the end. I must be able to start, to win or finish, and to lose. Whatever I am told to take, open or beat has to react when I do it.
3. Make it grow while I play: something new after about twenty seconds, again after a minute. Places, levels and opponents should look different from each other.
4. Show me what happens: hits, pickups, danger, success.
{ideas}
Every new thing is drawn, can be reached and makes sense in play. Missing a bonus costs nothing. Strong opponents can be beaten. Typing in a text box never moves the player. Buttons and panels do not cover each other or the playfield.
Draw new things in code, no new files. Return only <patch> blocks against your page."""


DEAD = """Your page does not start in the browser.

{errors}
{source}{names}
{why} {look}Fix the cause. Keep validation in place and preserve gameplay.
First name the cause in two or three sentences: which line runs, what it needs, and why that is not there. {form}"""
HANGS = ("Go through the loops in these functions, from the inside out. For each one: what has to change in every round so that it ends, and does it with the measured values? "
         "A step of 0, a rest that never reaches 0 and a search that finds nothing are the usual causes.")
UNREAD = """The browser cannot read your page, so nothing in it runs.

{error}
{source}
Repair that piece of code. If the same slip stands in other places, repair it there too. Keep everything else as it is.
Return only one or a few small <patch> blocks against your page."""
FORM = """Then return one or a few small edits against your page, each exactly in this form:
<patch>
""" + (
    "<<<<<<< SEARCH\n"
    "lines of your page as they are\n"
    "=======\n"
    "the lines that replace them\n"
    ">>>>>>> REPLACE\n"
    "</patch>"
)
QUIET = """Your page runs, but a player sees at once that something is wrong. The browser gives no error for this.

{faults}
Find the cause. {hint} Repair the cause and keep the whole game as it is.
First name the cause and the exact values that are right, in two or three sentences. Check them against every place that makes or uses them. {form}"""
HINT = "It is often one helper whose parameters do not match the way it is called, or a value that is not set yet."
PLACES = "Several things in the wrong place nearly always have one cause: two functions work out the same position in two different ways, or a panel takes room that the playfield also uses. Give every thing its own room: move the playfield or the panel as a whole, not one figure after the other."
_SAID = {"bare": "The player sees no world", "view": "The player cannot see the world", "nan": "This text on the screen holds a value that is none", "words": "These words stand on top of each other", "cut": "This text is cut off at the edge",
         "window": "The page does not fit into the window, so part of it cannot be seen. Make everything fit without scrolling, and call preventDefault for the game keys", "small": "The playfield is far too small. Let it fill the window as far as its proportions and the panels allow (CSS size, sharp pixels), without changing the game", "loose": "Some things hang in the air",
         "big": "One figure is drawn far too large and hides the game", "wide": "The canvas has the wrong size or shape", "far": "The 3D world that is drawn by hand is not seen as it should be", "off": "A thing stands partly outside", "over": "The player has lost before the game could begin: after the start nobody may be hurt for about 5 seconds, and one who only stands there must live for 20 seconds or longer. Put the first enemies out of sight, give the first shots a delay, lower the damage", "early": "One who only stands there loses a life at once, before he can do anything",
         "covered": "A thing is hidden under a panel",
         "number": "This draws nothing, because a number is missing", "colour": "This is no colour, so the color before it stays",
         "zero": "These pictures are never seen, because they are painted with size 0",
         "mixed": "A wrong thing goes into this calculation",
         "full": "The board is full of pieces",
         "speck": "These things are so small that nobody sees them",
         "hidden": "The player sees an empty picture, because all the painting goes into a canvas that is never shown",
         "empty": "This picture has its place on the screen, but nothing was ever painted into it",
         "hole": "Black squares stand around things in the middle of the world. Their pictures are see-through at the corners and no ground was painted under them. Paint the ground of the cells beside them into every such cell first, also where a tree, a stone or a sign stands, then the thing on top",
         "beside": "This figure cannot be seen: it is painted beside its own picture. Where the picture is made, one translate() to the point that counts as 0, 0 in the drawing (often the feet) is missing. It must be the same point by which the picture is placed on the screen later"}
_PLACE = {"view", "bare", "words", "cut", "window", "small", "loose", "off", "covered"}
ORDER = "Trace the failing inputs and check the order in which values are initialized. "
CLOCK = """
The time that requestAnimationFrame gives the first frame can lie a little before performance.now(). With `last = performance.now()` the first dt is then negative, and an index such as Math.floor(t * 3) % 2 is -1, which no list has. Keep dt at 0 or more.
"""
_BAD_VALUE = re.compile(r"undefined|not of type|non-finite|is negative|is less than", re.I)
_NAME = re.compile(r"'([A-Za-z_$][\w$]*)'|\b([A-Za-z_$][\w$.]*) is not ")


def _marked(agent, key: str) -> str:
    import fast_qwen
    return str((fast_qwen.marker(getattr(getattr(getattr(agent, "_backend", None), "info", None), "model", None)) or {}).get(key, "")).strip().lower()


def mode(agent) -> str:
    """'' | 'mend' | 'grow'"""
    wish = os.environ.get("AGENT_FIRST_DRAFT", "").strip().lower()
    if not wish:                    # unset: what the model's own fast_engine.json says ("first_draft": "mend")
        wish = _marked(agent, "first_draft")
    special = any(getattr(agent, name, False) for name in ("_simulator_mode", "_jmr_png_mode", "_p800_mode"))
    return wish if wish in ("mend", "grow") and not special and agent._is_local_backend() else ""


SAVED = Path(__file__).resolve().parents[1] / "games" / ".mend"      # what /mend was set to on this machine; games/ stays out of git


def remembered() -> None:
    """At the start of the chat: the last /mend counts again. A variable set outside comes first."""
    if not os.environ.get("AGENT_FIRST_DRAFT") and SAVED.is_file() and (word := SAVED.read_text(encoding="utf-8").strip()) in ("mend", "off"):
        os.environ["AGENT_FIRST_DRAFT"] = word


def choose(word: str) -> None:
    """/mend on | off | auto, kept for the next start. auto: what the model's own fast_engine.json says."""
    os.environ.pop("AGENT_FIRST_DRAFT", None)
    if word != "auto":
        os.environ["AGENT_FIRST_DRAFT"] = {"on": "mend"}.get(word, word)
    SAVED.parent.mkdir(exist_ok=True)
    SAVED.write_text(os.environ.get("AGENT_FIRST_DRAFT", "auto") + "\n", encoding="utf-8")


def setting() -> str:
    word = os.environ.get("AGENT_FIRST_DRAFT", "").strip().lower()
    return "auto" if not word else "on" if word in ("mend", "grow") else "off"


def ideas(request: str) -> str:
    """Lines with ideas from people's own games for this request. Empty until such a library is there."""
    try:
        from ideas import ideas as find
        return (find(request) or "").strip()
    except Exception:  # noqa: BLE001 - never needed for a build
        return ""


def shape(agent, request: str) -> str:
    """How the world of this kind of game is built, in formulas, from the outline that was found for it.
    A direct build has no opening book in its prompt, and a small model drew the pyramid of cubes flat
    in 12 of 12 games (20261230)."""
    if not mode(agent):
        return ""
    for hit in getattr(agent, "_active_opening_book_recipes", None) or []:
        recipe = hit.get("recipe") or {} if hit.get("kind") == "outline" else {}
        if recipe.get("shape") and any(re.search(rf"\b{re.escape(word)}", request, re.I) for word in recipe.get("shape_words") or []):
            return str(recipe["shape"])
    return ""


def page_of(reply: str) -> tuple[int, str, bool]:
    """(where the last page begins in the reply, the page, whether it was closed). Thoughts do not count."""
    start = reply.rfind("</think>") + 1
    opened = [m for m in _OPEN.finditer(reply, start)]
    if not opened:
        return -1, "", False
    at = opened[-1].end()
    end = reply.lower().find("</html_file>", at)
    return at, reply[at:end if end >= 0 else len(reply)], end >= 0


def cut(reply: str, attempt: int) -> str | None:
    """The reply up to the last whole line of a page that ends in the middle, None for a finished page."""
    at, page, closed = page_of(reply)
    if at < 0 or closed or "</html>" in page.lower():
        return None
    lines = page.rstrip().splitlines()                     # the last line may be half a line
    lines = lines[:max(1, len(lines) - 1 - BACK[attempt])]
    said = [x.strip() for x in lines if x.strip()]
    # Repeated map rows, sprites and closing tags are often intentional.
    if (len(said) > 5 and len(set(said[-5:])) == 1
            and re.match(r"(?:else\s+)?if\s*\(|(?:var|let|const)\s+", said[-1])):
        while lines and lines[-1].strip() in ("", said[-1]):
            lines.pop()
    return reply[:at] + "\n".join(lines)


async def mend(agent, reply: str) -> str:
    at, page, closed = page_of(reply)
    if at >= 0 and not closed and re.search(r"</script>\s*</body>\s*(</html>\s*)?$", page, re.I):     # she stopped one line early: nothing is missing but the end (Zelda 20261228)
        reply = reply.rstrip() + ("" if "</html>" in page.lower() else "\n</html>") + "\n</html_file>"
    for attempt in range(len(BACK)):
        if _stop(agent, after_cut=attempt == 0):
            break
        at, page, _ = page_of(reply)
        said = {"kind": "first_draft_mend", "attempt": attempt + 1, "of_chars": len(reply)}
        if (keep := cut(reply, attempt)) is not None:
            agent._trace({**said, "reason": "the page ended in the middle", "kept_chars": len(keep)})
            more = await _ask(agent, prefill=keep, stage="first_build")
            if len(more) <= len(keep):
                break
            reply = more
            continue
        wrong = await asyncio.to_thread(browser_script_error, page)
        if not wrong:
            break
        new, left = await _edited(agent, page, unreadable(page, wrong), part=_open(agent))      # part: of 17 right edits one did not fit (Quake 20261228)
        better = new != page and _place(left) > _place(wrong)      # errors come in the order of the page: the next one is further on
        agent._trace({**said, "reason": wrong[:240], "now": left[:240], "kept": better})
        if better:
            reply = reply[:at] + new + reply[at + len(page):]
    return reply


def _place(error: str) -> float:
    """The line of a syntax error; past the end for none, before the page if it has no line."""
    found = _LINE.search(error)
    return float(found[1]) if found else 0.0 if error else float("inf")


def unreadable(page: str, wrong: str) -> str:
    """The syntax error with the source around it."""
    lines, n = page.splitlines(), int(_place(wrong))
    rows = [f"  {'>' if i == n else ' '} {i}: {lines[i - 1][:600]}" for i in range(max(1, n - 4), min(len(lines), n + 3) + 1)] if n else []
    if "end of input" in wrong:
        rows.append("\nThe end comes too early: a bracket, brace or quote further up is not closed.")
    elif re.search(r"Unexpected (string|number|template)", wrong) and (up := next((i for i in range(n - 1, max(0, n - 4), -1) if lines[i - 1].strip()), 0)) and re.search(r"[:=(\[,]\s*\{$", lines[up - 1].rstrip()):
        rows.append(f"\nLine {up} opens a list with {{ but a list of plain values needs [ and at its end ]. Change only that sign at both ends, in every list that is written this way, with short edits that hold just that line and one line beside it.")
    return UNREAD.format(error=wrong, source="\n".join(rows))


async def revive(agent, reply: str) -> str:
    """Edits for a complete page that dies in the browser. The normal loop could do this in its next turn,
    but in /mode wait it stops there with a dead page, and nothing could be built on it in here."""
    out = await _revived(agent, reply)
    if os.environ.get("AGENT_EYES", _marked(agent, "eyes")) in ("1", "true"):
        out = await eyes(agent, out)
    return out


async def _revived(agent, reply: str, seen: dict | None = None) -> str:
    at, first, closed = page_of(reply)
    if not closed or agent.browser is None or _stop(agent) or agent.has_pending_user_input():
        return reply
    probes = agent._extract_probes(reply) or None
    page, before = first, seen or await _look(agent, first, 0, probes)
    agent._first_draft_test = first, before
    if _runs(before) or (before.get("quiet") and not before.get("page_errors")):
        new, after = await _seen(agent, first, before, probes)
        agent._first_draft_test = new, after
        return reply[:at] + new + reply[at + len(first):]
    report, talk, failed = before, Talk(first), 0
    for attempt in range(7 if _open(agent) else 2):             # several causes one behind the other: each step forward earns a try
        if failed == 4 or _runs(report) or report.get("test_skipped") or not report or _stop(agent) or agent.has_pending_user_input():
            break
        new, verdict = await _edited(agent, page, what_is_wrong(page, report), prefill="The cause:", part=_open(agent), talk=talk)
        if "syntax error" in verdict and new != page and (wrong := browser_script_error(page)) and _place(verdict) > _place(wrong):
            agent._trace({"kind": "first_draft_revive", "attempt": attempt + 1, "kept": True, "reason": "the next slip is further on", "error": wrong[:240], "now": verdict[:240]})
            talk.result("")
            page, talk = new, talk.on(new)                  # one slip of several is gone: go on from here
            continue
        after = {} if verdict else await _look(agent, new, 1 + attempt, probes)
        verdict = verdict or worse(before, after, dead=True)
        agent._trace({"kind": "first_draft_revive", "attempt": attempt + 1, "kept": not verdict, "reason": verdict[:240],
                      "error": _fault(report)[:240], "now": _fault(after)[:240]})
        forward = bool(verdict and after and not _runs(after) and (_fault(after) != _fault(report) or _stopped_in(after, new) != _stopped_in(report, page) or _further(page, report, new, after)))
        failed += not forward
        talk.result("" if forward else verdict, after)         # told "without success" she made the same right edit again on a page that had it (Mario 20261228)
        if not verdict:
            new, after = await _seen(agent, new, after, probes, talk)      # what the error had hidden (FIVEFLO2 20261227: no figures)
            agent._first_draft_test = new, after
            return reply[:at] + new + reply[at + len(first):]
        if forward:
            page, report = new, after                      # that cause is gone and the next one shows: go on from here
        talk = talk.on(page)
    return reply


async def _seen(agent, page: str, report: dict, probes: list | None, talk: Talk | None = None) -> tuple[str, dict]:
    """Edits for a page that runs but shows faults the program can count -> (the page, its test). Each try
    that leaves fewer is the ground for the next; three without a gain or a minute, two at most after gains, end it."""
    start = time.monotonic()
    until, failed, talk = start + 60, 0, (talk or Talk(page)).on(page)
    for attempt in range(8):
        faults = report.get("quiet") or []
        if not faults or failed == 3 or time.monotonic() > until or _stop(agent) or agent.has_pending_user_input():
            break
        new, verdict = await _edited(agent, page, unseen(page, faults, report.get("broken_values"), report.get("scene"), report.get("values")),
                                     prefill="The cause:", part=_open(agent), talk=talk)        # edits first and reasons after: 1 of 4 right, this way 6 of 6
        after = {} if verdict else await _look(agent, new, 3 + attempt, probes)
        verdict = verdict or worse(report, after, dead=True)
        # A responsive tab can outlive a timed-out visual check.
        left = glance.weight(after) if after.get("quiet") is not None else None
        unverified = not verdict and left is None
        if unverified:
            verdict = "visual checks unavailable"
        elif not verdict and left >= glance.weight(report):
            verdict = "as much stays wrong"
        agent._trace({"kind": "first_draft_unseen", "attempt": attempt + 1, "kept": not verdict, "reason": verdict[:240],
                      "faults": [f"{x['kind']}: {x['what']}"[:120] for x in faults[:4]], "left": left})
        if unverified:
            break
        failed = failed + 1 if verdict else 0
        talk.result(verdict, after)
        if not verdict:
            page, report = new, after
            until = min(max(until, time.monotonic() + 30), start + 120)      # a step forward earns the time for the next one: a found hero, then no time for the black squares (Zelda 20261230)
        talk = talk.on(page)
    return page, report


def unseen(page: str, faults: list[dict], broken: list[str] | None = None, scene: str | None = None, values: str | None = None) -> str:
    """The first faults of each kind with the line, the line that called it and how often."""
    lines, rows, kinds = page.splitlines(), [], []
    for x in faults:
        if kinds.count(x["kind"]) == (3 if x["kind"] in _PLACE else 2) or len(kinds) == 7:
            continue
        kinds.append(x["kind"])
        at = [n for n in x.get("at") or [] if 0 < n <= len(lines)][:3]
        rows.append(f"{_SAID[x['kind']]}: {x['what']}" + (f"  ({x['times']} times)" if x.get("times", 1) > 1 else "") + "\n"
                    + "".join(f"  {'called from line' if i else 'line'} {n}: {lines[n - 1].strip()[:240]}\n" for i, n in enumerate(at)))
    if values:
        rows.append(f"Measured at the first call with a broken value. These are facts, your cause must agree with them:\n{values[:1500]}\n")
    if broken:
        rows.append("While the game runs, these hold a number that is none (NaN). Look at what stands beside it and at where it is made:\n"
                    + "".join(f"  {row[:300]}\n" for row in broken))
    places = [k for k in kinds if k in _PLACE and k not in ("view", "bare", "window", "small")]      # those two are a matter of one size, not of places
    if (places or {"view", "bare"} & set(kinds)) and scene:
        rows.append(f"One frame of your game in numbers, function by function:\n{scene[:3500]}\n")
    return QUIET.format(faults="\n".join(rows), hint=" ".join([HINT] * (len(set(kinds) - _PLACE - {"early", "over"}) > 0 and "this start is good" not in rows[0]) + [PLACES] * bool(places)), form=FORM)


SEE = """This is your running game, a few seconds after the start and after a few keys. Look at the picture next to what was asked for.
Is something plainly wrong that a player sees at once? For example: a figure that must be there cannot be found, two sides that must differ look the same, figures are far too small or too dark to be seen, the camera looks at nothing, the world stands on its head, a text lies over the figures, a large part of the picture is empty.
Judge only what this picture shows. What comes later in the play is not missing. A plain style is not wrong, and neither is a short effect such as a flash or a trail.
Begin with one line that names the worst fault, so that a stranger can check it by looking at the picture: FAULT: and one sentence, only what is seen, no cause and no code. If nothing is plainly wrong, answer only: FAULT: none.
Then find the lines of your page that cause it and repair them. Change only how the game is shown: places, sizes, colors, light, camera. Leave its rules, numbers, levels and words alone. Score, lives, waves, money, speed and difficulty are never the fault here. """
CLAIM = """This is a picture of a running browser game. Somebody says about it: "{claim}"

Check this yourself. First describe in one or two sentences what the picture really shows at that point: count, colors, sizes, places. A number that is a little off does not make it false. Then end with one line: CLAIM: TRUE or CLAIM: FALSE. Write nothing after it."""


HEAD = "The world stands on its head: the ground or the land is above and the sky is below it, or figures are upside down."
LOOSE = "Figures that should stand on the ground hang in the air, far above the floor they belong to, or a figure is cut off by the edge of the picture."
TURN = ("Your last repair helped, but now the world stands on its head: the ground is above, the sky below. One sign is wrong where the world is turned into the picture: "
        "the up direction of the view, y in the projection, or a pitch with the wrong sign. Find it and turn that one sign, for the world and the figures alike. Change nothing else. ")


_RULE = re.compile(r"\b(far too many|too many) (waves|lives|levels|points)|\bpoints? (are|is) (awarded|scored|given)|\btoo (hard|easy|difficult|slow|fast)\b|\bscore (jumps|already|should|reads)|\b(waves?|points) (is|are) (far )?too", re.I)


def _shown(claim: str) -> str:
    """What can be checked in the picture: the fault without its cause in the code, which nobody can see there."""
    short = re.split(r"\s+(?:—|–|because|since|as the code|due to)\s+|\. ", claim, maxsplit=1)[0].strip()
    return short if len(short) > 24 else claim


async def eyes(agent, reply: str) -> str:
    """The model looks at the picture of its own running game and repairs what no counter finds: a board with one
    color for both sides, a hero out of sight. What it says is checked in a question of its own, without the code: it must
    hold for the old picture and no longer for the new one. Asked which of two pictures is better, the model finds
    differences between two that are the same (20261227)."""
    at, page, closed = page_of(reply)
    if not closed or not _open(agent) or _stop(agent) or agent.has_pending_user_input() or not await agent._detect_vlm("coder"):
        return reply
    before = await _look(agent, page, 0, None)
    if before.get("page_errors"):                                        # it ran a moment ago: a crash that comes only now and then (Mr. Do 20261229)
        return await _revived(agent, reply, before)
    talk, start, until = Talk(page), page, time.monotonic() + 60
    turn, good, told, given, bare = "", (page, before), False, "", False
    depth = [x for x in (before.get("scene") or "").splitlines() if " got in this frame" in x]     # a 3D world drawn by hand: the sizes explain what the picture shows
    if depth:
        talk.news += "Measured, the places in the world that go into the projection:\n" + "\n".join(depth[:4]) + "\n\n"
    for attempt in range(3):
        if time.monotonic() > until or not _runs(before) or not before.get("shot") or _stop(agent) or agent.has_pending_user_input():
            break
        agent._next_image_bytes = before["shot"]
        more = await _ask(agent, *talk.messages, {"role": "user", "content": talk.news + (turn or SEE) + FORM},
                          prefill="FAULT: the world stands on its head." if turn else f"FAULT: {given}" if given else "FAULT:", stage="fix")
        # Finish the current stage, then let queued input take priority.
        if agent.has_pending_user_input():
            break
        talk.answered(SEE, more)
        seen = " ".join(more.partition("<patch>")[0].split())
        claim = more.removeprefix("FAULT:").strip().partition("\n")[0].partition("<patch>")[0].strip()[:320]
        if re.match(r"\W*(none|nothing)\b", claim, re.I) or "ALL RIGHT" in claim or not claim:
            agent._trace({"kind": "first_draft_eyes", "attempt": attempt + 1, "kept": False, "reason": "all right", "seen": seen[:400]})
            break
        claim, sure = HEAD if turn else given or _shown(claim), bool(turn or given)
        given = ""
        if "<patch>" not in more:                                        # a fault, but talk to the end of the room and no edit: the hard ones (OutRun, Street Fighter 20261229)
            agent._trace({"kind": "first_draft_eyes", "attempt": attempt + 1, "kept": False, "reason": "a fault named, no edit given", "seen": seen[:400]})
            if bare or not sure and not await _confirmed(agent, before, claim):
                break
            bare, given, talk = True, claim, Talk(page)
            talk.news += "You named this fault before and then thought so long that no edit came. Now the cause in one sentence, then the edits at once. " + (
                f"One frame of your game in numbers, function by function:\n{before['scene'][:2500]}\n\n" if before.get("scene") else "")
            until = max(until, time.monotonic() + 40)
            continue
        if not sure and _RULE.search(claim.partition(". ")[0]):
            agent._trace({"kind": "first_draft_eyes", "attempt": attempt + 1, "kept": False, "reason": "a rule, not a picture", "seen": seen[:400]})
            break
        if not sure and not await _confirmed(agent, before, claim):
            agent._trace({"kind": "first_draft_eyes", "attempt": attempt + 1, "kept": False, "reason": "it is not so", "seen": seen[:200] + " CHECK: " + getattr(agent, "_eye_said", "")})
            break
        if agent.has_pending_user_input():
            break
        done = apply_patches(page, extract_patches(more))
        new = done.text
        why = "no edit fits" if new == page else (error := browser_script_error(new)) and f"JavaScript syntax error at {error}" or ""
        after = {} if why else await _look(agent, new, 1 + attempt, None)
        if agent.has_pending_user_input():
            break
        why = why or worse(before, after, dead=True) or ("more is wrong than before" if glance.weight(after) > glance.weight(before) else "")
        unverified = not why and not after.get("shot")
        if unverified:
            why = "visual checks unavailable"
        if not why and (lost := glance.gone(before.get("scene"), after.get("scene"))) and lost in new:
            why = f"what {lost}() painted is no longer in the picture"
        if not why and glance.changed(before["shot"], after.get("shot")) < .001:
            why = "the picture is the same as before, the fault is still there"
        if not why and await _true(agent, after["shot"], claim) is not False:
            why = "the new picture still shows the fault"
        head = not why and not turn and await _true(agent, after["shot"], HEAD) and not await _true(agent, before["shot"], HEAD)
        if not why and not head and await _true(agent, after["shot"], LOOSE) and not await _true(agent, before["shot"], LOOSE):
            why = "now figures hang in the air or are cut off at the edge"       # fighters made larger, their floor not (Mortal Kombat 20261229)
        agent._trace({"kind": "first_draft_eyes", "attempt": attempt + 1, "kept": not why, "reason": why[:240], "seen": seen[:400], "edits": done.applied, "head": bool(head)})
        if unverified:
            break
        talk.result(why, after)
        if why.startswith(("the picture is the same", "the new picture still")) and not told:       # her guess was wrong: what the page really does (OutRun 20261228: a road that was never painted)
            told = True
            talk.news += await glance.skipped(agent.browser, agent._bon_candidate_path(0), _from(page)) + (f"One frame of your game in numbers, function by function:\n{before['scene'][:2500]}\n\n" if before.get("scene") else "")
        if not why:                                                      # a fresh look: with its old answer in sight it says the same again
            page, before, talk, turn = new, after, Talk(new), TURN if head else ""
            until += 40 * bool(head)
            good = good if head else (page, before)
    page = good[0]                                                       # still on its head: back to the last sound one
    return reply if page == start else reply[:at] + page + reply[at + len(start):]


async def _confirmed(agent, before: dict, claim: str) -> bool:
    """Only check a second frame if the first confirms the fault."""
    if not await _true(agent, before["shot"], claim):
        return False
    return not before.get("later") or await _true(agent, before["later"], claim) is True


async def _true(agent, shot: bytes, claim: str) -> bool | None:
    """Does the picture show this? None = no clear answer."""
    answer = await _about(agent, shot, CLAIM.format(claim=claim.replace('"', "'")))
    agent._eye_said = answer[:260]
    said = re.findall(r"CLAIM:\W*(TRUE|FALSE)", answer, re.I)
    return said[0].upper() == "TRUE" if said else None


async def _about(agent, shot: bytes, question: str) -> str:
    kept = list(agent._messages)
    agent._messages[:] = [{"role": "system", "content": "You describe pictures of games exactly and believe only what you see."},
                          {"role": "user", "content": question}]
    agent._next_image_bytes, agent._reply_cap = shot, 250                 # with the answer given it would go on and write the whole game
    try:
        return await agent._stream(agent._token_cb_wrapper, prefill="The picture shows", prefill_force=True, stage="fix")
    finally:
        agent._messages[:], agent._reply_cap = kept, 0


def _inside(lines: list[str], n: int) -> str:
    """The function a line stands in, with its parameters: a call that does not match them is seen at once."""
    depth = len(lines[n - 1]) - len(lines[n - 1].lstrip())
    for k in range(n - 1, max(0, n - 400), -1):
        row = lines[k - 1]
        found = re.search(r"(?:function\s*\*?\s*([\w$]+)\s*|(?:const|let|var)\s+([\w$]+)\s*=\s*(?:function\s*)?)(\([^()]*\))\s*(?:=>\s*)?\{\s*(?://.*)?$", row)
        if found and (len(row) - len(row.lstrip()) < depth or not depth):
            return f"    [in {found[1] or found[2]}{found[3]}, line {k}]" if depth else ""
    return ""


def _fault(report: dict) -> str:
    """The first thing that keeps the page from running."""
    return str(next(iter(report.get("page_errors") or report.get("soft_warnings") or []), ""))


def _stopped_in(report: dict, page: str = "") -> list[str]:
    """The functions it stopped in, all the way out. The same words in another function are the next fault: one of two pairs of
    functions was repaired, and eight right edits were thrown away (Metal Slug 20261230). The two inner ones are not
    enough: rr() and fillRR() were called by the next picture with the same mistake (Mario 20261230)."""
    lines, names = page.splitlines(), re.findall(r"^\s*line \d+ in ([^:]+):", str(report.get("values") or ""), re.M)
    for n in report.get("call_path") or []:
        if 0 < n <= len(lines) and (lines[n - 1][:1].isspace() or re.match(r"(async )?function\b", lines[n - 1])):
            names.append(next((m[1] or m[2] for row in reversed(lines[:n]) if (m := re.match(r"\s{0,4}(?:async )?function\*? ([\w$]+)|\s{0,2}(?:const|let|var) ([\w$]+) = [^;]*=>", row))), ""))
    return names


def _further(page: str, report: dict, new: str, after: dict) -> bool:
    """The same error in the same functions, but at a later line that stood in the page before the edit: the guard's picture was
    found and the hero's, two lines below, had the same mistake. Nine right edits were thrown away (Prince of Persia 20261230)."""
    old, now = page.splitlines(), new.splitlines()
    one, two = ([rows[n - 1].strip() for n in reversed(r.get("call_path") or []) if 0 < n <= len(rows)] for r, rows in ((report, old), (after, now)))
    before, behind = next(((a, b) for a, b in zip(one, two) if a != b), ("", ""))
    old = [x.strip() for x in old]
    return bool(before and behind in old and old.count(before) == old.count(behind) == 1 and old.index(behind) > old.index(before))


def what_is_wrong(page: str, report: dict) -> str:
    """The error, the source where it happened, and every line with the names in it."""
    if report.get("page_errors") and (wrong := browser_script_error(page)):      # the browser says no line for it
        return unreadable(page, wrong) + "\nFirst name the cause in one or two sentences. " + FORM
    errors = list(dict.fromkeys(map(str, report.get("page_errors") or (report.get("soft_warnings") or [])[:3])))[:3]
    lines, names, picked = page.splitlines(), [], False
    slices = report.get("crash_source_slices") or []
    said = " ".join(map(str, report.get("page_errors") or []))
    if slices and "Failed to execute" in said:             # it names the browser's own function, never the bad value
        row = next((r for r in slices[0]["snippet"].splitlines() if r.lstrip().startswith(">")), "").partition(":")[2]
        found = [(name, "") for name in re.findall(r"(?<![\w$.'\"])[A-Za-z_$][\w$]*", row)
                 if name != "Math" and not re.search(rf"\b{re.escape(name)}\.\w+\s*\($", row.split("(")[0] + "(")
                 and re.search(rf"\b(?:const|let|var|function)\b[^;\n]*?(?<![\w$.]){re.escape(name)}(?![\w$])", page)]
    elif slices and "(reading '" in said:                 # what is missing is the thing before the dot, not the word after it
        row = next((r for r in slices[0]["snippet"].splitlines() if r.lstrip().startswith(">")), "").partition(":")[2]
        found = [(name, "") for name in dict.fromkeys(re.findall(r"(?<![\w$.'\"])([A-Za-z_$][\w$]*)\s*(?:\[[^\]]*\]\s*)*[.\[]", row)) if name not in ("Math", "ctx", "this", "document", "window")]
    else:
        found = _NAME.findall(said)
    for name in dict.fromkeys(a or b.split(".")[0] for a, b in found):
        rows = [f"  {n}: {line.strip()[:160]}" for n, line in enumerate(lines, 1)
                if re.search(rf"(?<![\w$]){re.escape(name)}(?![\w$])", line)]
        made = [f"  {n}: {line.strip()[:160]}" for n, line in enumerate(lines, 1) if re.search(rf"(?<![\w$.]){re.escape(name)}\s*=(?!=)|function\s+{re.escape(name)}\b", line)]
        if rows:
            at = slices[0]["line"] if slices else 0
            made.sort(key=lambda row: abs(int(row.split(":")[0]) - at))
            picked = picked or bool(slices and made and re.search(rf"(?<![\w$.]){re.escape(name)}\s*=[^=;]*\[[^;]*%", made[0]))
            names.append(f"\nWhere {name} gets its value:\n" + "\n".join(made[:5]) if made and slices and ("(reading '" in said or "Failed to execute" in said) else f"\nLines with {name}:\n" + "\n".join(rows[:8]))
    marked = next((row for x in slices[:1] for row in x["snippet"].splitlines() if row.lstrip().startswith(">")), "")
    # only where a list is read by a running time; anywhere else it leads away from the cause (Bomberman and Quake 20261228: 8 tries lost)
    clock = ("%" in marked or picked) and _BAD_VALUE.search(" ".join(errors)) and "requestAnimationFrame" in page and re.search(r"=\s*performance\.now\(\)", page)
    source = "".join(f"\nAt line {x['line']}:\n{x['snippet']}\n" for x in slices)
    made = {}
    for n, line in enumerate(lines, 1):
        if found := re.match(r"\s{0,4}(?:async\s+)?function\s*\*?\s*([\w$]+)\s*\(", line):
            made.setdefault(found[1], []).append(n)
    near = "\n".join(x["snippet"] for x in slices)
    twice = [f"  {name}: lines {', '.join(map(str, at))}\n" for name, at in made.items() if len(at) > 1 and re.search(rf"(?<![\w$.]){re.escape(name)}\s*\(", near)]
    if twice:              # the others would stop the page next
        twice += [f"  {name}: lines {', '.join(map(str, at))}\n" for name, at in made.items()
                  if len([n for n in at if lines[n - 1][:1] in ("f", "a")]) > 1 and f"  {name}: lines {', '.join(map(str, at))}\n" not in twice]
        source = ("\nLook here first. These functions are written more than once. JavaScript keeps only the last one, also for the calls that mean the first. "
                  "Give one of each pair another name, with the calls that belong to it, all of them now:\n" + "".join(twice) + source)
    if report.get("values"):
        source = f"\nMeasured at the moment of the crash. These values are facts, your cause must agree with them:\n{report['values'][:1500]}\n" + source
    path = [n for n in report.get("call_path") or [] if 0 < n <= len(lines)]
    if path:
        source += "\nHow the script came there:\n" + "".join(f"  {'called from line' if i else 'line'} {n}: {lines[n - 1].strip()[:200]}{_inside(lines, n)}\n" for i, n in enumerate(path))
    if report.get("broken_values"):
        source += "\nThese values of the game are broken (NaN) at that moment. Look at what stands beside them and at where they are made:\n" + "".join(f"  {row[:300]}\n" for row in report["broken_values"])
    hangs = any("a loop never ends" in str(e) or "a loop in the script never ends" in str(e) for e in errors)
    return DEAD.format(errors="\n".join(e[:400] for e in errors), source=source, names="".join(names[:3]) + "\n" * bool(names) + CLOCK * bool(clock),
                       why=HANGS if hangs else "Find why this happens when the page loads.", look="" if clock or hangs else ORDER, form=FORM)


def _again(page: str, more: str) -> str:
    """The function that an edit made a second time above the old one, which wins (Zelda 20261230: right code that never ran)."""
    make = r"^\s*(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\("
    new = apply_patches(page, extract_patches(more)).text
    for name in dict.fromkeys(re.findall(make, "\n".join(re.findall(r"^=======\n(.*?)^>>>>>>>", more, re.M | re.S)), re.M)):
        one = re.compile(rf"^function\s+{re.escape(name)}\s*\(", re.M)
        if len(one.findall(page)) == 1 and len(one.findall(new)) == 2 and [*one.finditer(new)][1].start() - len(new) == one.search(page).start() - len(page):
            return f"{name}()"
    return ""


class Talk:
    """The repairs of one page as one conversation. The page is read once (13 s for a full game); each further
    try costs its note (1.5 s). Edits that were used stay in it, so that the model knows how the page looks now.
    Edits that were not are only told in a line: with the whole answer in sight it writes the same one again
    (20261227: 334, 334 and 334 tokens)."""
    def __init__(self, page: str) -> None:
        self.messages = [{"role": "assistant", "content": f"<html_file>\n{page}</html_file>"}]
        self.news, self.failed, self.last, self.room, self.page = "", [], ("", ""), 2 * len(page) + 20000, page

    def answered(self, note: str, more: str) -> None:
        self.last = note, more

    def result(self, why_not: str, report: dict | None = None) -> None:
        note, more = self.last
        if not why_not:
            self.messages += [{"role": "user", "content": self.news + note}, {"role": "assistant", "content": more}]
            self.news, self.failed = "These edits are in your page now.\n\n", []
            return
        if (report or {}).get("page_errors"):                            # "it does not run" helps nobody
            why_not = f"with it the page stops with {str(report['page_errors'][0])[:240]}" + "".join(
                f"\n{x['snippet']}" for x in (report.get("crash_source_slices") or [])[:1])
        if not why_not.startswith(("no edit", "JavaScript")) and (again := _again(self.page, more)):
            why_not += f". Your edit wrote {again} a second time and left the old one further down in the page. The last one counts, so your new one never ran: put it in the place of the old one"
        idea = " ".join(more.partition("<patch>")[0].removeprefix("The cause:").split())[:400]
        self.failed = [*self.failed, f"- {idea or 'small edits'}\n  Result: {why_not[:700]}"][-3:]
        self.news = (self.news.partition("Tried without success")[0] + "Tried without success, so the cause is another one or the repair was wrong. Your page is as it was before:\n"
                     + "\n".join(self.failed) + "\nDo something different this time.\n\n")

    def on(self, page: str) -> "Talk":
        """The same conversation, or a new one when it has grown longer than reading the page again."""
        self.page = page
        return self if sum(len(m["content"]) for m in self.messages) < self.room else Talk(page)


async def _edited(agent, page: str, note: str, prefill: str = "<patch>\n<<<<<<< SEARCH\n", part: bool = False, talk: Talk | None = None) -> tuple[str, str]:
    """One turn on this page -> (the page with the model's edits, why they cannot be used or '')"""
    talk = talk or Talk(page)
    more = await _ask(agent, *talk.messages, {"role": "user", "content": talk.news + note}, prefill=prefill, stage="fix")
    talk.answered(note, more)
    edits = extract_patches(more)
    done = apply_patches(page, edits) if edits else None
    if done and done.failed and not (part and done.text != page):          # part: the browser is asked at once whether what fits is a gain
        return page, f"{len(done.failed)} of {len(edits)} edits do not fit"      # half a change is worse than none
    if not done or done.text == page:
        return page, "no usable edits"
    return done.text, await asyncio.to_thread(browser_script_error, done.text) or ""


async def grow(agent, reply: str) -> str:
    at, page, closed = page_of(reply)
    if not closed or agent.browser is None or _stop(agent) or agent.has_pending_user_input():
        return reply
    probes = agent._extract_probes(reply) or None
    tested, before = getattr(agent, "_first_draft_test", None) or ("", {})
    # Only grow needs a full baseline to compare two builds. The normal
    # build loop already runs the complete browser checks after mend.
    if tested != page or _open(agent):
        before = await _play(agent, page, 0, probes)
    if not _runs(before) or _stop(agent) or agent.has_pending_user_input():
        return reply
    extra = ideas(agent._goal or "")
    new, verdict = await _edited(agent, page, FULLER.format(ideas=f"5. {extra}\n" if extra else ""))
    after = {} if verdict else await _play(agent, new, 3, probes)
    verdict = verdict or worse(before, after)
    agent._trace({"kind": "first_draft_grow", "kept": not verdict, "reason": verdict[:240], "chars": [len(page), len(new)],
                  "scores": [round(score_test_report(r), 1) for r in (before, after) if r]})
    return reply if verdict else reply[:at] + new + reply[at + len(page):]


def worse(before: dict, after: dict, dead: bool = False) -> str:
    """What the browser test holds against the new page, '' if nothing. dead: the page before never ran,
    so warnings about its play could not show there and only new errors count."""
    if not _runs(after):
        return "it does not run"
    kinds = ("errors",) if dead else ("errors", "soft_warnings")
    new = _complaints(after, kinds) - _complaints(before, kinds)
    if new:
        return "new: " + " | ".join(sorted(new))
    was = {p.get("name") for p in before.get("probes") or [] if p.get("ok")}
    lost = was - {p.get("name") for p in after.get("probes") or [] if p.get("ok")}
    if lost:
        return "checks that passed before fail: " + ", ".join(sorted(map(str, lost)))
    # A single responsive key can mask the loss of another. Only compare
    # controls the browser actually exercised again with detailed evidence.
    prior = (before.get("input_test") or {}).get("responsive_evidence") or {}
    check = after.get("input_test") or {}
    if prior and check.get("ran") and isinstance(check.get("responsive_evidence"), dict):
        # Click numbers are positions in a search that stops on the first hit.
        # Only a complete search can establish that clicks no longer work.
        def controls(labels):
            return {"Click" if re.fullmatch(r"Click[0-9]+", label) else label for label in labels}

        tried = controls(check.get("keys_tried") or [])
        if not check.get("click_sweep_complete"):
            tried.discard("Click")
        lost = (controls(prior) & tried) - controls(check["responsive_evidence"])
        if lost:
            return "controls stopped responding: " + ", ".join(sorted(lost))
    return "it no longer answers the keys" if _answers(before) and not _answers(after) else ""


def _complaints(report: dict, kinds: tuple = ("errors", "soft_warnings")) -> set[str]:
    """Kinds of errors and warnings. Files that are not there yet do not count: at this moment the
    pictures and sounds of the first build have not been made, and how many are missed varies."""
    skip = ("Failed to load resource", "asset_path_missing", "STRICT FIX HINT", "missing_asset")
    if _answers(report):            # it guesses from the page's own numbers and is wrong for first-person games (Doom 20261227 walked)
        skip += ("PLAYER-STUCK",)
    rows = [str(x) for key in kinds for x in report.get(key) or []]
    return {re.sub(r"\d+", "0", row)[:70] for row in rows if not any(word in row for word in skip)}


def _answers(report: dict) -> bool:
    return bool(report.get("alive") or (report.get("input_test") or {}).get("any_change"))


def _runs(report: dict) -> bool:
    """No error and a living picture. A title screen may stand still if the keys bring it to life."""
    if not report or report.get("page_errors") or report.get("test_skipped"):
        return False
    if report.get("alive"):
        return True
    still = report.get("frozen_canvas") is True or (report.get("canvas") or {}).get("raf_ran") is False
    return _answers(report) or not still


def _stop(agent, after_cut: bool = False) -> bool:
    """after_cut: a page the repetition guard cut in the middle is just what mend is for."""
    return bool(agent._user_force_done or agent._ensure_stop_event().is_set()
                or any(getattr(agent, f"_last_stream_{why}", False) for why in (("crashed",) if after_cut and getattr(agent, "_last_stream_looped", False)
                                                                                   else ("looped", "stalled", "crashed"))))


# No beginning may end in a space: a word carries its own space, so after one only a digit or a sign fits, and she begins with an invented number (20261228).
async def _ask(agent, *messages: dict, prefill: str, stage: str) -> str:
    """One more stream on the same conversation, which is put back afterwards."""
    before = list(agent._messages)
    if stage == "fix":
        agent._reply_cap = 9000                            # small edits: one that ran on without an end cost ten minutes (Quake 20261228)
    try:
        agent._messages.extend(messages)
        more = await agent._stream(agent._token_cb_wrapper, prefill=prefill, prefill_force=True, stage=stage)
        if stage == "fix" and not getattr(agent, "_last_stream_crashed", False):
            agent._last_stream_looped = agent._last_stream_stalled = False      # one repair that went round in circles is one failed try, not the end of all (Asteroids 20261229)
        return more
    finally:
        agent._messages[:], agent._reply_cap = before, 0


def _from(page: str) -> str:
    """The page as it runs from candidates/iter_NN/: the libraries beside the game are two folders up."""
    return re.sub(r"""(\bsrc\s*=\s*["']?)(?:\./)?browser-libs/""", r"\1../../browser-libs/", page)


async def _play(agent, page: str, number: int, probes: list | None) -> dict:
    """The usual browser test, from the folder of the game, so that its files are found."""
    path = agent._bon_candidate_path(number)
    path.write_text(page := _from(page), encoding="utf-8")
    report = await agent.browser.load_and_test(path, probes=probes, goal=agent._goal or "") or {}
    if not report or not _open(agent) or report.get("page_errors") or _runs(report):
        return report
    # load_and_test took its snapshot before these controls. A handler can draw and then throw.
    errors = getattr(agent.browser, "_page_errors", ())
    start = len(errors)
    moved = await glance.moves(agent.browser._page)
    if failures := errors[start:]:
        report["page_errors"] = list(dict.fromkeys(failures))
        report["errors"] = [*(report.get("errors") or []), *report["page_errors"]]
        report["ok"] = False
    elif moved:
        report["alive"], report["frozen_canvas"] = True, False
        report["soft_warnings"] = [x for x in report.get("soft_warnings") or [] if not str(x).startswith(("FROZEN-CANVAS", "HEURISTIC: canvas drew"))]
    return report


def _open(agent) -> bool:
    return getattr(agent.browser, "_page", None) is not None


async def _look(agent, page: str, number: int, probes: list | None) -> dict:
    """What a repair goes by: two seconds in the open browser, or the usual test where none is open."""
    return await glance.glance(agent.browser, agent._bon_candidate_path(number), _from(page)) if _open(agent) else await _play(agent, page, number, probes)


async def improve(agent, reply: str) -> str:
    """The hook in the build loop. Whatever goes wrong in here, the first draft is still there."""
    how = mode(agent)
    if not how or page_of(reply)[0] < 0:
        return reply
    agent._first_draft_test = None
    for step in (mend, revive, grow) if how == "grow" else (mend, revive):
        try:
            reply = await step(agent, reply)
        except Exception as exc:  # noqa: BLE001
            agent._trace_exception("first_draft_error", exc)
    return reply
