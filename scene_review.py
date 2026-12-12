"""Temporary layout references for illustrated scenes. Never write to game assets."""
import base64
import re
from pathlib import Path


def scene_brief(goal):
    """Match interaction with scenery, not a title or a generic HUD overlay."""
    if re.search(r"\b(?:point[- ]and[- ]click|hotspots?|QTEs?|quick[- ]time|timed reactions?|"
                 r"interactive (?:illustrations?|scenes?)|painted (?:scenes?|backdrops?))\b", goal or "", re.I):
        return ("Keep anything that moves, breaks or disappears separate from the painted scenery. "
                "Feet meet the visible ground. Each action or click lands on what the player sees.")
    return ""


def needs_guide(goal, notes):
    return bool(scene_brief(goal) or re.search(
        r"\b(?:misaligned|align(?:ment)?|offset|floats?|floating|hovers?|hovering|hitbox|hotspot|"
        r"behind the scenery|off the platform|empty (?:space|water|ground)|feet|wrong spot|midair|"
        r"airborne|gap (?:under|between)|sinks? into|buried in)\b",
        " ".join(notes), re.I))


def sprite_padding(directory, layout, note):
    """Measure clear margins on the named art. The edge of a cell can be far from the feet."""
    from PIL import Image

    words = set(re.findall(r"[a-z]{4,}", note.lower()))
    words.update(word[:-3] for word in tuple(words) if word.endswith("ing"))
    candidates = []
    for sheet in layout:
        for index, name in enumerate(sheet["names"]):
            if name.startswith("bg_"):
                continue
            hits = words.intersection(re.findall(r"[a-z]{4,}", name.lower()))
            if hits:
                candidates.append((len(hits), name, sheet, index))
    margins = []
    previous = None
    for _, name, sheet, index in sorted(candidates, key=lambda t: -t[0])[:4]:
        w, h = sheet["cell_w"], sheet["cell_h"]
        if Path(sheet["file"]).name != sheet["file"]:
            continue
        try:
            if sheet is not previous:
                with Image.open(directory / sheet["file"]) as im:
                    alpha = im.convert("RGBA").getchannel("A")
                previous = sheet
            box = alpha.crop((index*w, 0, (index+1)*w, h)).getbbox()
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        if box and box != (0, 0, w, h):
            x, y, right, bottom = box
            margins.append(f"{name} {x}/{y}/{w-right}/{h-bottom}")
    return ("Transparent margins in the art (left/top/right/bottom in pixels) " + ", ".join(margins)) if margins else ""


def stage_crop(layout, observed=None):
    """Use the measured screen rectangle for replays. Never guess which scene was playing."""
    from assets import _is_full_bleed_asset_name

    for i, sheet in enumerate(layout):
        w, h = sheet["cell_w"], sheet["cell_h"]
        for j, name in enumerate(sheet["names"]):
            if not _is_full_bleed_asset_name(name):
                continue
            if observed is None:
                return sheet["file"], name, [j*w, 0, w, h, 0, 22, 800, 578]
            index, x, y, cw, ch, *dest = observed
            if index == i and j*w <= x < x+cw <= (j+1)*w and 0 <= y < y+ch <= h:
                return sheet["file"], name, [x, y, cw, ch, *dest]


async def ruler_view(png, crop=None):
    """Render a separate QA page with edge rulers. The original PNG stays intact."""
    import asyncio
    from playwright.async_api import async_playwright, Error

    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    try:
        async with asyncio.timeout(12), async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                page = await browser.new_page()
                uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
                result = await page.evaluate("""async ([uri, crop]) => {
                    const image = new Image();
                    image.src = uri;
                    await image.decode();
                    const board = document.createElement('canvas');
                    const w = board.width = crop ? 800 : image.width;
                    const h = board.height = crop ? 600 : image.height;
                    const ctx = board.getContext('2d');
                    ctx.fillStyle = '#12161c';
                    ctx.fillRect(0,0,w,h);
                    ctx.drawImage(image,...(crop || [0,0]));
                    ctx.font = 'bold 14px monospace';
                    const step = Math.max(100, Math.ceil(Math.max(w,h)/1000)*100);
                    for (let axis of ['x','y']) {
                        for (let v=step; v < (axis==='x'?w:h); v+=step) {
                            const x=axis==='x'?v:0, y=axis==='y'?v:0;
                            ctx.fillStyle = 'rgba(0,0,0,.38)';
                            ctx.fillRect(x,y,x?2:w,y?2:h);
                            ctx.fillStyle = 'rgba(255,255,255,.62)';
                            ctx.fillRect(x,y,x?1:w,y?1:h);
                            ctx.fillStyle = '#101521';
                            ctx.fillRect(x,y,44,18);
                            ctx.fillStyle = '#8df7ff';
                            ctx.fillText(axis+v,x+2,y+14);
                        }
                    }
                    return board.toDataURL().split(',')[1];
                }""", [uri, crop])
                return base64.b64decode(result)
            finally:
                await browser.close()
    except (Error, OSError, TimeoutError):
        return None


async def scene_reference(directory, layout, frames):
    """Pair the real action with its own backdrop, or offer an opening art reference."""
    observed = frames[-1].get("backdrop") if frames else None
    if frames and not observed:
        return
    scene = stage_crop(layout, observed)
    if not scene:
        return
    filename, name, crop = scene
    if Path(filename).name != filename:
        return
    try:
        data = (directory / filename).read_bytes()
    except OSError:
        return
    guide = await ruler_view(data, crop)
    if guide:
        label = "Backdrop at replay position" if frames else "Example backdrop scaled to the play area"
        return guide, f"{label} ({name}). Rulers are for review only. Keep them out of the game."


async def capture_reference(directory, layout, frames, capture):
    """An explicit player capture can be from a different scene than the automatic replay."""
    for frame in reversed(frames):
        if not frame.get("backdrop"):
            continue
        try:
            if Path(frame["path"]).read_bytes() != capture:
                continue
        except OSError:
            continue
        if reference := await scene_reference(directory, layout, [frame]):
            return reference
    if guide := await ruler_view(capture):
        return guide, "Player view with review rulers. Keep the rulers out of the game."
