"""Check the actual pixels of each P800 sprite before it enters a shared sheet."""
import os
import re
import json
import shutil
import tempfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageChops, ImageDraw


class RedrawUnavailable(ValueError):
    """The requested images could not be prepared. The current sheets are intact."""


def split_redraw(reply, layout, *, warnings=None):
    """Read a writer's optional art request before its normal repair reply."""
    from agent_helpers import _strip_thinking

    visible = _strip_thinking(reply).lstrip()
    block_start = re.search(r"(?m)^[ \t]*<redraw>", visible)
    if not block_start:
        return [], reply
    preamble = visible[:block_start.start()]
    if re.search(r"(?:<html_file>|<html\b|<script\b|<patch>|<<<<<<< SEARCH|^```)", preamble, re.M | re.I):
        return [], reply
    block, end, remaining = visible[block_start.end():].partition("</redraw>")
    if not end:
        # An empty action has no images to change. An independently valid edit
        # can still run through the ordinary source and board checks.
        empty = re.match(r"\s*\[\s*\]\s*", block)
        if empty:
            from patches import extract_patches
            remaining = block[empty.end():]
            if extract_patches(remaining):
                return [], remaining
        raise ValueError("Close the artwork request with </redraw>.")
    try:
        specs = _redraw_specs(json.loads(block), layout)
    except ValueError as exc:
        if warnings is None or not remaining.strip():
            raise
        warnings.append(f"Artwork request was not applied: {exc}")
        specs = []
    return specs, remaining.strip()


def _redraw_specs(entries, layout):
    cells = {name: (sheet["cell_w"], sheet["cell_h"]) for sheet in layout for name in sheet["names"]}
    if not isinstance(entries, list):
        raise ValueError("Supply a list of existing images to redraw.")
    specs = []
    for entry in entries:
        view = entry.get("view", entry.get("camera")) if isinstance(entry, dict) else None
        if (not isinstance(view, str) or not view.strip()
                or not all(isinstance(entry.get(k), str) and entry[k].strip() for k in ("name", "prompt"))):
            raise ValueError("Each redraw needs its existing name, camera view in words and image description in prompt.")
        name = entry["name"]
        if name not in cells:
            raise ValueError(f"Unknown or repeated packed image in redraw: {name}")
        specs.append(dict(name=name, view=view, prompt=entry["prompt"], size=list(cells.pop(name))))
    return specs


def redraw_sheets(source, layout, specs, generate, best, snapshots):
    """Replace only requested atlas cells and keep saved builds paired with their art."""
    directory = source.parent
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        errors = {}
        poses = generate(specs, stage / "poses", cache_dir=directory / "_asset_cache", errors=errors)
        surfaces = {s["name"] for s in specs if s["_p800_art"] in ("tile", "scene")}
        poses = check_poses(poses, errors, opaque_surfaces=surfaces)
        missing = [s["name"] for s in specs if s["name"] not in poses]
        if missing:
            details = [name + ": " + errors.get(name, "no image returned") for name in missing]
            raise RedrawUnavailable("Could not redraw " + " | ".join(details))
        changed = []
        changed_poses = []
        for sheet in layout:
            if not poses.keys() & set(sheet["names"]):
                continue
            name = sheet["file"]
            with Image.open(directory / name) as original:
                atlas = original.convert("RGBA")
            size = (sheet["cell_w"], sheet["cell_h"])
            before = len(changed_poses)
            for i, pose in enumerate(sheet["names"]):
                if pose in poses:
                    with Image.open(poses[pose]) as image:
                        replacement = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
                    left = i * size[0]
                    cell = atlas.crop((left, 0, left + size[0], size[1]))
                    if cell.tobytes() != replacement.tobytes():
                        atlas.paste(replacement, (left, 0))
                        changed_poses.append(pose)
            if before == len(changed_poses):
                continue
            atlas.save(stage / name)
            changed.append(name)
        if not changed:
            return []
        archive = Path(tempfile.mkdtemp(prefix="art-", dir=directory))
        manifest = source.with_suffix(".p800-atlas.json")
        try:
            shutil.copy2(manifest, archive / manifest.name)
            for sheet in layout:
                name = sheet["file"]
                shutil.copy2(directory / name, archive / name)
        except BaseException:
            shutil.rmtree(archive)
            raise
        for revision in (*snapshots, best):
            ref = revision.with_suffix(".p800-art")
            if revision.is_file() and not ref.exists():
                ref.symlink_to(os.path.relpath(archive, ref.parent), target_is_directory=True)
        try:
            for name in changed:
                (stage / name).replace(directory / name)
        except BaseException:
            for name in changed:
                shutil.copy2(archive / name, directory / name)
            raise
        return changed_poses


def empty_first_person_view(frame):
    """Check the world beside the foreground weapon, below the HUD and above the floor."""
    with Image.open(frame) as image:
        w, h = image.size
        pixels = image.convert("RGB")
        left = pixels.crop((w // 10, h // 3, 2 * w // 5, 2 * h // 3)).getextrema()
        right = pixels.crop((3 * w // 5, h // 3, 9 * w // 10, 2 * h // 3)).getextrema()
        return left == right and all(low == high for low, high in left)


def scene_frames(specs):
    """Follow stage references for artwork explicitly requested as a cinematic frame."""
    from assets import _is_full_bleed_asset_name

    scenes = {s["name"] for s in specs if _is_full_bleed_asset_name(s["name"])}
    frames = {s["name"]: s["from_image"] for s in specs if s.get("from_image")
              and re.match(r"(?:cinematic|cutscene)\s+(?:[\w-]+\s+){0,3}frame\b", s["prompt"], re.I)
              and not re.search(r"\b(?:cutout|isolated|transparent background)\b", s["prompt"], re.I)}
    while additions := {name for name, parent in frames.items()
                        if parent in scenes or _is_full_bleed_asset_name(parent)} - scenes:
        scenes.update(additions)
    return scenes


def drawing_prompt(spec, parent="", *, white):
    """Give the renderer one subject and one background instruction."""
    kind = spec["_p800_art"]
    prompt = spec["prompt"].strip(" ,.")
    if view := spec.get("view"):
        prompt = f"{view.rstrip('.')}. {prompt}"
    if kind == "scene":
        return prompt
    if kind == "tile":
        return f"{prompt}, opaque edge to edge"

    # Remove only explicit backdrop directions. A transparent visor, for
    # example, is part of the subject and should survive.
    parts = []
    seen = {"no background", "no grid", "no checkerboard", "isolated"}
    for text in (prompt, parent):
        text = re.sub(r"\b(?:(?:on|with) (?:a )?)?(?:(?:solid|pure|plain) )*(?:white|transparent) (?:background|backdrop)\b",
                      "", text, flags=re.I)
        for clause in text.split(","):
            clause = clause.strip(" ,.")
            if clause and clause.casefold() not in seen:
                parts.append(clause)
                seen.add(clause.casefold())
    matte = "solid pure white background" if white else "transparent background"
    framing = "alone, wide margins" if spec.get("_p800_retry_art") else "isolated"
    return ", ".join([*parts, framing, matte])


def remove_outer_matte(original, keyed):
    """Keep enclosed details that happen to match the background color."""
    # A padded border connects every edge, including either side of a sprite
    # touching the frame. Only the outside component gets zero alpha.
    outside = Image.new("L", (original.width + 2, original.height + 2), 0)
    outside.paste(keyed.getchannel("A").point(lambda x: 255 if x else 0), (1, 1))
    ImageDraw.floodfill(outside, (0, 0), 128)
    mask = outside.crop((1, 1, original.width + 1, original.height + 1))
    original.putalpha(ImageChops.multiply(original.getchannel("A"), mask.point(lambda x: 0 if x == 128 else 255)))
    return original


def cutout(image):
    """Remove connected light matte rectangles, including ones inside transparent padding."""
    rgba = image.convert("RGBA")
    r, g, b, a = rgba.split()
    light = ImageChops.lighter(ImageChops.lighter(r, g), b)
    dark = ImageChops.darker(ImageChops.darker(r, g), b)
    neutral = ImageChops.subtract(light, dark).point(lambda value: 255 if value <= 28 else 0)
    bright = ImageChops.multiply(neutral, dark.point(lambda value: 255 if value >= 180 else 0))
    bright = ImageChops.multiply(bright, a.point(lambda value: 255 if value >= 16 else 0))
    if bright.getbbox() is None:
        return rgba
    # A drawn white backdrop has long horizontal AND vertical edges. A few
    # white highlights, or a white figure on an otherwise clear sheet, can stay.
    cols, rows = bright.getprojection()
    x0, y0, x1, y1 = bright.getbbox()
    w, h = x1 - x0, y1 - y0
    edges = bright.load()
    ys = [y for y in range(y0, y1) if rows[y] and
          sum(bool(edges[x, y]) for x in range(x0, x1)) >= w * .40]
    xs = [x for x in range(x0, x1) if cols[x] and
          sum(bool(edges[x, y]) for y in range(y0, y1)) >= h * .24]
    if not xs or not ys:
        return rgba
    left, right, top, bottom = xs[0], xs[-1], ys[0], ys[-1]
    if right-left < rgba.width * .35 or bottom-top < rgba.height * .35:
        return rgba
    # Require at least two square corners of the inferred light backplate.
    corners = [(x, y) for x in (left, right) for y in (top, bottom)]
    def corner_has_matte(x, y):
        return bright.crop((x-2, y-2, x+3, y+3)).histogram()[255] >= 5

    if sum(corner_has_matte(x, y) for x, y in corners) < 2:
        return rgba
    # Let the flood cross grayscale anti-aliasing at the outer rim only.
    rim = Image.new("L", rgba.size)
    draw = ImageDraw.Draw(rim)
    draw.rectangle((left-2, top-2, right+2, bottom+2), outline=255, width=4)
    mask = ImageChops.lighter(bright, ImageChops.multiply(rim, neutral))
    pixels = mask.load()
    for xx, yy in corners:
        for y in range(max(0, yy-2), min(rgba.height, yy+3)):
            for x in range(max(0, xx-2), min(rgba.width, xx+3)):
                if pixels[x, y] == 255:
                    ImageDraw.floodfill(mask, (x, y), 128)
    matte = mask.point(lambda value: 255 if value == 128 else 0)
    alpha = ImageChops.subtract(a, matte)
    if alpha.point(lambda v: 255 if v >= 16 else 0).getbbox() is None:
        return rgba
    rgba.putalpha(alpha)
    return rgba


def prepare_pose(path, *, background=False):
    """Validate board alpha and replace only the pose file, never its cache hardlink."""
    if background:
        return
    path = Path(path)
    with Image.open(path) as image:
        original = image.convert("RGBA")
        clean = cutout(original)
    alpha = clean.getchannel("A")
    if not alpha.point(lambda value: 255 if value >= 16 else 0).getbbox():
        raise ValueError("The sprite is entirely transparent.")
    w, h = clean.size
    borders = [(0, 0, w, 1), (0, h-1, w, h), (0, 0, 1, h), (w-1, 0, w, h)]
    # A single clear corner pixel is not a cutout. Require some margin
    # of clear edge on at least one side, allowing poses cropped at the feet.
    if max(sum(alpha.crop(box).histogram()[:16]) for box in borders) < max(1, min(w, h) // 4):
        raise ValueError("The sprite has an opaque backdrop. Leave clear space around the silhouette.")
    if original.getchannel("A").tobytes() != alpha.tobytes():
        with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as tmp:
            clean.save(tmp, format="PNG")
        os.replace(tmp.name, path)

def check_poses(poses, errors, *, opaque_surfaces=()):
    """Return the sprites that can be packed and describe each rejected pose."""
    valid = {}
    for name, path in poses.items():
        try:
            prepare_pose(path, background=name.startswith("bg_") or name in opaque_surfaces)
            valid[name] = path
        except (OSError, ValueError) as error:
            errors[name] = str(error)
    return valid


def _possible_backdrop(cell):
    """Look for parallel sides on a detailed block above a narrower cutout."""
    from collections import Counter

    mask = cell.getchannel("A").point(lambda a: 255 if a >= 16 else 0)
    bounds = mask.getbbox()
    if not bounds:
        return False
    mask = mask.crop(bounds)
    w, h = mask.size
    if min(w, h) < 32 or mask.histogram()[255] > .95 * w * h:
        return False
    # Ignore simple geometric sprites. Inspect just the top half, where a
    # scenery panel often remains even after the surrounding matte is removed.
    top = cell.crop(bounds).crop((0, 0, w, h // 2))
    if top.getcolors(32) is not None:
        return False
    edges = Counter()
    for y in range(h // 2):
        row = mask.crop((0, y, w, y + 1))
        if row.histogram()[255] >= .70 * w:
            edges[row.getbbox()[::2]] += 1
    return max(edges.values(), default=0) >= .20 * h


def _possible_pose_grid(cell):
    """A regular grid of cutouts can make one animation frame flash a whole sheet."""
    from itertools import groupby
    mask = cell.getchannel("A").point(lambda a: 255 if a >= 55 else 0)
    bounds = mask.getbbox()
    if not bounds or min(mask.size) < 24:
        return False
    mask = mask.crop(bounds)
    for axis in (mask, mask.transpose(Image.Transpose.TRANSPOSE)):
        pixels = iter(axis.tobytes())
        counts = [sum(row) for row in zip(*[pixels] * axis.width)]
        threshold = max(counts) / 4
        bands = [len(list(group)) for visible, group in groupby(counts, lambda n: n > threshold) if visible]
        if not (3 <= len(bands) <= 8 and min(bands) >= 2 and max(bands) <= 2 * min(bands)):
            return False
    return True


def backdrop_warnings(layout, directory, *, opaque_surfaces=()):
    """Flag repeated suspicious poses for visual review. Never rewrite art."""
    for sheet in layout:
        names = sheet["names"]
        if len(names) < 2 or all(name.startswith("bg_") for name in names):
            continue
        w, h = sheet["cell_w"], sheet["cell_h"]
        with Image.open(directory / sheet["file"]) as image:
            rgba = image.convert("RGBA")
            suspect = []
            for i, name in enumerate(names):
                if name.startswith("bg_") or name in opaque_surfaces:
                    continue
                cell = rgba.crop((i*w, 0, (i+1)*w, h))
                if _possible_backdrop(cell):
                    suspect.append(name)
                if _possible_pose_grid(cell):
                    yield f"Visual check: {name} may show a grid of small copies in one animation frame."
        if len(suspect) >= 2:
            yield ("Visual check: look for a rectangle of scenery moving with these sprites: "
                   + ", ".join(suspect) + ".")
