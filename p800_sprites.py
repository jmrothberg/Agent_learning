"""Check the actual pixels of each P800 sprite before it enters a shared sheet."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageChops, ImageDraw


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
    if all(alpha.crop(box).getextrema()[0] >= 16 for box in borders):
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
