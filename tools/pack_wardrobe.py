"""Rebuild the embedded wardrobe from 몸_의상_레이어. Usage: python pack_wardrobe.py SOURCE_DIR"""

import base64
import json
import re
import sys
from bisect import bisect_right
from itertools import groupby
from pathlib import Path
from statistics import median

from PIL import Image


SIZE = 128
# All sheets share one 1254px square artboard. Place the neck under the head
# with the same integer translation for every layer, then crop at the portrait hem.
NECK_OFFSET_Y = 14
BUILDS = {
    "maleStandard": "남자_기본형", "maleLarge": "남자_대형", "maleRound": "남자_뚱뚱형",
    "maleSlim": "남자_마른형", "maleAthletic": "남자_잔근육형",
    "femaleStandard": "여자_기본형", "femaleLarge": "여자_대형", "femaleSlim": "여자_마른형",
}
REPLACEMENTS = {"clean_cloth_feeccd4ef86d": "tailored_moria", "clean_cloth_de661b16a7df": "tailored_arlong"}


def native_image(path):
    with Image.open(path) as original:
        if original.size != (1254, 1254):
            raise ValueError(f"Unexpected artboard in {path}: {original.size}")
        layer = original.convert("RGBA").resize((SIZE, SIZE), Image.Resampling.BOX)
    canvas = Image.new("RGBA", (SIZE, SIZE))
    canvas.paste(layer, (0, NECK_OFFSET_Y))
    return canvas


def runs(values, color_bytes):
    data = bytearray()
    for color, run in groupby(values):
        count = sum(1 for _ in run)
        while count:
            length = min(255, count)
            data.append(length)
            data.extend(color.to_bytes(color_bytes, "little"))
            count -= length
    return data


def pack_garment(path):
    return pack_sheet_image(native_image(path))


def pack_sheet_image(image, strokes=None):
    box = image.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
    if not box:
        raise ValueError("Empty sheet artwork")
    crop = image.crop(box)
    colors = (0 if a < 128 else 0x8000 | round(r*31/255) << 10 | round(g*31/255) << 5 | round(b*31/255)
              for r, g, b, a in crop.getdata())
    if strokes is not None:
        # Paint always carries bit 15. Word 1 marks a protected interior stroke.
        colors = (1 if ink and color else color for color, ink in zip(colors, strokes.crop(box).getdata()))
    data = bytes((*box[:2], *crop.size)) + runs(colors, 2)
    return base64.b64encode(data).decode("ascii")


def pack_body(path):
    image = native_image(path)
    mask = image.getchannel("A").point(lambda a: 255 if a >= 128 else 0)
    gray = list(image.convert("L").getdata())
    alpha = list(mask.getdata())
    base = median(lum for lum, a in zip(gray, alpha) if a)
    # Retain the painted creases and highlights as editable skin roles.
    stops = [base - 94, base - 50, base - 29, base - 16, base - 7, base + 7]
    roles = (1 + bisect_right(stops, lum) if a else 0 for lum, a in zip(gray, alpha))
    art = base64.b64encode(runs(roles, 1)).decode("ascii")
    rows = []
    for y in range(SIZE):
        span = mask.crop((0, y, SIZE, y + 1)).getbbox()
        if span:
            rows.append((y, span[2] - span[0]))
    neck = max(8, median(w for _, w in rows[1:5]))
    width = max(w for _, w in rows)
    join = next(y for y, w in rows if w >= neck + 4) - 1
    drop = max(4, next(y for y, w in rows if w >= width * .95) - join)
    fit = f"{{neckHalf: {neck/2:g}, torsoHalf: {width/2:g}, join: {join}, drop: {drop}, slope: 0.65}}"
    return fit, art


def rebuild(root, html):
    source = json.loads((root / "의상_52종.json").read_text(encoding="utf-8-sig"))
    filenames = {REPLACEMENTS.get(p["id"], p["id"]): p["name"] + ".png" for p in source["added"]["outfit"]}
    catalog = re.compile(r'^      (\w+): \{ name: ("[^"]+"), sheets: \{\n.*?\n      \} \}', re.M | re.S)
    if set(filenames) != {match[1] for match in catalog.finditer(html)}:
        raise ValueError("Source designs and embedded wardrobe do not match")

    def garment(match):
        filename = filenames[match[1]]
        sheets = [f'        {key}: "{pack_garment(root / "의상_새로제작" / folder / filename)}"'
                  for key, folder in BUILDS.items()]
        return f'      {match[1]}: {{ name: {match[2]}, sheets: {{\n' + ",\n".join(sheets) + "\n      } }"

    html = catalog.sub(garment, html)
    for key, folder in BUILDS.items():
        fit, art = pack_body(root / "체형_6종" / (folder + ".png"))
        pattern = rf"(      {key}: \{{\n        name: [^\n]+\n(?:        braTop: [^\n]+\n)?        fit: )\{{[^}}]+\}}(,\n        art: )'[^']+'"
        html, count = re.subn(pattern, lambda m: f"{m[1]}{fit}{m[2]}'{art}'", html)
        if count != 1:
            raise ValueError(f"Missing body: {key}")
    bras = [(key, pack_garment(root / "여자_속옷" / f"브라톱_{size}.png"))
            for key, size in [("standard", "기본형"), ("large", "대형"), ("slim", "마른형")]]
    block = ",\n".join(f'      {key}: "{art}"' for key, art in bras)
    html, count = re.subn(r'const BRA_TOP_ART = \{\n.*?\n    \};', "const BRA_TOP_ART = {\n" + block + "\n    };", html, flags=re.S)
    if count != 1:
        raise ValueError("Missing underlayer catalog")
    return html


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "index.html"
    original = target.read_bytes()
    newline = "\r\n" if b"\r\n" in original else "\n"
    updated = rebuild(Path(sys.argv[1]), original.decode("utf-8").replace("\r\n", "\n"))
    target.write_bytes(updated.replace("\n", newline).encode("utf-8"))
