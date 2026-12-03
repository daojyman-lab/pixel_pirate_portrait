"""Embed the numbered male/female face sheets. Usage: python pack_faces.py SOURCE_DIR"""

import base64
import json
import re
import sys
from bisect import bisect_right
from pathlib import Path
from statistics import median

from pack_wardrobe import native_image, runs


# Keep preset and saved-part IDs for their closest replacement. The second
# column links new designs to the editor's existing body and accessory fits.
CATALOG = {
    "남자": ("male", [
        ("luffy", "luffy"), ("zoro", "zoro"), ("sanji", "sanji"), ("wb", "wb"),
        ("kuma", "kuma"), ("m_triangle", "chubby"), ("doffy", "doffy"), ("m_diamond", "doffy"),
        ("chubby", "chubby"), ("m_long", "sanji"), ("gaunt", "gaunt"), ("franky", "franky"),
        ("m_circle", "luffy"), ("m_horizontal", "chubby"), ("m_bell", "wb"),
        ("m_shield", "zoro"), ("m_hexagon", "doffy"), ("m_capsule", "sanji"),
    ]),
    "여자": ("female", [
        ("f_oval", "f_oval"), ("f_heart", "f_heart"), ("f_round", "f_round"),
        ("f_slim", "f_slim"), ("f_diamond", "f_cat"), ("f_petite", "f_petite"),
        ("f_angular", "f_oval"), ("f_pear", "chubby"), ("f_vjaw", "f_slim"),
        ("f_rectangle", "f_oval"), ("f_chubby", "chubby"), ("f_cat", "f_cat"),
        ("f_circle", "f_round"), ("f_horizontal", "chubby"), ("f_bell", "chubby"),
        ("f_shield", "f_oval"), ("f_hexagon", "f_cat"), ("f_capsule", "f_slim"),
    ]),
}


def rebuild(root, html):
    rows = []
    for folder, (gender, entries) in CATALOG.items():
        files = sorted((root / folder).glob("*.png"))
        if [p.stem.split("_", 1)[0] for p in files] != [f"{i:02}" for i in range(1, len(entries) + 1)]:
            raise ValueError(f"Unexpected face sheet numbering in {folder}")
        for path, (part_id, profile) in zip(files, entries):
            image = native_image(path)
            values = [lum if a >= 128 else None for lum, a in
                      zip(image.convert("L").getdata(), image.getchannel("A").getdata())]
            center = median(value for value in values if value is not None)
            stops = [center + delta for delta in (-38, -24, -14, -6, 9)]
            roles = (0 if lum is None else 2 + bisect_right(stops, lum) for lum in values)
            record = dict(name=path.stem.split("_", 1)[1], gender=gender, profile=profile,
                          art=base64.b64encode(runs(roles, 1)).decode("ascii"))
            rows.append(f"      {part_id}: " + json.dumps(record, ensure_ascii=False))
    block = "const FACE_SHEETS = {\n" + ",\n".join(rows) + "\n    };"
    html, count = re.subn(r"const FACE_SHEETS = \{.*?\};", lambda _: block, html, flags=re.S)
    if count != 1:
        raise ValueError("Missing face sheet catalog")
    return html


if __name__ == "__main__":
    index = Path(__file__).resolve().parents[1] / "index.html"
    original = index.read_bytes()
    newline = "\r\n" if b"\r\n" in original else "\n"
    updated = rebuild(Path(sys.argv[1]), original.decode("utf-8").replace("\r\n", "\n"))
    index.write_bytes(updated.replace("\n", newline).encode("utf-8"))
