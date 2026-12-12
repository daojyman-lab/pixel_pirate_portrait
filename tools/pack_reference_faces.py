"""Build editable reference faces. Usage: pack_reference_faces.py PORTRAIT_DIR OUTPUT_JSON"""

import json
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pack_features import EYE_LINE, NAMES, SKIN, encode


# The jaw paths follow the corresponding original portraits on a 250px square.
# Franky's original 43px temple width and pupil line set the framing.
# Keep the source aspect ratio per character. Shoulders come from the
# character's own body sheet and do not participate in head registration.
# The reconstructed portion behind Smoker's cigars follows his opposite jaw.
# Franky's pointed chin is his face silhouette, above the shadow on his neck.
FACES = {
    "zoro": {
        "name": "조로", "source": "9f83e1a2", "base": "luffy",
        "scale": .39, "anchor": (124.5, 119, EYE_LINE),
        "vault": [(19, 5), (20, 9), (23, 15), (27, 20), (33, 23), (40, 24)],
        "ear": (3, -10, 110),
        "jaw": [(64,100),(65,115),(68,133),(71,149),(74,162),
                (80,172),(93,183),(108,197),(113,202),(136,202),
                (141,197),(156,183),(169,172),(175,162),(178,149),
                (181,133),(184,115),(185,100)],
    },
    "smoker": {
        "name": "스모커", "source": "07_smoker", "base": "zoro",
        "scale": .345, "anchor": (129, 98, EYE_LINE),
        "vault": [(21, 4), (22, 9), (25, 15), (29, 20), (35, 23), (43, 24), (50, 24)],
        "ear": (3, -13, 112),
        "jaw": [(62,91),(62,99),(63,109),(66,120),(68,132),(69,145),
                (72,157),(78,167),(86,176),(95,185),(102,191),(110,196),
                (119,199),(130,200),(141,199),(149,196),(156,191),
                (162,185),(174,174),(183,165),(188,156),(190,145),
                (192,133),(194,122),(195,110),(196,100),(196,91)],
    },
    "vivi": {
        "name": "비비", "source": "비비", "base": "f_oval",
        "scale": .39, "anchor": (125, 126, EYE_LINE),
        "vault": [(15, 4), (16, 9), (19, 16), (24, 21), (31, 23), (39, 24)],
        "ear": (2, -6, 98),
        "jaw": [(64,117),(65,133),(67,147),(71,162),(78,175),(89,188),
                (102,199),(114,207),(122,211),(128,211),(136,207),(148,199),
                (161,188),(172,175),(179,162),(183,147),(185,133),(186,117)],
    },
    "nami": {
        "name": "나미", "source": "792f278a", "base": "f_oval",
        "scale": .39, "anchor": (125, 121, EYE_LINE),
        "vault": [(18, 4), (19, 8), (21, 13), (25, 18), (30, 21), (37, 24), (45, 24)],
        "ear": (-2, -6, 93),
        "jaw": [(66,116),(67,126),(69,136),(72,145),(75,154),(79,164),
                (85,172),(94,180),(105,186),(115,193),(121,197),
                (127,197),(134,193),(143,187),(154,180),(162,172),
                (168,164),(173,154),(176,145),(179,135),(181,124),(182,116)],
    },
    "franky": {
        "name": "프랑키", "source": "04_02_41", "base": "franky",
        "scale": .50, "anchor": (125, 113, EYE_LINE + 1),
        "vault": [(18, 5), (19, 10), (22, 15), (28, 20), (37, 23), (44, 23)],
        "ear": (0, -12, 106),
        "jaw": [(83,104),(82,116),(83,128),(84,139),(86,151),(88,162),
                (91,176),(94,188),(98,200),(102,211),(106,208),(111,202),
                (117,215),(120,212),(125,203),(133,215),(137,207),
                (140,202),(147,211),(151,200),(155,187),(159,172),
                (162,158),(164,145),(165,133),(166,122),(166,111),(165,104)],
    },
}


def shade_face(key, face):
    values = np.zeros(face.shape, dtype=np.uint8)
    values[face] = 1
    left = face.argmax(axis=1)
    right = face.shape[1] - 1 - face[:, ::-1].argmax(axis=1)
    bottom = face.shape[0] - 1 - face[::-1].argmax(axis=0)
    y, x = np.indices(face.shape)
    from_left, from_right, above_chin = x - left[:, None], right[:, None] - x, bottom[None, :] - y
    if key == "smoker":
        # Narrow planes along the jaw lead into the original heavier chin line.
        values[face & (y >= 58) & (y < 85) & (from_right < 3)] = 2
        values[face & (y >= 74) & (y < 87) & (from_left < 2)] = 2
        values[face & (y >= 84) & (above_chin <= 3)] = 2
    elif key == "zoro":
        values[face & (y >= 56) & (from_right < 3)] = 2
        values[face & (y >= 74) & (above_chin <= 2)] = 2
    elif key in {"nami", "vivi"}:
        # The reference has a mostly flat lower face and a fine turn at the edge.
        values[face & (y >= 60) & (y <= 78) & (from_right <= 2)] = 2
        values[face & (y >= 73) & (above_chin <= 1)] = 2
    else:
        # Plane under the blue sideburn and beside the open mouth. The points
        # of the chin stay bare skin inside their single-pixel outline.
        values[face & (y >= 64) & (y <= 97) & (from_right <= 3)] = 2
        values[face & (y >= 64) & (y <= 97) & (from_right <= 1)] = 3
        values[face & (y >= 79) & (y <= 91) & (from_left <= 1)] = 2

    # The ink belongs to the filled silhouette. Redrawing the same vertices
    # with ImageDraw.line can select a transparent neighbour on diagonal steps.
    padded = np.pad(face, 1)
    interior = padded[1:-1, :-2] & padded[1:-1, 2:] & padded[:-2, 1:-1] & padded[2:, 1:-1]
    values[face & ~interior] = 4
    if key == "smoker":
        values[face & (x >= 50) & (x <= 77) & (y >= 82) & (above_chin <= 1)] = 4
        values[face & (x >= 56) & (x <= 71) & (y >= 86) & (above_chin <= 2)] = 4
        # Short whiskers at the observed individual marks on the original chin.
        # Heights are measured from the native silhouette so they meet its ink.
        for col, height in [(54, 2), (56, 3), (59, 3), (62, 3), (64, 4),
                            (67, 3), (70, 3), (73, 3), (75, 2)]:
            col -= 1
            end = bottom[col]
            values[end-height:end+1, col] = 4
    elif key == "zoro":
        values[face & (y >= 85) & (above_chin <= 1)] = 4
    elif key == "nami":
        values[face & (x >= 60) & (x <= 68) & (y >= 81) & (above_chin <= 1)] = 4
    return values


def face_record(root, key, spec):
    category = "얼굴형"
    sheet, = (root / "클린시트" / category).glob(f"*{spec['source']}*_{category}.png")
    with Image.open(sheet) as image:
        clean = np.asarray(image.convert("RGBA"))
    with Image.open(root / "역할색_파츠" / category / sheet.name) as image:
        roles = np.asarray(image.convert("RGBA"))
    filled = clean[:, :, 3] >= 128
    if not np.array_equal(filled, roles[:, :, 3] >= 128) or not np.all(roles[:, :, :3][filled] == [255, 0, 255]):
        raise ValueError(f"Expected the registered flat base-skin role in {sheet}")

    ax, ay, eye_y = spec["anchor"]
    scale = spec["scale"]
    jaw = [(round(63.5 + (x - ax) * scale), round(eye_y + (y - ay) * scale))
           for x, y in spec["jaw"]]
    # The inferred vault is specified in native (row, half-width) pairs.
    # Carry the visible temples into the hair and close the skull at the
    # top. Each profile ends at its own measured jaw, even without hair.
    a, b = jaw[0], jaw[-1]
    center = (a[0] + b[0]) / 2
    vault = spec["vault"] + [(a[1], (b[0] - a[0] + 1) / 2)]
    rows, widths = zip(*vault)
    mask = Image.new("1", (128, 128))
    draw = ImageDraw.Draw(mask)
    for y in range(rows[0], a[1]):
        half = np.interp(y, rows, widths)
        left = int(np.floor(center - half + 1))
        draw.line((left, y, a[0] + b[0] - left, y), fill=1)
    draw.polygon(jaw, fill=1)
    face = np.asarray(mask)
    if key == "smoker":
        # The image-left jaw is occluded by cigars. Reflect only the clean
        # cheek and jaw contour around the neck axis, before adding detail.
        face = np.concatenate((face[:, :63:-1], face[:, 64:]), axis=1)
    values = shade_face(key, face)
    ink = [None, "@skin/base", "@skin/shade", "@skin/deep", "@faceInk/line"]
    grid = [ink[v] for v in values.flat]
    gap, y, size = spec["ear"]
    return {"id": "reference_face_" + key, "name": spec["name"], "baseFace": spec["base"],
            "skin": "oda", "earPlacement": {"gap": gap, "y": y, "angle": 0, "size": size, "order": "behind"},
            "rle": encode(grid)}


# Clean sheets are trimmed and individually centred, so place each layer
# from its own bounding box. These coordinates are in the editor's 128px grid.
# Each tuple gives x, y, width, height, in back-to-front order.
HAIR = {
    "zoro": ((30, 6, 68, 62), (24, 3, 80, 61)),
    "smoker": ((32, 5, 64, 62), (28, 3, 72, 62)),
    "franky": ((26, 3, 76, 83), (27, 36, 74, 64)),
    "vivi": ((29, 6, 70, 101), (28, 5, 72, 101)),
}
EARRINGS = {
    "zoro": ((86, 66, 9, 14),),
    "vivi": ((32, 68, 6, 11), (90, 68, 6, 11)),
}

# In the four reference heads, align the lower inside edge of each ear
# with the cheek. Scale both axes together and retain each side's own ink.
# Values are source scale, inner x of the left ear, and lobe bottom.
EAR_FITS = {
    "조로": (.255, 44, 69),
    "스모커": (.24, 44, 68),
    "프랑키": (.26, 41, 67),
    "비비": (.33, 39, 70),
}


def ear_records(root):
    records = []
    for sheet in sorted((root / "클린시트" / "귀").glob("*_귀.png")):
        stem = sheet.stem.removesuffix("_귀")
        name = next((value for prefix, value in NAMES.items() if prefix in stem), stem)
        with Image.open(sheet) as image:
            artwork = np.asarray(image.convert("RGBA"))
        with Image.open(root / "역할색_파츠" / "귀" / sheet.name) as image:
            roles = np.asarray(image.convert("RGBA"))
        if not np.array_equal(artwork[:, :, 3], roles[:, :, 3]):
            raise ValueError(f"Unregistered ear mask for {name}")
        scale, inner, bottom = EAR_FITS.get(name, (.25, 40, 71))
        grid = [None] * 128**2
        for side, half in enumerate(np.hsplit(roles, 2)):
            box = Image.fromarray(half[:, :, 3]).getbbox()
            if box is None:
                continue
            left, top, right, base = box
            tile = half[top:base, left:right]
            alpha = tile[:, :, 3]
            size = (max(1, round((right-left)*scale)), max(1, round((base-top)*scale)))
            def reduce(channel):
                return np.asarray(Image.fromarray(channel).resize(size, Image.Resampling.BOX), dtype=float)
            pigments = {(0, 0, 0): "@faceInk/line", **SKIN}
            colors = list(pigments.values())
            weights = np.stack([reduce(alpha * (tile[:, :, :3] == rgb).all(axis=2)) for rgb in pigments])
            weights[0] *= 1.7
            indices = weights.argmax(axis=0)
            coverage = reduce(alpha)
            opaque = coverage >= 80
            edge = np.pad(opaque, 1)
            border = opaque & ~(edge[:-2, 1:-1] & edge[2:, 1:-1] & edge[1:-1, :-2] & edge[1:-1, 2:])
            indices[border & (weights[0] > .18 * coverage)] = 0
            x = 127-inner if side else inner+1-size[0]
            y = bottom+1-size[1]
            for row, col in zip(*np.where(opaque)):
                grid[(y+row)*128+x+col] = colors[indices[row, col]]
        suffix = hashlib.sha256(stem.encode("utf8")).hexdigest()[:12]
        records.append({"id": "clean_ears_"+suffix, "name": name+" 귀", "rle": encode(grid)})
    return records


def sheet_pixels(root, key, category, boxes):
    stem = FACES[key]["source"]
    sheet, = (root / "클린시트" / category).glob(f"*{stem}*_{category}.png")
    with Image.open(sheet) as image:
        rgba = image.convert("RGBA")
    cropped = rgba.crop(rgba.getbbox())
    grid = [None] * 128**2
    for side, (x, y, w, h) in enumerate(boxes):
        part = cropped
        if len(boxes) == 2:
            mid = cropped.width // 2
            half = cropped.crop((mid if side else 0, 0, cropped.width if side else mid, cropped.height))
            part = half.crop(half.getbbox())
        pixels = np.asarray(part.resize((w, h), Image.Resampling.BOX))
        for row, col in zip(*np.where(pixels[:, :, 3] >= 96)):
            rgb = pixels[row, col, :3]
            color = "@faceInk/line" if rgb.max() < 76 else "#%02X%02X%02X" % tuple(rgb)
            grid[(y + row) * 128 + x + col] = color
    return grid


def build(root):
    added = {"face": [face_record(root, k, s) for k, s in FACES.items()], "hair": [], "earring": [],
             "ears": ear_records(root)}
    for key, (rear, front) in HAIR.items():
        back = sheet_pixels(root, key, "뒷머리", [rear])
        top = sheet_pixels(root, key, "앞머리", [front])
        if key == "franky":
            # The quiff shares a sheet with the hair behind the ears.
            # Keep the crown in front down to the top of the goggles.
            top[:40*128] = [f or b for f, b in zip(top[:40*128], back[:40*128])]
        added["hair"].append({
            "id": "reference_hair_" + key, "name": FACES[key]["name"] + " 원화",
            "rle": encode([f or b for f, b in zip(top, back)]),
            "layers": [{"name": "뒷머리", "visible": True, "depth": "back", "rle": encode(back)},
                       {"name": "앞머리", "visible": True, "depth": "front", "rle": encode(top)}],
        })
    for key, boxes in EARRINGS.items():
        added["earring"].append({"id": "reference_earring_" + key, "name": FACES[key]["name"] + " 귀걸이",
                                 "rle": encode(sheet_pixels(root, key, "장식", boxes))})
    return {"added": added, "overrides": {}}


if __name__ == "__main__":
    data = build(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), "utf8")
