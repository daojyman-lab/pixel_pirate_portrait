"""Build editable eye, nose and mouth records from the clean sheets and registered role masks.

Usage: python pack_features.py PORTRAIT_DIRECTORY OUTPUT_JSON
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


SIZE = 128
EYE_LINE = 55  # Original Franky portrait, independent of shoulder width.
CATEGORIES = {"eyes": "눈", "nose": "코", "mouth": "입"}
# Source name prefixes identify the portraits even if another source is added.
NAMES = {
    "06ce0802": "검붉은 해적", "07_smoker": "스모커", "08_tashigi": "타시기",
    "09_monkey_d_garp": "가프", "10_tsuru": "츠루", "120dba40": "에넬", "281296b1": "징베",
    "792f278a": "나미", "9ef4e879": "에이스", "9f83e1a2": "조로",
    "01_02_04": "산지", "01_02_18": "루피", "05_43_46": "보니", "05_43_59": "베지",
    "05_44_11": "호킨스", "05_44_19": "아푸", "05_44_26": "흰 투구 해적",
    "05_44_34": "캐럿", "05_44_40": "페로스페로", "03_55_41": "레이주",
    "03_56_30-3": "푸른 머리 공주", "03_56_48-5": "시라호시", "03_56_53-6": "히요리",
    "04_02_28": "로", "04_02_41": "프랑키", "04_02_48": "빅 맘", "04_02_53": "레일리",
    "04_03_03": "야마토", "04_03_13": "사보", "04_03_19": "카이도",
    "e101089a": "미호크", "ffaecbce": "우솝", "광기 어린 광대": "버기",
    "광기 어린 붉은": "키드", "광기 어린 초록": "바르톨로메오", "광기 어린 해적": "검은수염",
    "광기의 미소": "모리아", "니코 로빈": "로빈", "도플라밍고": "도플라밍고", "록스": "록스",
    "베이비 5": "베이비 5", "보아 핸콕": "핸콕", "비비": "비비", "샹크스": "샹크스",
    "엑스 드레이크": "드레이크", "우루지": "우루지", "원피스 키자루": "키자루",
    "크로커다일": "크로커다일", "페로나": "페로나", "픽셀 아트 아롱": "아론",
    "화려한 이반코프": "이반코프", "흰수염": "흰수염",
}
SKIN = {
    (255, 0, 255): "@skin/base", (0, 255, 255): "@skin/light",
    (0, 0, 255): "@skin/shade", (128, 0, 255): "@skin/deep",
    (0, 255, 0): "@skin/shadow",
}

# Fit the eye openings and the distance between them independently in the
# 128px portrait. The source sheets have already been cropped and recentered.
# Values are (visible eye width, pupil-to-pupil distance, eye-line height).
# Measurements use the original portrait's face edges at pupil height and
# the 52px standard face; spacing precedes the editor's default 1px inset.
REFERENCE_EYES = {
    "검붉은 해적": (16, 28, 60), "타시기": (17, 32, 58),
    "가프": (12, 26, 58), "츠루": (13, 28, 59), "에넬": (18, 29, 58),
    "징베": (12, 25, 58), "에이스": (18, 32, 59),
    "산지": (17, 30, 58), "루피": (17, 30, 58),
    "보니": (15, 30, 60), "베지": (13, 24, 60), "호킨스": (13, 27, 57),
    "아푸": (15, 25, 57), "흰 투구 해적": (15, 28, 58), "캐럿": (15, 32, 60),
    "페로스페로": (13, 27, 58), "레이주": (15, 28, 58), "푸른 머리 공주": (13, 29, 57),
    "시라호시": (12, 31, 58), "히요리": (14, 29, 57), "로": (17, 30, 56),
    "빅 맘": (11, 23, 58), "레일리": (13, 28, 58),
    "야마토": (11, 28, 60), "사보": (12, 28, 56), "카이도": (13, 23, 58),
    "미호크": (16, 30, 56), "우솝": (16, 29, 57), "버기": (12, 26, 58),
    "키드": (14, 27, 60), "바르톨로메오": (14, 28, 60), "검은수염": (11, 26, 58),
    "모리아": (14, 22, 58), "로빈": (15, 32, 56), "도플라밍고": (12, 30, 58),
    "록스": (12, 28, 58), "베이비 5": (14, 29, 57), "핸콕": (12, 29, 58),
    "비비": (12, 28, EYE_LINE - 5), "샹크스": (13, 29, 60), "드레이크": (14, 30, 56),
    "우루지": (10, 24, 58), "키자루": (14, 26, 57), "크로커다일": (16, 29, 60),
    "페로나": (12, 28, 60), "아론": (12, 26, 58), "이반코프": (12, 25, 58),
    "흰수염": (11, 27, 58),
}

# Native boxes for the original clean sheets, measured from the neck and
# eye line. The lip centre in Smoker's sheet lies 116px into the 171px
# crop. His smoke and cigars travel with the lips, never the opposite way.
REFERENCE_BOXES = {
    #             eyes                nose              mouth
    "조로": ((43, 40, 42, 15), (62, 56, 4, 14), (54, 73, 20, 6)),
    "스모커": ((42, 41, 44, 13), (60, 55, 7, 12), (29, 60, 51, 27)),
    "프랑키": ((45, 41, 38, 15), (58, 54, 12, 12), (45, 62, 38, 34)),
    "나미": ((42, 35, 44, 23), (61, 56, 6, 12), (54, 70, 20, 11)),
}
FACE_INK = "@faceInk/line"


def eye_transform(source, roles, pupil, bbox, name):
    if name in REFERENCE_BOXES:
        x, y, w, h = REFERENCE_BOXES[name][0]
        return (w, h), np.arange(w) + x, y, None
    return reference_eye_fit(source, roles, pupil, bbox, name)


def reference_eye_fit(source, roles, pupil, bbox, name):
    left, top, right, bottom = bbox
    w, h = right - left, bottom - top
    eye_width, separation, eye_y = REFERENCE_EYES[name]
    opening = pupil | ((roles[:, :, :3] == 255).all(axis=2) & (source[:, :, 3] > 0))
    mid = source.shape[1] // 2
    widths, centers, guides = [], {}, [None, None]
    for side, (lo, hi) in enumerate(((0, mid), (mid, source.shape[1]))):
        ys, xs = np.where(pupil[:, lo:hi])
        if not len(xs):
            continue
        rows, cols = np.where(opening[:, lo:hi])
        ow, oh = int(np.ptp(cols)) + 1, int(np.ptp(rows)) + 1
        widths.append(ow)
        centers[side] = xs.mean() + lo + .5
        # Store fractions so the iris tracks the opening when the part is resized.
        guides[side] = [round(float(v), 3) for v in (
            (xs.mean() - cols.min() + .5) / ow, (ys.mean() - rows.min() + .5) / oh,
            (int(np.ptp(xs)) + 1) / ow,
        )]
    if len(centers) == 1:
        # Some source sheets contain a closed lid opposite the open eye.
        # Use its reflected anchor to place the original strokes on that side.
        visible = next(iter(centers))
        centers[1 - visible] = source.shape[1] - centers[visible]
    scale = eye_width / max(widths)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    col = np.arange(width)
    source_x = left + (col + .5) * w / width
    dest = np.full(width, -1, dtype=int)
    for side, cx in centers.items():
        mask = (source_x >= mid) == bool(side)
        target = SIZE / 2 + (side - .5) * separation
        dest[mask] = col[mask] + round(target - (cx - left) * width / w)
    ys = np.where(pupil)[0]
    cy = (ys.min() + ys.max() + 1) / 2
    return (width, height), dest, round(eye_y - (cy - top) * height / h), guides


def load(root, folder, category, stem):
    path = root / folder / category / f"{stem}_{category}.png"
    with Image.open(path) as image:
        return np.array(image.convert("RGBA"))


def fit(cat, name, bbox, pupil, size):
    left, top, right, bottom = bbox
    w, h = right - left, bottom - top
    cx, cy = (left + right) / 2, (top + bottom) / 2
    tx, ty = 64, 85
    if name == "비비" and cat == "nose":
        return (5, 15), (61, 49)
    if name == "비비" and cat == "mouth":
        return (20, 8), (54, 73)
    if cat == "eyes":
        yy, xx = np.where(pupil)
        mid = size[0] / 2
        sides = [xx[xx < mid], xx[xx >= mid]]
        if all(len(side) for side in sides):
            centers = [side.mean() + .5 for side in sides]
            scale = min(54 / w, 30 / (centers[1] - centers[0]))
            cx = sum(centers) / 2
        else:
            # Preserve the closed or missing eye on its source side.
            scale = .32 * 256 / size[0]
            cx = mid
        cy = (yy.min() + yy.max() + 1) / 2
        ty = 59
    elif cat == "nose":
        scale = min(.29 * 256 / size[0], 18 / w, 19 / h)
        cy, ty = bottom, 75
    else:
        scale = min(max(.28 * 256 / size[0], 17 / w), 38 / w, 22 / h)
        # Lip-line registration when smoke or a cigar extends beyond one side.
        anchors = {"베지": (.31, .78),
                   "크로커다일": (.28, .80), "산지": (.40, .42)}
        if name in anchors:
            fx, fy = anchors[name]
            cx, cy = left + w * fx, top + h * fy
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    return (width, height), (round(tx - (cx - left) * width / w),
                             round(ty - (cy - top) * height / h))


def registered_iris(root, stem, name):
    """Sample iris ink and catchlights with the same transform as the lids."""
    eye = load(root, "클린시트", "눈", stem)
    roles = load(root, "역할색_파츠", "눈", stem)
    mask = load(root, "역할색_파츠", "눈동자", stem)
    box = Image.fromarray(eye[:, :, 3]).getbbox()
    shape, columns, top, _ = eye_transform(eye, roles, mask[:, :, 3] > 0, box, name)
    def sample(channel):
        return np.asarray(Image.fromarray(channel).crop(box).resize(shape, Image.Resampling.BOX))
    coverage = sample(mask[:, :, 3])
    shine = sample(np.minimum(mask[:, :, 1], mask[:, :, 3]))
    ink = sample(eye[:, :, 0])
    iris = [None] * SIZE**2
    for y, x in zip(*np.where(coverage >= 110)):
        iris[(top + y) * SIZE + columns[x]] = "#FFFFFF" if shine[y, x] >= 65 else (
            "#524D5A" if ink[y, x] > 60 else "#14101B")
    return iris


def parts_grid(root, cat, stem, name):
    category = CATEGORIES[cat]
    source = load(root, "클린시트", category, stem)
    roles = load(root, "역할색_파츠", category, stem)
    if source.shape != roles.shape:
        raise ValueError(f"Role map registration mismatch: {stem} {category}")
    pupil = None
    if cat == "eyes":
        pupil = load(root, "역할색_파츠", "눈동자", stem)[:, :, 3] > 0
        if pupil.shape != source.shape[:2] or not pupil.any():
            raise ValueError(f"Missing registered pupil: {stem}")
    height, width = source.shape[:2]
    bbox = Image.fromarray(source[:, :, 3]).getbbox()
    pupil_guides = None
    if cat != "eyes" and name in REFERENCE_BOXES:
        x, y, w, h = REFERENCE_BOXES[name][1 if cat == "nose" else 2]
        shape, columns = (w, h), np.arange(w) + x
    elif cat == "eyes" and (name in REFERENCE_EYES or name in REFERENCE_BOXES):
        shape, columns, y, pupil_guides = eye_transform(source, roles, pupil, bbox, name)
        if name in {"우솝", "루피", "레이주"}:
            pupil_guides = None  # Existing fitted irises for these three reference portraits.
    else:
        shape, (x, y) = fit(cat, name, bbox, pupil, (width, height))
        columns = np.arange(shape[0]) + x
    l, t, r, b = bbox
    rgb = source[t:b, l:r, :3].astype(np.int16)
    role_rgb = roles[t:b, l:r, :3]
    alpha = source[t:b, l:r, 3].astype(np.float32) / 255
    red, green, blue = rgb.transpose(2, 0, 1)
    ink = rgb.max(axis=2) <= 65
    # Keep thin strokes even in sheets whose ink is only 50% opaque.
    layers = {"#000000": ink}
    if cat == "eyes":
        sclera = (role_rgb == 255).all(axis=2) | pupil[t:b, l:r]
        layers["#000000"] = ink & ~sclera
        shaded = sclera & ~pupil[t:b, l:r] & (rgb.min(axis=2) < 215)
        layers["@eye/sclera"] = sclera & ~shaded
        layers["@eye/scleraShade"] = shaded
    # Only recolor skin. Teeth, lips, makeup, animal fur, metal, smoke and
    # the clown nose keep their source colors even on shade-coded sheets.
    skin = (red > green + 10) & (green > blue + 7) & (green >= red * .51) & (blue >= 30)
    if cat == "nose" and name in {"버기", "캐럿", "흰 투구 해적", "프랑키", "징베", "아론", "모리아"}:
        skin[:] = False
    if cat == "mouth" and name in {"스모커", "산지", "베지", "크로커다일", "흰 투구 해적"}:
        skin[:] = False
    if cat != "eyes":
        for color, token in SKIN.items():
            layers[token] = skin & ~ink & (role_rgb == color).all(axis=2)
    if name in REFERENCE_BOXES and cat == "mouth":
        # Vote once for the tooth enamel instead of splitting the white
        # region across many nearly identical antialiasing shades.
        layers["#FFFFFF"] = (rgb.min(axis=2) >= 212) & (alpha > 0)
    remaining = ~np.logical_or.reduce(list(layers.values())) & (alpha > 0)
    if remaining.any():
        # A small palette prevents JPEG-like color variation in the source
        # paintings from becoming a separate paint swatch for every pixel.
        samples = rgb[remaining].astype(np.uint8).reshape(1, -1, 3)
        indexed = Image.fromarray(samples).quantize(18, dither=Image.Dither.NONE)
        palette = indexed.getpalette()
        idx = np.array(indexed).ravel()
        for ci in np.unique(idx):
            rr, gg, bb = palette[int(ci) * 3:int(ci) * 3 + 3]
            token = f"#{rr:02X}{gg:02X}{bb:02X}"
            mask = np.zeros(alpha.shape, dtype=bool)
            mask[remaining] = idx == ci
            layers[token] = mask | layers.get(token, False)

    def box(a):
        return np.asarray(Image.fromarray(a.astype(np.float32)).resize(shape, Image.Resampling.BOX))

    coverage = box(alpha)
    tokens = list(layers)
    scores = np.stack([box(alpha * layers[token]) for token in tokens])
    # Give the thin black contour enough weight against a solid fill. The
    # alpha cutoff removes isolated edge tint without erasing line-only noses.
    scores[tokens.index("#000000")] *= 1.22
    if name in REFERENCE_BOXES and cat == "mouth":
        scores[tokens.index("#000000")] *= 1.35
    best = scores.argmax(axis=0)
    # At the edge of an opaque fill, a source stroke is often narrower than
    # one destination pixel. Keep the sampled contour without expanding it
    # into transparent cells or darkening a boundary with no source ink.
    ink_index = tokens.index("#000000")
    edge_ink = (coverage < .92) & (scores[ink_index] > .12) & (scores[ink_index] > coverage * .26)
    best[edge_ink] = ink_index
    grid = [None] * (SIZE * SIZE)
    for row, col in zip(*np.where(coverage > .095)):
        gy, gx = y + int(row), int(columns[col])
        if not (0 <= gx < SIZE and 0 <= gy < SIZE):
            raise ValueError(f"Part clipped: {stem} {category}")
        grid[gy * SIZE + gx] = tokens[best[row, col]]
    if cat == "eyes" and name == "레이주":
        # The reference fringe hides her left eye. Mirror the visible eye,
        # lashes and brow line, keeping the spiral on its original side.
        brow_line = y + round(shape[1] / 3)
        for gy in range(brow_line, y + shape[1]):
            start = gy * SIZE
            grid[start:start + SIZE // 2] = grid[start + SIZE // 2:start + SIZE][::-1]
    if name in REFERENCE_BOXES or name == "비비":
        grid = [FACE_INK if value == "#000000" else value for value in grid]
    if name in REFERENCE_BOXES and cat != "eyes":
        # Register to the editor's 84% default transform, retaining the
        # imported strokes in the full-resolution editable grid.
        pivot, dy = (68.5, 4) if cat == "nose" else (86.5, -3)
        xs = [round((x - 63.5) * .84 + 63.5) for x in range(SIZE)]
        ys = [round((y - pivot) * .84 + pivot + dy) for y in range(SIZE)]
        grid = [grid[y * SIZE + x] for y in ys for x in xs]
    if not any(grid) or cat == "eyes" and "@eye/sclera" not in grid:
        raise ValueError(f"Part lost in resampling: {stem} {category}")
    return grid, pupil_guides


def encode(grid):
    palette, indices, runs = [], {}, []
    for pos, token in enumerate(grid):
        if token is None:
            continue
        if token not in indices:
            indices[token] = len(palette)
            palette.append(token)
        ci = indices[token]
        if runs and runs[-1][1] == ci and runs[-1][0] + runs[-1][2] == pos:
            runs[-1][2] += 1
        else:
            runs.append([pos, ci, 1])
    return {"palette": palette, "runs": runs}


def build(root):
    added = {category: [] for category in CATEGORIES}
    stems = sorted(p.stem.removesuffix("_눈") for p in (root / "클린시트" / "눈").glob("*.png"))
    if not stems:
        raise ValueError("No clean eye sheets found")
    for category in CATEGORIES.values():
        files = {p.stem.removesuffix("_" + category) for p in (root / "클린시트" / category).glob("*.png")}
        if files != set(stems):
            raise ValueError(f"Unmatched input sheets: {category}")
    for stem in stems:
        name = next((v for key, v in NAMES.items() if key in stem), stem)
        suffix = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:12]
        for cat, label in CATEGORIES.items():
            grid, pupil_guides = parts_grid(root, cat, stem, name)
            iris = None
            if cat == "eyes" and (name in REFERENCE_BOXES or name == "비비"):
                iris, pupil_guides = registered_iris(root, stem, name), None
            record = {"id": f"clean_{cat}_{suffix}", "name": f"{name} {label}", "rle": encode(grid)}
            if cat == "eyes":
                record["pupilMask"] = True
                if iris is not None:
                    record["referencePupil"] = encode(iris)
            if pupil_guides:
                record["referencePupils"] = pupil_guides
            added[cat].append(record)
    return {"added": added, "overrides": {}}


if __name__ == "__main__":
    output = build(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
