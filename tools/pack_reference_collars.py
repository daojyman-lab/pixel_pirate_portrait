"""Register the two open collars to their reference necks, keeping all skin on the body layer."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from pack_wardrobe import pack_sheet_image


def build(root):
    result = {}
    for key, stem, outfit, src_top, top, scale, neck, shoulder in (
        ("zoro", "9f83", "68bcf110b42d", 105, 87, .55, 17, 65),
        ("smoker", "07_smoker", "71d6ed8f20e6", 71, 74, .54, 20, 72),
    ):
        path, = (root / "클린시트" / "몸").glob(f"*{stem}*_몸.png")
        src = np.array(Image.open(path).convert("RGBA"))
        # Both opening edges are continuous here. Include their one-pixel ink
        # seam and discard the skin and clavicle ink lying between the lapels.
        r, g, b = src[:, :, :3].astype(int).transpose(2, 0, 1)
        fabric = (g > r + 2) & (g > b + 2) & (src[:, :, 3] >= 64)
        for y in range(src.shape[0]):
            left = np.flatnonzero(fabric[y, :128])
            right = np.flatnonzero(fabric[y, 128:])
            if left.size:
                src[y, left[-1] + 3:128] = 0
            else:
                src[y, :128] = 0
            if right.size:
                src[y, 128:128 + max(0, right[0] - 2)] = 0
            else:
                src[y, 128:] = 0
        # The source is a cropped bust. Keep the opening proportional to the
        # neck and carry the painted outer shoulder past the camera boundary.
        xs = np.arange(128) - 63.5
        # The painted opening is centred at 130.5, slightly right of the
        # sheet centre. Register it to the neck, independently of the fur.
        sx = np.rint(130.5 + np.sign(xs) * np.interp(abs(xs), [0, neck, shoulder], [0, 44, 91])).astype(int)
        sy = np.rint(src_top + (np.arange(128) - top) / scale).astype(int)
        bottom = np.flatnonzero(src[:, :, 3].max(axis=1))[-1]
        image = Image.fromarray(src[np.clip(sy, 0, bottom)[:, None], sx[None, :]])
        result["reference_face_" + key] = dict(outfit="clean_cloth_" + outfit, art=pack_sheet_image(image))
    return result


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(build(Path(sys.argv[1])), separators=(",", ":")), "utf8")
