"""Embed the three independently drawn 128px hair fits. Usage: pack_hair.py SOURCE_DIR [ZIP]"""

import json
import re
import sys
import zipfile
from contextlib import nullcontext
from pathlib import Path

from PIL import Image, ImageChops

from pack_wardrobe import SIZE, pack_sheet_image


# Names follow the source contact sheet, including its unnamed UUID and timestamp slots.
NAMES = (
    "투톤 삐침머리|스모커|타시기|가프|츠루|리본 묶음|링컬 올림머리|바깥뻗침 단발|잔웨이브 가르마|"
    "짧은 가시머리|광대 양갈래|불꽃 올림머리|바르톨로메오|검은수염|모리아|로빈|도플라밍고|록스|"
    "베이비 5|핸콕|비비|샹크스|드레이크|우루지|키자루|크로커다일|페로나|이반코프|"
    "옆가르마 숏컷|거친 삐침머리|옆가르마 롱웨이브|볼륨 올백|가운데 가르마 장발|높은 묶음머리|"
    "바깥뻗침 숏컷|한쪽 넘긴 웨이브|층진 롱웨이브|볼륨 옆가르마|둥근 웨이브컷|양쪽 만두머리|"
    "굵은 물결머리|헝클어진 중단발|뒤로 넘긴 숏컷|끝말림 단발|겹단발|일자 보브|굵은 컬 가르마|"
    "컬 올림머리|옆으로 세운 머리|양갈래 땋은머리|아론"
).split("|")

# Keep these IDs and their hair-color behavior for saved portraits and presets.
CLASSIC_HAIR = {
    "spiky": "삐죽컷", "marimo": "마리모", "sidebang": "한쪽가림", "shanks": "중장발",
    "longhair": "장발", "slick": "올백", "ace": "웨이브", "ace_bob": "에이스단발",
    "flame": "불꽃컷", "mohawk": "모히칸", "afro": "아프로", "cornrow": "콘로우",
    "dreads": "드레드", "dreads_short": "숏드레드", "dreads_up": "드레드번",
    "dreads_half": "하프업드레드", "fade": "페이드컷", "f_short": "숏컷", "f_bob": "단발",
    "f_hime": "히메컷", "f_wavy": "긴웨이브", "f_pony": "포니테일", "f_twin": "양갈래",
    "f_lowtwin": "로우양갈래", "f_bun": "올림머리", "topknot3": "고리상투",
    "jinbe": "어인상투", "oden": "오뎅상투", "chonmage": "촌마게", "shimada": "시마다머리",
}

FIT_FOLDERS = ("좁은얼굴", "기본얼굴", "넓은얼굴")
LAYERS = {"back": "뒷머리", "base": "베이스", "fringe": "앞머리"}


def read_layer(path):
    # Source PNGs reserve palette index 0 for transparency and 1 for the
    # 1px ink. Paint may have the same RGB value, especially on black hair.
    with Image.open(path) as source:
        if source.size != (SIZE, SIZE) or source.mode != "P" or source.info.get("transparency") != 0:
            raise ValueError(f"Expected a native indexed hair layer: {path}")
        ink = source.point([255 if i == 1 else 0 for i in range(256)], mode="L")
        image = source.convert("RGBA")
    if not image.getchannel("A").getbbox():
        raise ValueError(f"Empty hair layer: {path}")
    return image, ink


def rebuild(root, html, export=None):
    source = root / "헤어_얼굴형별_원화"
    catalog = {}
    designs = {f"sheet_hair_{i:02}": name for i, name in enumerate(NAMES, 1)}
    for slot, (part_id, name) in enumerate((designs | CLASSIC_HAIR).items(), 1):
        fits = []
        hist = [0] * 256
        for folder in FIT_FOLDERS:
            layers = {}
            for key, layer in LAYERS.items():
                path = source / folder / layer / f"{slot:02}_{name}.png"
                if not path.is_file():
                    if key == "back" or (key == "base" and slot != 51):
                        raise FileNotFoundError(path)
                    continue
                image, ink = read_layer(path)
                if part_id == "f_bob" and folder == "좁은얼굴" and key == "back":
                    # This sheet has a transparent seam between the inner
                    # hair fill and its outline, exposed by shorter jaws.
                    inner_tone = image.getpixel((64, 85))
                    for y in range(86, 101):
                        for x in range(49, 83):
                            if image.getpixel((x, y))[3] == 0:
                                image.putpixel((x, y), inner_tone)
                layers[key] = pack_sheet_image(image, ink)
                if folder == "기본얼굴":
                    paint = ImageChops.subtract(image.getchannel("A"), ink)
                    for i, count in enumerate(image.convert("L").histogram(paint)):
                        hist[i] += count
                if export is not None:
                    export.write(path, f"{folder}/{layer}/{path.name}")
            if fits and layers.keys() != fits[0].keys():
                raise ValueError(f"Inconsistent layers for {name}")
            fits.append(layers)

        def percentile(fraction):
            cutoff = sum(hist) * fraction
            cumulative = 0
            for i, count in enumerate(hist):
                cumulative += count
                if cumulative >= cutoff:
                    return i

        catalog[part_id] = dict(name=name, low=percentile(.03), high=percentile(.97), fits=fits)
        if part_id in CLASSIC_HAIR:
            catalog[part_id]["useHairColor"] = True
    block = "const HAIR_SHEETS = {\n" + ",\n".join(
        f"      {key}: " + json.dumps(value, ensure_ascii=False) for key, value in catalog.items()) + "\n    };"
    html, count = re.subn(r"const HAIR_SHEETS = \{.*?\};", lambda _: block, html, flags=re.S)
    if count != 1:
        raise ValueError("Missing hair catalog")
    return html


if __name__ == "__main__":
    index = Path(__file__).resolve().parents[1] / "index.html"
    raw = index.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    archive = zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_DEFLATED) if len(sys.argv) > 2 else nullcontext()
    with archive as export:
        html = rebuild(Path(sys.argv[1]), raw.decode().replace("\r\n", "\n"), export)
    index.write_bytes(html.replace("\n", newline).encode())
