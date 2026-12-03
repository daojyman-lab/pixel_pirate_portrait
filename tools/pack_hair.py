"""Embed the hair artwork. Usage: python pack_hair.py 몸_의상_레이어"""

import csv
import json
import re
import sys
from pathlib import Path

from pack_wardrobe import native_image, pack_garment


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


def rebuild(root, html):
    source = root / "헤어_새로제작"
    with (root / "기존_헤어_분리" / "시트_순서.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(row["slot"]) for row in rows] != list(range(1, len(NAMES) + 1)):
        raise ValueError("Unexpected hair sheet order")
    catalog = {}
    for row, name in zip(rows, NAMES):
        slot, stem = int(row["slot"]), row["name"]
        fits = []
        for folder in ("좁은얼굴", "기본얼굴", "넓은얼굴"):
            layers = {}
            for key, layer in (("back", "뒷머리"), ("base", "베이스"), ("fringe", "앞머리")):
                path = source / folder / layer / f"{stem}_{layer}.png"
                if path.is_file():
                    layers[key] = pack_garment(path)
                elif key == "back":
                    raise ValueError(f"Missing back hair: {path}")
            if fits and layers.keys() != fits[0].keys():
                raise ValueError(f"Inconsistent layers for {stem}")
            fits.append(layers)
        # Use a single brightness range for the three layers and every fit.
        hist = [0] * 256
        for layer in ("뒷머리", "베이스", "앞머리"):
            path = source / "기본얼굴" / layer / f"{stem}_{layer}.png"
            if path.is_file():
                image = native_image(path)
                for i, count in enumerate(image.convert("L").histogram(image.getchannel("A").point(lambda a: 255 if a >= 128 else 0))):
                    hist[i] += count
        def percentile(fraction):
            cumulative = 0
            for i, count in enumerate(hist):
                cumulative += count
                if cumulative >= sum(hist) * fraction:
                    return i
        catalog[f"sheet_hair_{slot:02}"] = dict(name=name, low=percentile(.03), high=percentile(.97), fits=fits)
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
    html = rebuild(Path(sys.argv[1]), raw.decode().replace("\r\n", "\n"))
    index.write_bytes(html.replace("\n", newline).encode())
