from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.app.rle import mask_area, mask_bbox, mask_to_compact_rle

IMAGES_DIR = ROOT_DIR / "datasets" / "images"
ANN_DIR = ROOT_DIR / "datasets" / "annotations"
COCO_PATH = ANN_DIR / "wholebody48_person_body_coco.json"


def make_image(path: Path, w: int, h: int, fill: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (w, h), fill)
    draw = ImageDraw.Draw(img)
    draw.ellipse((w // 4, h // 4, 3 * w // 4, 3 * h // 4), fill=(220, 180, 140))
    draw.rectangle((w // 3, h // 2, 2 * w // 3, h - 30), fill=(80, 80, 200))
    img.save(path, quality=92)


def make_mask(w: int, h: int, cx: int, cy: int, rx: int, ry: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return ((xx - cx) ** 2 / rx**2 + (yy - cy) ** 2 / ry**2) <= 1.0


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)

    images_meta = [
        {"id": 1, "file_name": "dummy_001.jpg", "width": 640, "height": 480, "color": (200, 220, 240)},
        {"id": 2, "file_name": "dummy_002.jpg", "width": 640, "height": 480, "color": (240, 220, 200)},
    ]

    for m in images_meta:
        make_image(IMAGES_DIR / m["file_name"], m["width"], m["height"], m["color"])

    annotations = []
    ann_id = 1
    for m in images_meta:
        w, h = m["width"], m["height"]
        mask = make_mask(w, h, w // 2, h // 2, w // 5, h // 3)
        annotations.append({
            "id": ann_id,
            "image_id": m["id"],
            "category_id": 1,
            "segmentation": mask_to_compact_rle(mask),
            "area": mask_area(mask),
            "bbox": mask_bbox(mask),
            "iscrowd": 0,
        })
        ann_id += 1

    coco = {
        "images": [{k: v for k, v in m.items() if k != "color"} for m in images_meta],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
    }

    with COCO_PATH.open("w", encoding="utf-8") as fh:
        json.dump(coco, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {COCO_PATH}")
    for m in images_meta:
        print(f"wrote {IMAGES_DIR / m['file_name']}")


if __name__ == "__main__":
    main()
