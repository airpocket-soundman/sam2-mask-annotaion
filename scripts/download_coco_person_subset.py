from __future__ import annotations

import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from pycocotools import mask as mask_utils

DATASETS_DIR = ROOT_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
IMAGES_DIR = DATASETS_DIR / "images"
ANN_DIR = DATASETS_DIR / "annotations"
OUT_COCO = ANN_DIR / "wholebody48_person_body_coco.json"

ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
N_IMAGES = 100
PERSON_CAT_ID = 1


def download_with_progress(url: str, out: Path) -> None:
    if out.exists():
        print(f"already exists: {out.name}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")

    def hook(blocks: int, block_size: int, total: int) -> None:
        if total <= 0:
            return
        done = blocks * block_size
        pct = min(100.0, 100.0 * done / total)
        print(f"  {done/1e6:7.1f}MB / {total/1e6:7.1f}MB ({pct:5.1f}%)", end="\r")

    tmp = out.with_suffix(out.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    tmp.replace(out)
    print()
    print(f"saved: {out}")


def to_compact_rle(seg, h: int, w: int):
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg, dict):
        counts = seg.get("counts")
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(seg, h, w)
        else:
            rle = seg
    else:
        return None
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": counts}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)

    ann_zip = RAW_DIR / "annotations_trainval2017.zip"
    download_with_progress(ANN_ZIP_URL, ann_zip)

    val_json_path = RAW_DIR / "instances_val2017.json"
    if not val_json_path.exists():
        print("extracting instances_val2017.json from zip...")
        with zipfile.ZipFile(ann_zip) as z:
            with z.open("annotations/instances_val2017.json") as src, val_json_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    print("loading instances_val2017.json...")
    with val_json_path.open("r", encoding="utf-8") as fh:
        coco = json.load(fh)

    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    person_image_ids = {ann["image_id"] for ann in annotations if ann["category_id"] == PERSON_CAT_ID}
    selected_images = [img for img in images if img["id"] in person_image_ids][:N_IMAGES]
    selected_ids = {img["id"] for img in selected_images}
    print(f"selected {len(selected_images)} person-containing images")

    selected_anns = [
        ann for ann in annotations
        if ann["image_id"] in selected_ids and ann["category_id"] == PERSON_CAT_ID
    ]
    print(f"selected {len(selected_anns)} person annotations")

    image_meta = {img["id"]: img for img in selected_images}

    print("downloading images...")
    for i, img in enumerate(selected_images, 1):
        out = IMAGES_DIR / img["file_name"]
        if not out.exists():
            url = img.get("coco_url") or f"http://images.cocodataset.org/val2017/{img['file_name']}"
            try:
                urllib.request.urlretrieve(url, out)
            except Exception as exc:
                print(f"  [{i}/{len(selected_images)}] FAILED {img['file_name']}: {exc}")
                continue
        if i % 10 == 0 or i == len(selected_images):
            print(f"  {i}/{len(selected_images)}")

    converted = []
    skipped = 0
    for ann in selected_anns:
        img = image_meta[ann["image_id"]]
        compact = to_compact_rle(ann["segmentation"], int(img["height"]), int(img["width"]))
        if compact is None:
            skipped += 1
            continue
        converted.append({
            "id": int(ann["id"]),
            "image_id": int(ann["image_id"]),
            "category_id": int(ann["category_id"]),
            "segmentation": compact,
            "area": float(ann.get("area", 0.0)),
            "bbox": [float(v) for v in ann.get("bbox", [0, 0, 0, 0])],
            "iscrowd": int(ann.get("iscrowd", 0)),
        })
    if skipped:
        print(f"skipped {skipped} annotations with unsupported segmentation")

    out_coco = {
        "images": [
            {
                "id": int(img["id"]),
                "file_name": img["file_name"],
                "width": int(img["width"]),
                "height": int(img["height"]),
            }
            for img in selected_images
        ],
        "annotations": converted,
        "categories": [c for c in categories if c["id"] == PERSON_CAT_ID],
    }
    with OUT_COCO.open("w", encoding="utf-8") as fh:
        json.dump(out_coco, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {OUT_COCO}")


if __name__ == "__main__":
    main()
