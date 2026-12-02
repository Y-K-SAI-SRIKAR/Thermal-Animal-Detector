
from pathlib import Path
import json
import random
import cv2

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "raw" / "2013898_1703986831"
IMAGE_DIR = DATASET / "Images"
ANNOTATION_FILE = DATASET / "Annotations" / "coco_info.json"

OUTPUT_DIR = ROOT / "outputs" / "annotation_samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    coco = json.load(f)

categories = {
    item["id"]: item["name"]
    for item in coco["categories"]
}

images = {
    item["id"]: item
    for item in coco["images"]
}

annotations = {}

for item in coco["annotations"]:
    image_id = item["image_id"]
    annotations.setdefault(image_id, []).append(item)

# Select samples containing each category
samples = {}

for category_id, category_name in categories.items():
    matching = [
        image_id
        for image_id, items in annotations.items()
        if any(a["category_id"] == category_id for a in items)
        and images[image_id]["file_name"] in {
            p.name for p in IMAGE_DIR.iterdir() if p.is_file()
        }
    ]

    if matching:
        samples[category_name] = random.sample(
            matching, min(3, len(matching))
        )

for category_name, image_ids in samples.items():
    for image_id in image_ids:
        image_info = images[image_id]
        image_path = IMAGE_DIR / image_info["file_name"]

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        for annotation in annotations[image_id]:
            x, y, w, h = map(int, annotation["bbox"])
            name = categories[annotation["category_id"]]

            cv2.rectangle(
                image, (x, y), (x + w, y + h), (0, 255, 0), 2
            )

            cv2.putText(
                image, name, (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )

        output_path = OUTPUT_DIR / (
            f"{category_name}_{image_info['file_name']}"
        )

        cv2.imwrite(str(output_path), image)
        print("Saved:", output_path)

print("\nVisualization completed.")
