
from pathlib import Path
from collections import Counter, defaultdict
import json

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "raw" / "2013898_1703986831"
IMAGE_DIR = DATASET / "Images"
ANNOTATION_FILE = DATASET / "Annotations" / "coco_info.json"

with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    coco = json.load(f)

actual_images = {
    p.name for p in IMAGE_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
}

coco_images = {
    image["file_name"]: image
    for image in coco["images"]
}

matched = actual_images & coco_images.keys()
missing = coco_images.keys() - actual_images
unlisted = actual_images - coco_images.keys()

print("\n========== COCO VALIDATION ==========\n")

print("Images physically present:", len(actual_images))
print("Images in COCO metadata:", len(coco_images))
print("Images matched:", len(matched))
print("COCO images missing from folder:", len(missing))
print("Images without COCO metadata:", len(unlisted))

print("\n========== MISSING IMAGE EXAMPLES ==========\n")
for name in list(missing)[:10]:
    print(name)

print("\n========== UNLISTED IMAGE EXAMPLES ==========\n")
for name in list(unlisted)[:10]:
    print(name)

# Annotation distribution
image_ids = {
    image["id"]: image["file_name"]
    for image in coco["images"]
}

category_names = {
    category["id"]: category["name"]
    for category in coco["categories"]
}

category_counts = Counter()
matched_annotations = Counter()
annotations_per_image = Counter()

for annotation in coco["annotations"]:
    category = category_names.get(
        annotation["category_id"], "unknown"
    )

    category_counts[category] += 1

    filename = image_ids.get(annotation["image_id"])

    if filename in matched:
        matched_annotations[category] += 1
        annotations_per_image[filename] += 1

print("\n========== ANNOTATION COUNTS ==========\n")

print("All annotations:", sum(category_counts.values()))
print("Annotations belonging to matched images:",
      sum(matched_annotations.values()))

for category, count in category_counts.items():
    print(category, ":", count)

print("\nMatched-image annotations by category:")
for category, count in matched_annotations.items():
    print(category, ":", count)

print("\nImages with at least one annotation:",
      len(annotations_per_image))

print("\n========== VALIDATION COMPLETED ==========\n")
