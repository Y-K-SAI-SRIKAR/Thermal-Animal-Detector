
from pathlib import Path
from collections import Counter
from PIL import Image
import json

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset" / "raw"

print("\n========== DATASET INSPECTION ==========\n")
print("Dataset path:", DATASET)

if not DATASET.exists():
    print("ERROR: Dataset folder not found!")
    exit()

# 1. Folder structure
print("\n========== FOLDER STRUCTURE ==========\n")

for path in DATASET.iterdir():
    if path.is_dir():
        print(f"[DIR]  {path.name}")
    else:
        print(f"[FILE] {path.name}")

# 2. Image information
print("\n========== IMAGE INFORMATION ==========\n")

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
images = [p for p in DATASET.rglob("*") if p.suffix.lower() in image_extensions]

print("Total images:", len(images))

formats = Counter(p.suffix.lower() for p in images)
print("Image formats:", dict(formats))

dimensions = Counter()

for image_path in images[:100]:
    try:
        with Image.open(image_path) as img:
            dimensions[img.size] += 1
    except Exception as e:
        print("Unreadable image:", image_path, e)

print("Dimensions of first 100 images:", dict(dimensions))

# 3. Folder distribution
print("\n========== IMAGE DISTRIBUTION ==========\n")

folders = Counter(str(p.parent.relative_to(DATASET)) for p in images)
for folder, count in folders.most_common(30):
    print(folder, ":", count)

# 4. Annotation files
print("\n========== ANNOTATION FILES ==========\n")

annotation_extensions = {".txt", ".xml", ".json", ".csv"}
annotations = [
    p for p in DATASET.rglob("*")
    if p.is_file() and p.suffix.lower() in annotation_extensions
]

print("Total possible annotation files:", len(annotations))

for file in annotations[:15]:
    print(file.relative_to(DATASET))

# 5. Inspect annotation examples
print("\n========== ANNOTATION EXAMPLES ==========\n")

for file in annotations[:5]:
    print("\nFile:", file.relative_to(DATASET))

    try:
        if file.suffix.lower() == ".txt":
            print(file.read_text(errors="replace")[:500])

        elif file.suffix.lower() == ".xml":
            print(file.read_text(errors="replace")[:1000])

        elif file.suffix.lower() == ".json":
            data = json.loads(file.read_text(encoding="utf-8"))
            print("JSON keys:", list(data.keys()) if isinstance(data, dict) else type(data))
            print(str(data)[:1000])

        elif file.suffix.lower() == ".csv":
            print(file.read_text(errors="replace")[:1000])

    except Exception as e:
        print("Could not inspect:", e)

print("\n========== INSPECTION COMPLETED ==========\n")


from collections import Counter

annotation_path = DATASET / "2013898_1703986831" / "Annotations" / "coco_info.json"

with open(annotation_path, "r", encoding="utf-8") as f:
    coco = json.load(f)

print("\n========== COCO ANNOTATION ANALYSIS ==========\n")

print("Total images in COCO:", len(coco["images"]))
print("Total annotations:", len(coco["annotations"]))
print("Image count in metadata:", coco.get("image_nums"))

print("\nCategories:")
for category in coco["categories"]:
    print(category)

print("\nAnnotation category distribution:")
category_counts = Counter(
    annotation["category_id"] for annotation in coco["annotations"]
)
print(dict(category_counts))

print("\nSample annotations:")
for annotation in coco["annotations"][:5]:
    print(annotation)

print("\nAnnotation validation:")

image_ids = {image["id"] for image in coco["images"]}

missing_bbox = sum(
    "bbox" not in annotation for annotation in coco["annotations"]
)

invalid_bbox = sum(
    not isinstance(annotation.get("bbox"), list)
    or len(annotation["bbox"]) != 4
    or annotation["bbox"][2] <= 0
    or annotation["bbox"][3] <= 0
    for annotation in coco["annotations"]
)

missing_image = sum(
    annotation.get("image_id") not in image_ids
    for annotation in coco["annotations"]
)

print("Missing bounding boxes:", missing_bbox)
print("Invalid bounding boxes:", invalid_bbox)
print("Annotations referencing missing images:", missing_image)

print("\nSample image metadata:")
for image in coco["images"][:5]:
    print(image)
