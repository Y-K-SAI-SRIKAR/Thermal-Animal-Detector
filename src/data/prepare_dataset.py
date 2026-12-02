
from pathlib import Path
from collections import Counter
import json
import random
import shutil

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "raw" / "2013898_1703986831"
IMAGE_DIR = DATASET / "Images"
COCO_FILE = DATASET / "Annotations" / "coco_info.json"

OUTPUT = ROOT / "dataset" / "processed" / "yolo_v1"

CLASSES = {
    "elephant": 0,
    "giraffe": 1,
    "dog": 2
}

SPLIT_RATIOS = (0.8, 0.1, 0.1)
RANDOM_SEED = 42

print("\n========== DATASET PREPARATION ==========\n")

with open(COCO_FILE, "r", encoding="utf-8") as f:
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

for ann in coco["annotations"]:
    annotations.setdefault(ann["image_id"], []).append(ann)

# Keep only images whose annotations all belong to our target classes.
# This avoids leaving human/unknown objects unlabeled in training images.
valid_samples = []

for image_id, image_info in images.items():
    image_path = IMAGE_DIR / image_info["file_name"]

    if not image_path.exists():
        continue

    image_annotations = annotations.get(image_id, [])

    if not image_annotations:
        continue

    if any(
        categories.get(ann["category_id"]) not in CLASSES
        for ann in image_annotations
    ):
        continue

    valid_samples.append((image_info, image_annotations))

print("Eligible images:", len(valid_samples))
print("Excluded images:", len(images) - len(valid_samples))

# Reproducible shuffle and split
random.seed(RANDOM_SEED)
random.shuffle(valid_samples)

total = len(valid_samples)
train_end = int(total * SPLIT_RATIOS[0])
val_end = train_end + int(total * SPLIT_RATIOS[1])

splits = {
    "train": valid_samples[:train_end],
    "val": valid_samples[train_end:val_end],
    "test": valid_samples[val_end:]
}

# Recreate only our generated yolo_v1 directory.
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

class_counts = {
    split: Counter()
    for split in splits
}

for split, samples in splits.items():
    image_output = OUTPUT / "images" / split
    label_output = OUTPUT / "labels" / split

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    for image_info, image_annotations in samples:
        filename = image_info["file_name"]

        source = IMAGE_DIR / filename
        destination = image_output / filename

        shutil.copy2(source, destination)

        img_width = image_info["width"]
        img_height = image_info["height"]

        label_lines = []

        for ann in image_annotations:
            class_name = categories[ann["category_id"]]
            class_id = CLASSES[class_name]

            x, y, w, h = ann["bbox"]

            # Convert COCO xywh to normalized YOLO format
            center_x = (x + w / 2) / img_width
            center_y = (y + h / 2) / img_height
            norm_width = w / img_width
            norm_height = h / img_height

            label_lines.append(
                f"{class_id} {center_x:.6f} {center_y:.6f} "
                f"{norm_width:.6f} {norm_height:.6f}"
            )

            class_counts[split][class_name] += 1

        label_file = label_output / f"{Path(filename).stem}.txt"
        label_file.write_text("\n".join(label_lines), encoding="utf-8")

    print(f"{split}: {len(samples)} images prepared")

# Generate dataset YAML
yaml_content = f"""path: {OUTPUT.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 3
names:
  0: elephant
  1: giraffe
  2: dog
"""

yaml_file = OUTPUT / "data.yaml"
yaml_file.write_text(yaml_content, encoding="utf-8")

print("\n========== CLASS DISTRIBUTION ==========\n")

for split, counts in class_counts.items():
    print(f"\n{split.upper()}")
    for class_name in CLASSES:
        print(f"{class_name}: {counts[class_name]}")

print("\nDataset YAML:", yaml_file)
print("Output directory:", OUTPUT)
print("\n========== PREPARATION COMPLETED ==========\n")
