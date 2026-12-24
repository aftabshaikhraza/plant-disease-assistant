"""
Build a working subset: symlink a capped number of images per tomato class
into data/processed/tomato/<class>/, so we don't duplicate 800MB of data
and can iterate fast on CPU before scaling up.
"""
import os
from pathlib import Path

SOURCE_DIR = Path("data/raw/PlantVillage-Dataset/raw/color")
DEST_DIR = Path("data/processed/tomato")
MAX_PER_CLASS = 300

tomato_classes = [d for d in SOURCE_DIR.iterdir() if d.is_dir() and d.name.startswith("Tomato")]

print(f"Found {len(tomato_classes)} tomato classes")

DEST_DIR.mkdir(parents=True, exist_ok=True)

for class_dir in tomato_classes:
    dest_class_dir = DEST_DIR / class_dir.name
    dest_class_dir.mkdir(exist_ok=True)

    images = sorted(class_dir.glob("*.JPG")) + sorted(class_dir.glob("*.jpg"))
    images = images[:MAX_PER_CLASS]

    for img_path in images:
        dest_path = dest_class_dir / img_path.name
        if not dest_path.exists():
            os.symlink(img_path.resolve(), dest_path)

    print(f"{class_dir.name}: linked {len(images)} images")

print("Done.")