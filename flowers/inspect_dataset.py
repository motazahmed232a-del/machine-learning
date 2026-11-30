from pathlib import Path
from PIL import Image
from collections import Counter

# Dataset path
dataset_path = Path(".")

# Classes
classes = [folder for folder in dataset_path.iterdir() if folder.is_dir()]

# Image extensions
extensions = {".jpg", ".jpeg", ".png"}

total_images = 0

for folder in classes:
    images = [
        file for file in folder.iterdir()
        if file.suffix.lower() in extensions
    ]

    print(f"\nClass: {folder.name}")
    print(f"Number of images: {len(images)}")

    total_images += len(images)

print("\nTotal images:", total_images)
#####
widths = []
heights = []
corrupted_images = []

for folder in classes:
    for file in folder.iterdir():
        if file.suffix.lower() in extensions:
            try:
                with Image.open(file) as img:
                    width, height = img.size
                    widths.append(width)
                    heights.append(height)

            except Exception:
                corrupted_images.append(str(file))

print("\n--- Image Dimensions ---")
print("Minimum width:", min(widths))
print("Maximum width:", max(widths))
print("Minimum height:", min(heights))
print("Maximum height:", max(heights))

print("\nCorrupted images:", len(corrupted_images))