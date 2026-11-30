
from pathlib import Path
from PIL import Image
import numpy as np

# 1. Dataset path
dataset_path = Path(".")

# 2. Image settings
image_size = (64, 64)
extensions = {".jpg", ".jpeg", ".png"}

# 3. Storage
X = []
y = []

# 4. Load and preprocess images
for folder in sorted(dataset_path.iterdir()):

    if not folder.is_dir():
        continue

    class_name = folder.name

    if class_name not in [
        "daisy",
        "dandelion",
        "rose",
        "sunflower",
        "tulip"
    ]:
        continue

    print(f"Processing {class_name}...")

    for file in folder.iterdir():

        if file.suffix.lower() not in extensions:
            continue

        try:
            with Image.open(file) as img:

                # Convert to RGB
                img = img.convert("RGB")

                # Resize image
                img = img.resize(image_size)

                # Convert to NumPy array
                img_array = np.array(img, dtype=np.float32)

                # Normalize pixel values
                img_array = img_array / 255.0

                # Store image and label
                X.append(img_array)
                y.append(class_name)

        except Exception as error:
            print(f"Error reading {file}: {error}")

# 5. Convert lists to NumPy arrays
X = np.array(X, dtype=np.float32)
y = np.array(y)

# 6. Display results
print("\nPreprocessing completed!")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Minimum pixel value:", X.min())
print("Maximum pixel value:", X.max())

# 7. Save processed data
np.save("X_images.npy", X)
np.save("y_labels.npy", y)

print("\nFiles saved successfully!")
