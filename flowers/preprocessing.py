
from pathlib import Path
from PIL import Image
import numpy as np


dataset_path = Path(".")


image_size = (64, 64)
extensions = {".jpg", ".jpeg", ".png"}


X = []
y = []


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


                img = img.convert("RGB")


                img = img.resize(image_size)


                img_array = np.array(img, dtype=np.float32)


                img_array = img_array / 255.0


                X.append(img_array)
                y.append(class_name)

        except Exception as error:
            print(f"Error reading {file}: {error}")


X = np.array(X, dtype=np.float32)
y = np.array(y)


print("\nPreprocessing completed!")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Minimum pixel value:", X.min())
print("Maximum pixel value:", X.max())


np.save("X_images.npy", X)
np.save("y_labels.npy", y)

print("\nFiles saved successfully!")
