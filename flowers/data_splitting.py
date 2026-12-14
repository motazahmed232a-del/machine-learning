
import numpy as np
from sklearn.model_selection import train_test_split


X = np.load("X_images.npy")
y = np.load("y_labels.npy")


X = X.reshape(X.shape[0], -1)


X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test.shape)

print("\nTotal samples:", len(X_train) + len(X_val) + len(X_test))


np.savez_compressed(
    "flowers_split.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test
)

print("\nData splitting completed!")
