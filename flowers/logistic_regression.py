import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the split dataset
data = np.load("flowers_split.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

# Try different values of C
C_values = [0.01, 0.1, 1, 10]

best_C = None
best_accuracy = 0

print("Hyperparameter Tuning:\n")

for C in C_values:
    model = LogisticRegression(
        C=C,
        max_iter=1000,
        solver="lbfgs"
    )

    model.fit(X_train, y_train)

    y_val_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_val_pred)

    print(f"C = {C}, Validation Accuracy = {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_C = C

print("\nBest C:", best_C)
print("Best Validation Accuracy:", best_accuracy)

# Train the final model using the best C
final_model = LogisticRegression(
    C=best_C,
    max_iter=1000,
    solver="lbfgs"
)

final_model.fit(X_train, y_train)

# Evaluate on the test set
y_test_pred = final_model.predict(X_test)

test_accuracy = accuracy_score(y_test, y_test_pred)

print("\nFinal Test Results:")
print("Test Accuracy:", test_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))