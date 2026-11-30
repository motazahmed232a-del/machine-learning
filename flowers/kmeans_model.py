
import numpy as np

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Load the saved dataset split
data = np.load("flowers_split.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

print("Original training shape:", X_train.shape)

# PCA: reduce the number of features
pca = PCA(n_components=50, random_state=42)

X_train_pca = pca.fit_transform(X_train)
X_val_pca = pca.transform(X_val)
X_test_pca = pca.transform(X_test)

print("Training shape after PCA:", X_train_pca.shape)
print("Validation shape after PCA:", X_val_pca.shape)
print("Testing shape after PCA:", X_test_pca.shape)

# K-Means clustering
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

kmeans.fit(X_train_pca)

# Predict clusters
train_clusters = kmeans.predict(X_train_pca)
val_clusters = kmeans.predict(X_val_pca)
test_clusters = kmeans.predict(X_test_pca)

# Evaluate using Adjusted Rand Index
train_ari = adjusted_rand_score(y_train, train_clusters)
val_ari = adjusted_rand_score(y_val, val_clusters)
test_ari = adjusted_rand_score(y_test, test_clusters)

print("\nAdjusted Rand Index:")
print("Training ARI:", train_ari)
print("Validation ARI:", val_ari)
print("Testing ARI:", test_ari)

# Silhouette Score
silhouette = silhouette_score(X_test_pca, test_clusters)

print("\nSilhouette Score:", silhouette)

# Explained variance by PCA
explained_variance = pca.explained_variance_ratio_.sum()

print("\nPCA explained variance:", explained_variance)
