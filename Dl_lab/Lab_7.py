
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Question 1

print("\n========== QUESTION 1 ==========")

iris = load_iris()
X_iris = iris.data
y_iris = iris.target

# Scale Iris data
scaler = StandardScaler()
X_iris_scaled = scaler.fit_transform(X_iris)

# K-Means with 2 clusters
kmeans_2 = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans_2.fit(X_iris_scaled)

# K-Means with 4 clusters
kmeans_4 = KMeans(n_clusters=4, random_state=42, n_init=10)
kmeans_4.fit(X_iris_scaled)

print("Inertia with 2 clusters:", kmeans_2.inertia_)
print("Inertia with 4 clusters:", kmeans_4.inertia_)

print("The inertia with 4 clusters is lower because more clusters")
print("allow data points to be closer to their cluster centers.")

# Question 2

print("\n========== QUESTION 2 ==========")

pca = PCA(n_components=2)

X_iris_pca = pca.fit_transform(X_iris_scaled)

plt.figure(figsize=(9, 6))

for species in np.unique(y_iris):
    plt.scatter(
        X_iris_pca[y_iris == species, 0],
        X_iris_pca[y_iris == species, 1],
        label=iris.target_names[species]
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA of Iris Dataset")
plt.legend()
plt.grid()
plt.show()

print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance Explained:", pca.explained_variance_ratio_.sum())

# Question 3

print("\n========== QUESTION 3 ==========")

digits = load_digits()
X_digits = digits.data
y_digits = digits.target

# Scale digits data
digits_scaler = StandardScaler()
X_digits_scaled = digits_scaler.fit_transform(X_digits)

# PCA to retain 90% variance
pca_90 = PCA(n_components=0.90)

X_digits_pca = pca_90.fit_transform(X_digits_scaled)

print("Original Number of Features:", X_digits.shape[1])
print("Components Needed for 90% Variance:", pca_90.n_components_)
print("Variance Retained:", pca_90.explained_variance_ratio_.sum())

# Question 4

print("\n========== QUESTION 4 ==========")

kmeans_digits = KMeans(
    n_clusters=10,
    random_state=42,
    n_init=10
)

digit_clusters = kmeans_digits.fit_predict(X_digits_scaled)

# Compare clusters with actual digit labels
comparison = pd.crosstab(
    pd.Series(y_digits, name="Actual Digit"),
    pd.Series(digit_clusters, name="Cluster")
)

print("\nActual Digits vs Predicted Clusters:")
print(comparison)

# Question 5

print("\n========== QUESTION 5 ==========")

print("1. Clustering is an unsupervised learning technique that groups")
print("   similar data points without using predefined labels.")

print("2. Classification is a supervised learning technique that")
print("   predicts predefined categories using labeled training data.")
