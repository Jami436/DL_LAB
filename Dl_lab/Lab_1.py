
import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# ==========================================
# PART 1: IRIS DATASET
# ==========================================

iris = load_iris()

X = iris.data
y = iris.target

print("========== IRIS DATASET ==========")

# 1. Shape and samples per class
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)
print("Samples in each class:", np.bincount(y))
print("Class names:", iris.target_names)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 2. KNN with k=1
knn1 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
knn1.fit(X_train, y_train)

accuracy1 = knn1.score(X_test, y_test)
print("\nAccuracy with k=1:", accuracy1)

# KNN with k=15
knn15 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
knn15.fit(X_train, y_train)

accuracy15 = knn15.score(X_test, y_test)
print("Accuracy with k=15:", accuracy15)

# 3. Predict flower species
flower = [[6.5, 3.0, 5.5, 2.0]]

prediction = knn15.predict(flower)
probabilities = knn15.predict_proba(flower)

print("\nPredicted species:", iris.target_names[prediction[0]])
print("Prediction probabilities:")

for name, prob in zip(iris.target_names, probabilities[0]):
    print(f"{name}: {prob:.4f}")


# ==========================================
# PART 2: WINE DATASET
# ==========================================

wine = load_wine()

X = wine.data
y = wine.target

print("\n========== WINE DATASET ==========")

# 4. Dataset information
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)
print("Number of features:", X.shape[1])
print("Number of classes:", len(np.unique(y)))
print("Samples in each class:", np.bincount(y))
print("Class names:", wine.target_names)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# KNN with k=1
knn1 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
knn1.fit(X_train, y_train)

print("\nWine accuracy with k=1:", knn1.score(X_test, y_test))

# KNN with k=15
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
knn.fit(X_train, y_train)

print("Wine accuracy with k=15:", knn.score(X_test, y_test))

# 5. Training and testing scores
print("\nTraining score:", knn.score(X_train, y_train))
print("Testing score:", knn.score(X_test, y_test))

print("\nExplanation: Training accuracy is usually higher because "
      "the model has already learned patterns from the training data.")
