
import numpy as np

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve
)

# ==========================================
# LOAD BREAST CANCER DATASET
# ==========================================

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# ==========================================
# 1. DECISION TREE: DEPTH 2 VS DEPTH 10
# ==========================================

print("========== QUESTION 1 ==========")

tree2 = DecisionTreeClassifier(max_depth=2, random_state=42)
tree2.fit(X_train, y_train)

tree10 = DecisionTreeClassifier(max_depth=10, random_state=42)
tree10.fit(X_train, y_train)

pred2 = tree2.predict(X_test)
pred10 = tree10.predict(X_test)

print("Accuracy (max_depth=2):",
      accuracy_score(y_test, pred2))

print("Accuracy (max_depth=10):",
      accuracy_score(y_test, pred10))


# ==========================================
# 2. KNN: PRECISION AND RECALL
# ==========================================

print("\n========== QUESTION 2 ==========")

knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

knn.fit(X_train, y_train)

knn_predictions = knn.predict(X_test)

precision = precision_score(y_test, knn_predictions)
recall = recall_score(y_test, knn_predictions)

print("KNN Precision:", precision)
print("KNN Recall:", recall)

if precision > recall:
    print("Precision is higher.")
elif recall > precision:
    print("Recall is higher.")
else:
    print("Both are equal.")


# ==========================================
# 3. LOGISTIC REGRESSION THRESHOLD
# ==========================================

print("\n========== QUESTION 3 ==========")

logistic = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

logistic.fit(X_train, y_train)

probabilities = logistic.predict_proba(X_test)[:, 1]

# Calculate precision and recall for different thresholds
precisions, recalls, thresholds = precision_recall_curve(
    y_test, probabilities
)

# Find thresholds that give recall >= 0.98
valid_indices = np.where(recalls[:-1] >= 0.98)[0]

# Choose the highest threshold satisfying the recall requirement
best_index = valid_indices[
    np.argmax(thresholds[valid_indices])
]

best_threshold = thresholds[best_index]

threshold_predictions = (
    probabilities >= best_threshold
).astype(int)

print("Selected threshold:", best_threshold)

print("Precision:",
      precision_score(y_test, threshold_predictions))

print("Recall:",
      recall_score(y_test, threshold_predictions))


# ==========================================
# 4. ALWAYS PREDICT CLASS 1
# ==========================================

print("\n========== QUESTION 4 ==========")

always_one = np.ones(len(y_test), dtype=int)

print("Accuracy:",
      accuracy_score(y_test, always_one))

print("Precision:",
      precision_score(y_test, always_one))

print("Recall:",
      recall_score(y_test, always_one))


# ==========================================
# 5. LOGISTIC REGRESSION ON IRIS
# ==========================================

print("\n========== QUESTION 5 ==========")

iris = load_iris()

X_iris = iris.data
y_iris = iris.target

X_train_iris, X_test_iris, y_train_iris, y_test_iris = (
    train_test_split(
        X_iris,
        y_iris,
        test_size=0.25,
        random_state=42,
        stratify=y_iris
    )
)

iris_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

iris_model.fit(X_train_iris, y_train_iris)

iris_predictions = iris_model.predict(X_test_iris)

print("Confusion Matrix:")
print(confusion_matrix(y_test_iris, iris_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test_iris,
    iris_predictions,
    target_names=iris.target_names
))
