
import numpy as np

from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score

# Breast Cancer dataset

data = load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Question 1

print("\n========== QUESTION 1 ==========")

logistic_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42)
)

logistic_pipeline.fit(X_train, y_train)

y_pred = logistic_pipeline.predict(X_test)

test_accuracy = accuracy_score(y_test, y_pred)

print("Logistic Regression Test Accuracy:", test_accuracy)

# Question 2

print("\n========== QUESTION 2 ==========")

knn_pipeline = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier()
)

param_grid = {
    "kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 15]
}

grid = GridSearchCV(
    knn_pipeline,
    param_grid,
    cv=5,
    scoring="accuracy",
    return_train_score=True
)

grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best Cross-Validation Accuracy:", grid.best_score_)

# Test accuracy using the best model
best_knn = grid.best_estimator_
knn_test_accuracy = best_knn.score(X_test, y_test)

print("KNN Test Accuracy:", knn_test_accuracy)

# Qyestion 3

print("\n========== QUESTION 3 ==========")

results = grid.cv_results_

ranked_indices = np.argsort(results["rank_test_score"])

for i in ranked_indices[:3]:
    print("\nRank:", results["rank_test_score"][i])
    print("Parameters:", results["params"][i])
    print("Mean Test Score:", results["mean_test_score"][i])
    print("Standard Deviation:", results["std_test_score"][i])

# Question 4

print("\n========== QUESTION 4 ==========")

print("Best CV Score:", grid.best_score_)
print("Final Test Accuracy:", knn_test_accuracy)

print("""
Explanation:
1. CV score is the average accuracy across validation folds.
2. Test accuracy is measured on a separate unseen test dataset.
3. They differ because they use different data samples.

Final Result:
Report test accuracy as the final model performance.
""")

# Question 5

print("\n========== QUESTION 5 ==========")

# Generate a dataset with informative features and noise features
X_noise, y_noise = make_classification(
    n_samples=200,
    n_features=100,
    n_informative=5,
    n_redundant=5,
    n_repeated=0,
    n_classes=2,
    random_state=42
)

X_train_noise, X_test_noise, y_train_noise, y_test_noise = train_test_split(
    X_noise,
    y_noise,
    test_size=0.2,
    random_state=42,
    stratify=y_noise
)

# LEAKY APPROACH:
# Feature selection is performed BEFORE splitting the data.
selector_leaky = SelectKBest(score_func=f_classif, k=50)

X_selected_leaky = selector_leaky.fit_transform(X_noise, y_noise)

X_train_leaky, X_test_leaky, y_train_leaky, y_test_leaky = train_test_split(
    X_selected_leaky,
    y_noise,
    test_size=0.2,
    random_state=42,
    stratify=y_noise
)

leaky_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42)
)

leaky_model.fit(X_train_leaky, y_train_leaky)

leaky_accuracy = leaky_model.score(X_test_leaky, y_test_leaky)

print("Leaky Test Accuracy (50 features):", leaky_accuracy)


# CORRECT APPROACH:
# Split first, then select features using training data only.

correct_pipeline = make_pipeline(
    SelectKBest(score_func=f_classif, k=50),
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42)
)

correct_pipeline.fit(X_train_noise, y_train_noise)

correct_accuracy = correct_pipeline.score(X_test_noise, y_test_noise)

print("Correct Test Accuracy (50 features):", correct_accuracy)

print("\nComparison:")
print("Leaky Accuracy:", leaky_accuracy)
print("Correct Accuracy:", correct_accuracy)

if leaky_accuracy > correct_accuracy:
    print("Leaky score is higher due to data leakage.")
else:
    print("Leaky score did not increase in this experiment.")
