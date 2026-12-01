
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, make_regression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline



# Regression dataset
X_reg, y_reg = make_regression(
    n_samples=200,
    n_features=1,
    noise=20,
    random_state=42
)

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# Classification dataset (Iris)
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale classification features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Question 1

print("\n========== QUESTION 1 ==========")

for degree in [2, 8]:
    poly = PolynomialFeatures(degree=degree)

    X_train_poly = poly.fit_transform(X_train_reg)
    X_test_poly = poly.transform(X_test_reg)

    model = LinearRegression()
    model.fit(X_train_poly, y_train_reg)

    train_pred = model.predict(X_train_poly)
    test_pred = model.predict(X_test_poly)

    print(f"\nPolynomial Degree: {degree}")
    print("Train MSE:", mean_squared_error(y_train_reg, train_pred))
    print("Test MSE:", mean_squared_error(y_test_reg, test_pred))

# Question 2

print("\n========== QUESTION 2 ==========")

train_accuracy = []
test_accuracy = []
k_values = range(1, 26)

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)

    train_accuracy.append(knn.score(X_train_scaled, y_train))
    test_accuracy.append(knn.score(X_test_scaled, y_test))

plt.figure(figsize=(10, 6))

plt.plot(k_values, train_accuracy, marker='o', label='Train Accuracy')
plt.plot(k_values, test_accuracy, marker='o', label='Test Accuracy')

plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Accuracy")
plt.title("KNN: Train vs Test Accuracy")
plt.xticks(k_values)
plt.legend()
plt.grid()
plt.show()

print("K = 1 overfits the most because it memorizes the training data.")

# Question 3

print("\n========== QUESTION 3 ==========")

tree = DecisionTreeClassifier(max_depth=3, random_state=42)

scores_5 = cross_val_score(tree, X, y, cv=5)
scores_10 = cross_val_score(tree, X, y, cv=10)

print("\n5-Fold Cross Validation")
print("Mean Accuracy:", scores_5.mean())
print("Standard Deviation:", scores_5.std())

print("\n10-Fold Cross Validation")
print("Mean Accuracy:", scores_10.mean())
print("Standard Deviation:", scores_10.std())

# Question 4

print("\n========== QUESTION 4 ==========")

best_depth = 0
best_accuracy = 0

for depth in range(1, 11):
    tree = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    scores = cross_val_score(tree, X, y, cv=10)
    mean_accuracy = scores.mean()

    print(f"Depth {depth}: Accuracy = {mean_accuracy:.4f}")

    if mean_accuracy > best_accuracy:
        best_accuracy = mean_accuracy
        best_depth = depth

print("\nBest Tree Depth:", best_depth)
print("Best Cross-Validated Accuracy:", best_accuracy)

# Question 5 
print("\n========== QUESTION 5 ==========")

print("1. Training Set: Used to train the model and learn patterns.")
print("2. Validation Set: Used to tune hyperparameters and select the best model.")
print("3. Test Set: Used at the end to evaluate the final model on unseen data.")
