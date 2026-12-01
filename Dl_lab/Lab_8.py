
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Breast Cancer Dataset
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Question 1

print("\n========== QUESTION 1 ==========")

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, random_state=42)
    ),

    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    )
}

for name, model in models.items():
    model.fit(X_train, y_train)

    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)

    print(f"\n{name}")
    print("Train Accuracy:", train_accuracy)
    print("Test Accuracy:", test_accuracy)

# Question 2

print("\n========== QUESTION 2 ==========")

logistic_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42)
)

logistic_pipeline.fit(X_train, y_train)

# Save complete pipeline
joblib.dump(logistic_pipeline, "logistic_pipeline.pkl")

print("Pipeline saved successfully.")

# Load pipeline into a new variable
loaded_model = joblib.load("logistic_pipeline.pkl")

# Check test accuracy
loaded_accuracy = loaded_model.score(X_test, y_test)

print("Loaded Model Test Accuracy:", loaded_accuracy)

# Question 3

print("\n========== QUESTION 3 ==========")

digits = load_digits()
X_digits = digits.data
y_digits = digits.target

X_train_digits, X_test_digits, y_train_digits, y_test_digits = train_test_split(
    X_digits,
    y_digits,
    test_size=0.2,
    random_state=42,
    stratify=y_digits
)

# Scale digits data
digits_scaler = StandardScaler()

X_train_digits = digits_scaler.fit_transform(X_train_digits)
X_test_digits = digits_scaler.transform(X_test_digits)

mlp = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    max_iter=300,
    random_state=42
)

mlp.fit(X_train_digits, y_train_digits)

print("MLP Test Accuracy:", mlp.score(X_test_digits, y_test_digits))

print("\nShapes of Weight Matrices:")

for i, weights in enumerate(mlp.coefs_):
    print(f"Weight Matrix {i + 1}: {weights.shape}")

# Question 4

print("\n========== QUESTION 4 ==========")

mlp_20 = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    max_iter=20,
    random_state=42
)

mlp_300 = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    max_iter=300,
    random_state=42
)

mlp_20.fit(X_train_digits, y_train_digits)
mlp_300.fit(X_train_digits, y_train_digits)

accuracy_20 = mlp_20.score(X_test_digits, y_test_digits)
accuracy_300 = mlp_300.score(X_test_digits, y_test_digits)

print("Accuracy with max_iter=20:", accuracy_20)
print("Accuracy with max_iter=300:", accuracy_300)

print("""
Explanation:
A low max_iter may stop training before the model converges.
A higher max_iter gives the model more opportunities to learn.
ConvergenceWarning means the maximum iterations were reached
before the optimization process converged.
""")

# Question 5

print("\n========== QUESTION 5 ==========")

learning_rates = [0.0001, 0.001, 0.01]

plt.figure(figsize=(10, 6))

for lr in learning_rates:

    mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        max_iter=300,
        learning_rate_init=lr,
        random_state=42
    )

    mlp.fit(X_train_digits, y_train_digits)

    plt.plot(
        mlp.loss_curve_,
        label=f"Learning Rate = {lr}"
    )

    print(f"\nLearning Rate: {lr}")
    print("Final Loss:", mlp.loss_)
    print("Iterations:", mlp.n_iter_)
    print("Test Accuracy:", mlp.score(X_test_digits, y_test_digits))


plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("MLP Loss Curves for Different Learning Rates")
plt.legend()
plt.grid()
plt.show()


print("\n========== ALL QUESTIONS COMPLETED ==========")
