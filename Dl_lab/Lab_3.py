
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.datasets import load_diabetes

# ==========================================
# HOUSE PRICE DATASET
# ==========================================

# Example dataset
data = {
    "area": [1000, 1200, 1500, 1800, 2000, 2200,
             2500, 2800, 3000, 3200, 3500, 3800],
    "bedrooms": [2, 2, 3, 3, 3, 4,
                 4, 4, 5, 5, 5, 6],
    "age": [15, 10, 8, 12, 5, 7,
            10, 6, 4, 8, 3, 2],
    "price": [200000, 240000, 300000, 350000,
              400000, 440000, 500000, 550000,
              600000, 640000, 700000, 760000]
}

df = pd.DataFrame(data)

X = df[["area", "bedrooms", "age"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# ==========================================
# 1. SINGLE FEATURE VS THREE FEATURES
# ==========================================

print("========== QUESTION 1 ==========")

# Single feature: area
single_model = LinearRegression()
single_model.fit(X_train[["area"]], y_train)

single_predictions = single_model.predict(X_test[["area"]])
single_r2 = r2_score(y_test, single_predictions)

# Three features
model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
three_r2 = r2_score(y_test, predictions)

print("Single feature R2:", single_r2)
print("Three feature R2:", three_r2)


# ==========================================
# 2. MAE, RMSE AND R2
# ==========================================

print("\n========== QUESTION 2 ==========")

# Training predictions
train_predictions = model.predict(X_train)

# Testing predictions
test_predictions = model.predict(X_test)

# Training metrics
print("\nTraining Metrics:")
print("MAE:", mean_absolute_error(y_train, train_predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_train, train_predictions)))
print("R2:", r2_score(y_train, train_predictions))

# Testing metrics
print("\nTesting Metrics:")
print("MAE:", mean_absolute_error(y_test, test_predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, test_predictions)))
print("R2:", r2_score(y_test, test_predictions))


# ==========================================
# 3. PREDICT HOUSE PRICE
# ==========================================

print("\n========== QUESTION 3 ==========")

new_house = pd.DataFrame({
    "area": [1500],
    "bedrooms": [3],
    "age": [10]
})

predicted_price = model.predict(new_house)

print("Predicted house price:", predicted_price[0])


# ==========================================
# 4. GRADIENT DESCENT WITH DIFFERENT LR
# ==========================================

print("\n========== QUESTION 4 ==========")

# Simple gradient descent for y = 2x
x = np.array([1, 2, 3, 4, 5], dtype=float)
y = 2 * x

def gradient_descent(lr, epochs=100):
    w = 0.0
    b = 0.0
    losses = []

    for i in range(epochs):
        y_pred = w * x + b

        loss = np.mean((y_pred - y) ** 2)
        losses.append(loss)

        dw = (2 / len(x)) * np.sum((y_pred - y) * x)
        db = (2 / len(x)) * np.sum(y_pred - y)

        w = w - lr * dw
        b = b - lr * db

    return w, b, losses


# Learning rate = 0.5
w1, b1, loss1 = gradient_descent(0.5)

# Learning rate = 0.001
w2, b2, loss2 = gradient_descent(0.001)

print("LR = 0.5")
print("Final loss:", loss1[-1])

print("\nLR = 0.001")
print("Final loss:", loss2[-1])


# ==========================================
# 5. DIABETES DATASET
# ==========================================

print("\n========== QUESTION 5 ==========")

X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

diabetes_model = LinearRegression()
diabetes_model.fit(X_train, y_train)

y_pred = diabetes_model.predict(X_test)

print("Diabetes dataset shape:", X.shape)
print("Test R2:", r2_score(y_test, y_pred))
