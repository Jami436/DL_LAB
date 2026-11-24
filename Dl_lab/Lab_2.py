
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# ==========================================
# 1. WINE DATASET SPLIT (75% / 25%)
# ==========================================

wine = load_wine()

X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("========== QUESTION 1 ==========")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("Training class counts:", np.bincount(y_train))
print("Testing class counts:", np.bincount(y_test))


# ==========================================
# 2. STANDARD SCALER
# ==========================================

print("\n========== QUESTION 2 ==========")

scaler = StandardScaler()

# Fit only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using the same scaler
X_test_scaled = scaler.transform(X_test)

print("Training means:")
print(X_train_scaled.mean(axis=0))

print("Testing means:")
print(X_test_scaled.mean(axis=0))

# Verify training means are approximately zero
print("Are training means approximately zero?",
      np.allclose(X_train_scaled.mean(axis=0), 0))


# ==========================================
# 3. MIN MAX SCALER
# ==========================================

print("\n========== QUESTION 3 ==========")

data = np.array([
    [1, 10],
    [2, 20],
    [3, 30]
])

minmax = MinMaxScaler()

scaled_data = minmax.fit_transform(data)

print("Scaled data:")
print(scaled_data)

print("Data minimum:")
print(minmax.data_min_)


# ==========================================
# 4. SIMPLE IMPUTER (FILL NaN WITH MEAN)
# ==========================================

print("\n========== QUESTION 4 ==========")

df = pd.DataFrame({
    "Marks": [80, 90, np.nan, 70, np.nan, 60]
})

print("Original DataFrame:")
print(df)

imputer = SimpleImputer(strategy="mean")

df[["Marks"]] = imputer.fit_transform(df[["Marks"]])

print("\nDataFrame after mean imputation:")
print(df)

print("Calculated mean:", imputer.statistics_[0])


# ==========================================
# 5. ONE HOT ENCODING
# ==========================================

print("\n========== QUESTION 5 ==========")

colors = pd.DataFrame({
    "colour": ["red", "green", "blue", "red"]
})

encoder = OneHotEncoder(sparse_output=False)

encoded_data = encoder.fit_transform(colors[["colour"]])

print("One-hot encoded data:")
print(encoded_data)

print("Feature names:")
print(encoder.get_feature_names_out(["colour"]))
