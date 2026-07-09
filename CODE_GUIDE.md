# 🧩 Step-by-Step Code Guide: Salary Prediction Pipeline

This guide walks through the code of the **Salary Prediction using Ensemble Learning** notebook, starting from **outlier handling** onward (data loading, cleaning, and EDA sections are covered in the README and skipped here for brevity).

---

## Step 1: Handling Outliers

```python
for col in numeric_col:
    # Calculate Q1 (25th percentile) and Q3 (75th percentile) for the column
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    # Calculate the Interquartile Range (IQR)
    IQR = Q3 - Q1

    # Define lower and upper bounds for outlier detection using the IQR method
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Ensure lower bound is not negative if the data cannot go below zero
    if lower_bound < 0:
        lower_bound = 0

    # This replaces values below the lower_bound with lower_bound, and above upper_bound with upper_bound
    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

display(df[numeric_col].describe())
```

**What's happening:**
- The code loops through every column listed in `numeric_col` (all numeric features in the dataset).
- For each column, it calculates **Q1** (25th percentile) and **Q3** (75th percentile), then finds the **IQR (Interquartile Range)** = `Q3 - Q1`. This is a standard statistical method to measure the spread of the middle 50% of the data.
- It defines outlier boundaries using the classic **1.5 × IQR rule**:
  - `lower_bound = Q1 - 1.5 * IQR`
  - `upper_bound = Q3 + 1.5 * IQR`
- Since some features (like age or experience) can't logically be negative, the code forces `lower_bound` to `0` if it would otherwise be negative.
- `.clip()` then **caps** any values outside these bounds — instead of deleting outlier rows, extreme values are pulled in to the nearest boundary. This keeps the dataset size intact while reducing the influence of extreme values.
- Finally, `display(df[numeric_col].describe())` prints summary statistics so you can confirm the outliers have been capped (e.g., check that `min`/`max` values now look more reasonable).

> 💡 **Why cap instead of drop?** With 400,000 rows, dropping outliers risks losing valid data. Capping preserves every row while limiting the effect of extreme values on the model.

---

## Step 2: One-Hot Encoding Categorical Features

```python
print(f"Original DataFrame shape: {df.shape}")

# Apply one-hot encoding to categorical columns
# 'drop_first=True' prevents multicollinearity by dropping the first category column for each feature
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print(f"New DataFrame shape after one-hot encoding: {df_encoded.shape}")

display(df_encoded.head())
```

**What's happening:**
- Machine learning models can't work with text categories (e.g., `"Male"`, `"Female"`, `"Bachelor's"`, `"Master's"`) directly — they need numbers.
- `pd.get_dummies()` converts each categorical column into multiple new **binary (0/1) columns**, one per category. This is called **one-hot encoding**.
- `drop_first=True` drops one category per feature to avoid **multicollinearity** (redundant, perfectly correlated columns) — a common problem for linear models.
- The `print` statements before and after show how the shape (number of columns) grows, since each category becomes its own column.
- `df_encoded.head()` displays the first few rows so you can visually confirm the new binary columns were created correctly.

---

## Step 3: Standardization (Feature Scaling)

```python
from sklearn.preprocessing import StandardScaler

# Identify numerical columns in the encoded DataFrame
# These are the columns from 'numeric_cols' that are still present

scaled_numeric_col = [col for col in numeric_col if col in df_encoded.columns]

scaler = StandardScaler()

# Apply scaling to the numerical columns in df_encoded
# fit_transform calculates the mean and standard deviation and then applies the scaling

df_encoded[scaled_numeric_col] = scaler.fit_transform(df_encoded[scaled_numeric_col])

print("Numerical features scaled successfully.")
display(df_encoded[scaled_numeric_col].describe())
```

**What's happening:**
- `StandardScaler` rescales numeric features so they all have a **mean of 0** and a **standard deviation of 1**. This is important because features like `age` (range ~20–60) and `stock_options_value` (range in the thousands) are on very different scales, which can bias some models.
- `scaled_numeric_col` filters `numeric_col` down to only the columns that still exist in `df_encoded` (since `base_salary`, the target, is handled separately later).
- `scaler.fit_transform()` does two things at once: **fits** the scaler (calculates each column's mean and standard deviation) and **transforms** the data (applies the scaling formula: `(x - mean) / std`).
- The final `display()` confirms scaling worked — you should see means close to `0` and standard deviations close to `1`.

> ⚠️ **Note:** The `scaler` object is saved later (Step 8) so that any *new* data fed into the model in the future is scaled the exact same way.

---

## Step 4: Splitting Data into Training and Testing Sets

```python
from sklearn.model_selection import train_test_split

# Separate features (X) and target (y)
X = df_encoded.drop('base_salary', axis=1)
y = df_encoded['base_salary']

# Split the data into training and testing sets
# Using a 80/20 split and a random state for reproducibility
# 'random_state' ensures that the split is the same every time the code is run
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Shape of X_train: {X_train.shape}")
print(f"Shape of X_test: {X_test.shape}")
print(f"Shape of y_train: {y_train.shape}")
print(f"Shape of y_test: {y_test.shape}")
```

**What's happening:**
- `X` holds all the **input features** (everything except `base_salary`), and `y` holds the **target variable** (`base_salary`) that the model will learn to predict.
- `train_test_split()` randomly divides the data into:
  - **80% training data** (`X_train`, `y_train`) — used to teach the model.
  - **20% testing data** (`X_test`, `y_test`) — held back to evaluate how well the model performs on unseen data.
- `random_state=42` is a fixed "seed" that makes the random split **reproducible** — running the code again will always produce the same split.
- The `print` statements confirm the resulting shapes (row/column counts) of each set.

---

## Step 5: Training the Random Forest Regressor

```python
from sklearn.ensemble import RandomForestRegressor
import time

# Initialize the Random Forest Regressor model
# Using a reasonable number of estimators and random_state for reproducibility
# 'n_estimators' is the number of trees in the forest
# 'random_state' seeds the random number generator for reproducibility

# 'n_jobs=-1' uses all available CPU cores for parallel processing, speeding up training

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) # n_jobs=-1 uses all available processors

print("Training Random Forest Regressor...")
start_time = time.time()

model.fit(X_train, y_train)

end_time = time.time()
print(f"Model training completed in {end_time - start_time:.2f} seconds.")
```

**What's happening:**
- A **Random Forest Regressor** is an *ensemble* model — it builds many individual decision trees and averages their predictions, which usually improves accuracy and reduces overfitting compared to a single tree.
- `n_estimators=100` means the forest is made up of **100 decision trees**.
- `random_state=42` again ensures reproducible results.
- `n_jobs=-1` tells scikit-learn to use **all available CPU cores**, speeding up training on large datasets like this one (400,000 rows).
- `model.fit(X_train, y_train)` is where the actual training happens — the model learns patterns between the input features and `base_salary`.
- The `time` module measures how long training takes, which is printed at the end (this model took ~19 minutes in the original run).

---

## Step 6: Training the Linear Regression Baseline

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import time

# Initialize the Linear Regression model
linear_model = LinearRegression()

print("Training Linear Regression model...")
start_time_lr = time.time()

linear_model.fit(X_train, y_train)

end_time_lr = time.time()
print(f"Linear Regression model training completed in {end_time_lr - start_time_lr:.2f} seconds.")

# Make predictions on the test set
y_pred_lr = linear_model.predict(X_test)

# Calculate evaluation metrics for Linear Regression
mae_lr = mean_absolute_error(y_test, y_pred_lr)
mse_lr = mean_squared_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mse_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print(f"\nLinear Regression Model Evaluation on Test Set:")
print(f"Mean Absolute Error (MAE): {mae_lr:.4f}")
print(f"Mean Squared Error (MSE): {mse_lr:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse_lr:.4f}")
print(f"R-squared (R2): {r2_lr:.4f}")
```

**What's happening:**
- **Linear Regression** is a simpler baseline model — it tries to fit a straight-line relationship between the features and `base_salary`.
- `linear_model.fit(X_train, y_train)` trains the model, and training time is measured the same way as before (this one takes only a few seconds, since it's far less computationally intensive than a forest of 100 trees).
- `linear_model.predict(X_test)` generates salary predictions for the unseen test data.
- Four metrics are calculated to judge accuracy:
  - **MAE (Mean Absolute Error):** average absolute difference between predicted and actual salary.
  - **MSE (Mean Squared Error):** average squared difference — penalizes larger errors more heavily.
  - **RMSE (Root Mean Squared Error):** square root of MSE, back in the same units as salary, easier to interpret.
  - **R-squared (R²):** proportion of the variance in salary that the model explains (closer to 1 = better fit).

---

## Step 7: Evaluating the Random Forest Model

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Making predictions on the test set...")


y_pred = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse) # Root Mean Squared Error
r2 = r2_score(y_test, y_pred)

print(f"\nModel Evaluation on Test Set:")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared (R2): {r2:.4f}")
```

**What's happening:**
- This mirrors Step 6, but evaluates the **Random Forest model** instead of Linear Regression.
- `model.predict(X_test)` generates salary predictions using the trained forest.
- The same four metrics (MAE, MSE, RMSE, R²) are calculated so the two models can be **compared fairly** on identical test data in the next step.

---

## Step 8: Comparing the Two Models

```python
model_comparison = pd.DataFrame({
    'Model': ['Random Forest Regressor', 'Linear Regression'],
    'MAE': [mae, mae_lr],
    'MSE': [mse, mse_lr],
    'RMSE': [rmse, rmse_lr],
    'R-squared': [r2, r2_lr]
})

display(model_comparison.round(4))

# Determine the better model based on R-squared (higher is better)
# If R-squared is the same, compare MAE (lower is better)
if r2 > r2_lr:
    better_model = 'Random Forest Regressor'
elif r2_lr > r2:
    better_model = 'Linear Regression'
elif mae < mae_lr:
    better_model = 'Random Forest Regressor'
elif mae_lr < mae:
    better_model = 'Linear Regression'
else:
    better_model = 'Both models performed similarly'

print(f"\nBased on the evaluation metrics, the '{better_model}' performed better or similarly.")
```

**What's happening:**
- A summary table (`model_comparison`) is built using `pd.DataFrame()`, placing both models' MAE, MSE, RMSE, and R² side by side for easy comparison.
- `display(model_comparison.round(4))` rounds the numbers to 4 decimal places for a clean, readable table.
- The `if/elif/else` block programmatically decides the **better model**:
  - First, it checks which model has the higher **R²** (better explanatory power).
  - If R² is tied, it falls back to comparing **MAE** (lower error = better).
  - If both are tied, it labels the result as "similar performance."
- The final `print` statement announces the winner in plain language.

---

## Step 9: Saving the Trained Model and Scaler

```python
import joblib

# Define file paths to save the model and scaler
model_filename = 'random_forest_salary_model.joblib'
scaler_filename = 'standard_scaler.joblib'

# Save the trained model using joblib for persistent storage
# This allows reloading the model later without retraining
joblib.dump(model, model_filename)
print(f"Trained model saved as '{model_filename}'")

# Save the scaler similarly, as it's needed to preprocess new data consistently
joblib.dump(scaler, scaler_filename)
print(f"StandardScaler saved as '{scaler_filename}'")

print("\nYour model is now trained and saved. You can load it in your frontend application to make predictions on new data.")
```

**What's happening:**
- `joblib` is a library optimized for efficiently saving/loading Python objects that contain large NumPy arrays — a common choice for scikit-learn models.
- `joblib.dump(model, model_filename)` serializes the trained **Random Forest model** to disk as `random_forest_salary_model.joblib`, so it doesn't need to be retrained every time it's used.
- `joblib.dump(scaler, scaler_filename)` saves the **StandardScaler** object too — this is essential because any new data given to the model later must be scaled using the *exact same* mean/standard deviation values learned during training.
- The final print statement confirms both files are saved and ready to be loaded into another application (e.g., a web app or API) for making live predictions.

---

## ✅ Summary

By the end of this pipeline:
- Outliers were capped instead of removed, preserving all 400,000 rows.
- Categorical data was one-hot encoded and numeric data was standardized.
- Data was split 80/20 into training and testing sets.
- Two models were trained and evaluated: **Random Forest Regressor** (R² ≈ 0.8583) and **Linear Regression** (R² ≈ 0.8109).
- The Random Forest model was selected as the better performer and saved, along with the scaler, for deployment.
