# 💵 Salary Prediction using Ensemble Learning

A machine learning project that predicts employee `base_salary` from a dataset of employee attributes and compensation details, comparing a **Random Forest Regressor** against a **Linear Regression** baseline.

## About

This notebook builds an end-to-end pipeline to predict base salary using a comprehensive employee dataset. It walks through data loading, cleaning, feature engineering, exploratory data analysis (EDA), model training, evaluation, and model persistence for deployment.

## Dataset

- **Size:** 400,000 records × 36 columns
- **Content:** Employee attributes (age, years of experience, years at company, team size, performance rating, etc.) and compensation details (bonus percentage, stock options value, base salary, total compensation, etc.)
- **Target variable:** `base_salary`
- **Dataset Link:** `https://drive.google.com/file/d/15p3C6keUg3ouP5HHWgaUbu32TrqeBmhI/view?usp=drivesdk`

## Project Pipeline

1. **Data Loading and Initial Exploration** — Load the dataset into a pandas DataFrame and inspect its structure, size, and summary statistics.
2. **Missing Value Handling** — Identify and address missing values.
3. **Data Cleaning, Feature Selection & Feature Engineering** — Clean the data and engineer relevant features.
4. **Handling Outliers** — Cap outliers in numerical features.
5. **Exploratory Data Analysis (EDA)** — Dataframe-based and diagram-based insights into the data.
6. **Feature Preprocessing** — One-hot encode categorical features and standardize numerical features.
7. **Train/Test Split** — Split the data into training and testing sets.
8. **Model Training & Evaluation**
   - Random Forest Regressor
   - Linear Regression (baseline)
   - Evaluation via MAE, MSE, RMSE, and R-squared
   - Side-by-side model comparison
9. **Model Persistence** — Save the trained model and scaler with `joblib` for later use in a deployment/frontend application.

## Results

| Model | MAE | MSE | RMSE | R-squared | Training Time |
|---|---|---|---|---|---|
| Random Forest Regressor | 0.2585 | 0.1412 | 0.3758 | **0.8583** | ~1135.77s (~19 min) |
| Linear Regression | 0.3183 | 0.1885 | 0.4342 | 0.8109 | ~3.98s |

**Random Forest Regressor** performed best overall, explaining ~85.8% of the variance in `base_salary`, but took roughly 285x longer to train than Linear Regression. Linear Regression remains a fast, interpretable baseline when training speed or simplicity matters more than the ~5-point R² gain.

The trained Random Forest model and the `StandardScaler` are saved as:
- `random_forest_salary_model.joblib`
- `standard_scaler.joblib`

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
joblib
```

Install with:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

## Usage

1. Place your dataset (e.g. `prediction_datset_new.csv`) in the working directory and update the file path in the notebook if needed.
2. Run the notebook cells sequentially — from data loading through model training and saving.
3. Once trained, load the saved model and scaler to make predictions on new data:

```python
import joblib

model = joblib.load('random_forest_salary_model.joblib')
scaler = joblib.load('standard_scaler.joblib')

# Preprocess new data the same way as training data, then:
predictions = model.predict(scaler.transform(new_data))
```

## Notes

- This notebook was originally developed in Google Colab.
- File paths (e.g. `/content/...`) may need to be updated if running locally or in a different environment.
