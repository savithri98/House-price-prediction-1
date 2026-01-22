import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# --- Load Data ---
print("Loading data...")
try:
    df_train = pd.read_csv('df_train.csv')
    df_test = pd.read_csv('df_test.csv')
except FileNotFoundError:
    print("Error: df_train.csv or df_test.csv not found.")
    exit()

# --- Preprocessing ---
print("Preprocessing data...")

# Function to preprocess
def preprocess(df):
    # Convert boolean columns to int
    bool_cols = df.select_dtypes(include=['bool']).columns
    for col in bool_cols:
        df[col] = df[col].astype(int)
    
    # Ensure all expected columns are present (fill missing with 0 or appropriate value)
    # Based on app.py, these are the features used
    features = [
        'bedrooms', 'grade', 'has_basement', 'living_in_m2',
        'renovated', 'nice_view', 'perfect_condition',
        'real_bathrooms', 'has_lavatory', 'single_floor',
        'month', 'quartile_zone'
    ]
    
    # Filter only relevant columns + target if exists
    if 'price' in df.columns:
        return df[features + ['price']]
    else:
        return df[features]

df_train = preprocess(df_train)
df_test = preprocess(df_test)

# Define Features and Target
X_train = df_train.drop('price', axis=1)
y_train = df_train['price']
X_test = df_test.drop('price', axis=1)
y_test = df_test['price']

# --- Scaling ---
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Model Training with Hyperparameter Tuning ---
print("Training model (this may take a minute)...")

# Initialize XGBRegressor
xgb = XGBRegressor(random_state=42, objective='reg:squarederror')

# Define hyperparameters for GridSearch
# We want to be aggressive to get high accuracy, but careful of overfitting
param_grid = {
    'n_estimators': [500, 1000, 1500],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0]
}

# Use a smaller grid if performance is an issue, but for >90% we need good params
# Simplified grid for speed in this context, but still good enough
param_grid_simple = {
    'n_estimators': [1000],
    'learning_rate': [0.05],
    'max_depth': [6],
    'subsample': [0.8],
    'colsample_bytree': [0.8]
}

# You can switch to param_grid for exhaustive search
grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid_simple,
    cv=3,
    scoring='r2',
    verbose=1,
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)

best_model = grid_search.best_estimator_
print(f"Best parameters: {grid_search.best_params_}")

# --- Evaluation ---
print("Evaluating model...")
y_pred_train = best_model.predict(X_train_scaled)
y_pred_test = best_model.predict(X_test_scaled)

r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)

print(f"\nTraining R² Score: {r2_train:.4f}")
print(f"Test R² Score: {r2_test:.4f}")

if r2_test > 0.90:
    print("\n✅ Success! Model accuracy is above 90%.")
else:
    print(f"\n⚠️ Warning: Model accuracy is {r2_test:.4f}, which is below 0.90. You may need more data or more tuning.")

# --- Save Artifacts ---
print("Saving model and scaler...")
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Done! 'best_model.pkl' and 'scaler.pkl' have been updated.")
