import pandas as pd
import numpy as np
import json
import xgboost as xgb
import joblib

print("=== STARTING ZILLOW MODEL TRAINING ===")

# 1. Load and process data (from your zillow_tf notebook)
print("Loading City_time_series.csv...")
df = pd.read_csv('zillow economics data/City_time_series.csv')
ds = df.replace(0, np.nan).ffill().bfill().fillna(0)
ds['Date'] = pd.to_datetime(ds['Date'])
ds['year'] = ds['Date'].dt.year
ds['month'] = ds['Date'].dt.month
ds['quarter'] = ds['Date'].dt.quarter
if 'MedianListingPrice_AllHomes' in ds.columns and 'ZHVI_AllHomes' in ds.columns:
    ds['List_to_Value_Ratio'] = ds['MedianListingPrice_AllHomes'] / ds['ZHVI_AllHomes'].replace(0, 1)
if 'Sale_Counts' in ds.columns and 'InventoryRaw_AllHomes' in ds.columns:
    ds['Months_of_Supply'] = ds['InventoryRaw_AllHomes'] / ds['Sale_Counts'].replace(0, 1)
if 'PctOfHomesIncreasingInValues_AllHomes' in ds.columns and 'PctOfHomesDecreasingInValues_AllHomes' in ds.columns:
    ds['Net_Value_Change'] = ds['PctOfHomesIncreasingInValues_AllHomes'] - ds['PctOfHomesDecreasingInValues_AllHomes']
ds = ds.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)
print("✅ Data Processed.")

# 2. Define features (from your zillow_tf notebook)
target_columns = ['ZHVI_AllHomes']
input_features = [col for col in ds.select_dtypes(include=[np.number]).columns if col not in target_columns and col != 'Date' and (ds[col] == 0).mean() < 0.85]

# 3. Split data (using the 200-row test set from your notebook)
X = ds[input_features]
y = ds[target_columns]
test_size = 200
X_train, X_test = X.iloc[:-test_size], X.iloc[-test_size:]
y_train, y_test = y.iloc[:-test_size], y.iloc[-test_size:]
print("✅ Data Split.")

# 4. Train XGBoost model (from your zillow_tf notebook)
print("🚂 Training XGBoost model...")
model = xgb.XGBRegressor(n_estimators=1000, early_stopping_rounds=50, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
print("✅ Model Trained.")

# 5. Save the model and features
joblib.dump(model, 'zillow_timeseries_model.pkl')
joblib.dump(input_features, 'zillow_features.pkl')
print("💾 Model and features saved as 'zillow_timeseries_model.pkl' and 'zillow_features.pkl'")
print("=== TRAINING COMPLETE ===")