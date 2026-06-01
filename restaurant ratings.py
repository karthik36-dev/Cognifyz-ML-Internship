
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')
 
 
df = pd.read_csv('Dataset .csv')
 
print("Dataset Shape:", df.shape)
print("\nFirst few rows:")
print(df.head())
print("\nColumn names:", df.columns.tolist())
 
 
# -------- PREPROCESSING --------
 
# drop rows where rating is 0 (unrated restaurants, not useful)
df = df[df['Aggregate rating'] != 0]
 
# check nulls
print("\nMissing values:\n", df.isnull().sum())
 
# fill missing cuisines with 'Unknown'
df['Cuisines'] = df['Cuisines'].fillna('Unknown')
 
# drop columns that wont help much
cols_to_drop = ['Restaurant ID', 'Restaurant Name', 'Address', 'Locality',
                'Locality Verbose', 'Rating color', 'Rating text']
 
# only drop if they exist in df
cols_to_drop = [c for c in cols_to_drop if c in df.columns]
df.drop(columns=cols_to_drop, inplace=True)
 
print("\nAfter dropping useless cols:", df.shape)
 
 
# encode yes/no columns
binary_cols = ['Has Table booking', 'Has Online delivery', 'Is delivering now', 'Switch to order menu']
for col in binary_cols:
    if col in df.columns:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
 
 
# label encode the rest of the categorical cols
le = LabelEncoder()
cat_cols = df.select_dtypes(include='object').columns.tolist()
 
print("\nEncoding these columns:", cat_cols)
 
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))
 
 
# final check
print("\nAny nulls left?", df.isnull().sum().sum())
print("Data types:\n", df.dtypes)
 
 
# -------- SPLIT --------
 
X = df.drop('Aggregate rating', axis=1)
y = df['Aggregate rating']
 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
 
print(f"\nTrain size: {X_train.shape}, Test size: {X_test.shape}")
 
 
# -------- MODELS --------
 
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
}
 
results = {}
 
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    results[name] = {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2}
    
    print(f"\n--- {name} ---")
    print(f"  MSE  : {mse:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")
 
 
# -------- FEATURE IMPORTANCE (Random Forest) --------
 
rf_model = models['Random Forest']
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)
 
print("\nTop features affecting restaurant ratings:")
print(importances.head(10))
 
plt.figure(figsize=(10, 6))
importances.head(10).plot(kind='bar', color='steelblue')
plt.title('Top 10 Features - Random Forest')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()
 
 
# -------- ACTUAL VS PREDICTED PLOT --------
 
best_preds = rf_model.predict(X_test)
 
plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_preds, alpha=0.4, color='coral', edgecolors='k', linewidths=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'b--', lw=2)
plt.xlabel('Actual Rating')
plt.ylabel('Predicted Rating')
plt.title('Actual vs Predicted - Random Forest')
plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=150)
plt.show()
 
 
# -------- SUMMARY --------
 
print("\n========== MODEL COMPARISON ==========")
results_df = pd.DataFrame(results).T
print(results_df.round(4))
print("\nBest model by R²:", results_df['R2'].idxmax())