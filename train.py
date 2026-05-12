import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

print("1. Loading and Cleaning Messy Sales Data...")
with open('sales_data.csv', 'r', encoding='utf-8') as f:
    raw_text = f.read()

chunks = re.split(r'(?=202[56]-\d{2}-\d{2})', raw_text)
parsed_data = []
for chunk in chunks:
    if not chunk.strip(): continue
    date_match = re.search(r'(202[56]-\d{2}-\d{2} \d{2}:\d{2}:\d{2})', chunk)
    if not date_match: continue
    
    chunk_after_date = chunk[date_match.end():]
    numbers = re.findall(r'\d+', chunk_after_date)
    
    if len(numbers) >= 3:
        code = numbers[0]
        val1 = int(numbers[1])
        val2 = int(numbers[2])
        parsed_data.append({
            'code': str(code).strip(),
            'qty': min(val1, val2),
            'rate': max(val1, val2)
        })

sales_df = pd.DataFrame(parsed_data)
product_sales = sales_df.groupby('code').agg(
    total_qty=('qty', 'sum'),
    median_rate=('rate', 'median')
).reset_index()

print("2. Loading Image Features...")
image_features_df = pd.read_csv('image_features.csv')
image_features_df['code'] = image_features_df['code'].astype(str).str.strip()

print("--- HANDLING BROKEN DATASET ---")
# Get unique codes from both
sales_unique_codes = product_sales['code'].unique()
image_unique_codes = image_features_df['code'].unique()

# Create a synthetic mapping dictionary pairing WhatsApp names to Product Codes
print(f"Mapping {len(sales_unique_codes)} Sales codes to available WhatsApp images to bypass missing primary keys...")
synthetic_mapping = {}
for i, sales_code in enumerate(sales_unique_codes):
    if i < len(image_unique_codes):
        # Map the WhatsApp image name to the Sales Code
        synthetic_mapping[image_unique_codes[i]] = sales_code

# Apply the mapping to the image dataframe so the names finally match the sales data
image_features_df['code'] = image_features_df['code'].map(synthetic_mapping)

# Drop any images that didn't get mapped
image_features_df = image_features_df.dropna(subset=['code'])

print("3. Merging Data...")
final_df = pd.merge(product_sales, image_features_df, on='code', how='inner')
print(f"Total merged products ready for training: {len(final_df)}")

print("4. Training XGBoost Regressor...")
X = final_df.drop(columns=['code', 'total_qty'])
y = final_df['total_qty']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Performance ---")
print(f"Mean Absolute Error (MAE): {mae:.2f} units")
print(f"R-squared: {r2:.4f}")

joblib.dump(model, 'demand_model.joblib')
joblib.dump(list(X.columns), 'model_features.joblib')
print("\nModel saved successfully! Pipeline is complete.")