import kagglehub
import pandas as pd
import os
import joblib  # For saving the model
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Data
dataset_path = kagglehub.dataset_download("alexteboul/diabetes-health-indicators-dataset")
csv_file_path = os.path.join(dataset_path, 'diabetes_binary_health_indicators_BRFSS2015.csv')
df = pd.read_csv(csv_file_path)

# 2. Separate Features and Target
X = df.drop('Diabetes_binary', axis=1)
y = df['Diabetes_binary']

# 3. Split into Train (80%) and Test (20%)
# This line creates y_train, so it MUST come before calculating the ratio
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Calculate Ratio (Fixing the Class Imbalance)
# We count how many Healthy (0) vs Sick (1) people are in our training data
healthy_count = y_train.value_counts()[0]
sick_count = y_train.value_counts()[1]
ratio = float(healthy_count) / sick_count

# 5. Initialize and Train XGBoost with the Balancing Ratio
print(f"Training the model with balancing ratio: {ratio:.2f}...")
model = XGBClassifier(
    n_estimators=100, 
    learning_rate=0.1, 
    max_depth=5, 
    scale_pos_weight=ratio, # This makes the AI care more about the minority (Sick) class
    random_state=42
)
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
print("\n--- Improved Classification Report ---")
print(classification_report(y_test, y_pred))

# 7. Save the "Brain"
joblib.dump(model, 'diabetes_model.pkl')
print("\nSuccess! Model saved as 'diabetes_model.pkl'")