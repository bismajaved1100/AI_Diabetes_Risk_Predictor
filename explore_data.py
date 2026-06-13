import kagglehub
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# 1. This downloads the dataset and returns the folder path
dataset_path = kagglehub.dataset_download("alexteboul/diabetes-health-indicators-dataset")

# 2. Identify the specific CSV file in that folder
# For this dataset, the file is usually named 'diabetes_binary_health_indicators_BRFSS2015.csv'
csv_file_path = os.path.join(dataset_path, 'diabetes_binary_health_indicators_BRFSS2015.csv')

print(f"Loading file from: {csv_file_path}")

# 3. Load the data using the dynamic path
df = pd.read_csv(csv_file_path)

# --- Now the rest of your exploration code ---

# Check for missing values
print("\nMissing values per column:\n", df.isnull().sum())

# Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=False, cmap='coolwarm') 
plt.title("Feature Correlation Heatmap")
plt.show()