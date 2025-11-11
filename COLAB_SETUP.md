# Google Colab Setup and Execution Guide

## 🚀 Quick Setup for Google Colab

### Step 1: Open Google Colab
1. Go to [Google Colab](https://colab.research.google.com/)
2. Sign in with your Google account
3. Create a new notebook

### Step 2: Install Required Packages
Copy and paste this code block into the first cell:

```python
# Install all required packages
!pip install pandas numpy matplotlib seaborn plotly scikit-learn xgboost lightgbm catboost imbalanced-learn shap category_encoders optuna

# Import verification
try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import plotly.express as px
    import sklearn
    import xgboost
    import lightgbm
    import catboost
    print("✅ All packages installed successfully!")
except ImportError as e:
    print(f"❌ Import error: {e}")
```

### Step 3: Upload Datasets

```python
# Method 1: Direct file upload
from google.colab import files
import os

print("📁 Upload your datasets:")
uploaded = files.upload()

# List uploaded files
print("Uploaded files:", list(uploaded.keys()))
```

```python
# Method 2: Google Drive integration (recommended for large files)
from google.colab import drive
import os

# Mount Google Drive
drive.mount('/content/drive')

# Access files from your Google Drive
# Place your datasets in Google Drive and update the path
blinkit_path = '/content/drive/MyDrive/mlproject/blinkit_retail.csv'
cancer_path = '/content/drive/MyDrive/mlproject/Sample_Synthetic_Colorectal_Cancer_Global_Dataset.csv'

# Verify files exist
if os.path.exists(blinkit_path):
    print("✅ Blinkit dataset found")
else:
    print("❌ Blinkit dataset not found")
    
if os.path.exists(cancer_path):
    print("✅ Cancer dataset found") 
else:
    print("❌ Cancer dataset not found")
```

## 📊 Running the Blinkit Retail Analysis

### Complete Notebook Code for Colab:

```python
# ======================================
# BLINKIT RETAIL ANALYSIS - GOOGLE COLAB
# ======================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb

print("🚀 Starting Blinkit Retail Analysis...")

# 2. Load Data
# Update this path based on your upload method
df = pd.read_csv('blinkit_retail.csv')  # If uploaded directly
# df = pd.read_csv('/content/drive/MyDrive/mlproject/blinkit_retail.csv')  # If using Google Drive

print(f"📊 Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")

# 3. Data Preprocessing
def preprocess_data(df):
    df_clean = df.copy()
    
    # Clean price columns
    df_clean['Price_discount'] = df_clean['Price_discount'].str.replace('₹ ', '').str.replace(',', '').astype(float)
    df_clean['Price_original'] = df_clean['Price_original'].str.replace('₹ ', '').str.replace(',', '').astype(float)
    
    # Create features
    df_clean['Discount_Percentage'] = ((df_clean['Price_original'] - df_clean['Price_discount']) / df_clean['Price_original']) * 100
    
    # Convert date
    df_clean['Date'] = pd.to_datetime(df_clean['Date'], format='%Y%m%d')
    df_clean['Month'] = df_clean['Date'].dt.month
    df_clean['Day'] = df_clean['Date'].dt.day
    df_clean['DayOfWeek'] = df_clean['Date'].dt.dayofweek
    
    # Extract categories
    def get_category(title):
        title = str(title).lower()
        if any(word in title for word in ['tomato', 'tamatar']):
            return 'Tomatoes'
        elif any(word in title for word in ['onion', 'pyaz']):
            return 'Onions'
        elif any(word in title for word in ['potato', 'aloo']):
            return 'Potatoes'
        elif any(word in title for word in ['carrot', 'gajar']):
            return 'Carrots'
        elif any(word in title for word in ['mushroom']):
            return 'Mushrooms'
        elif any(word in title for word in ['combo']):
            return 'Combo/Mix'
        else:
            return 'Other'
    
    df_clean['Category'] = df_clean['Title'].apply(get_category)
    
    return df_clean

# Process data
df_processed = preprocess_data(df)
print("✅ Data preprocessing completed")

# 4. Exploratory Data Analysis
print("\n📈 Creating visualizations...")

# Price distribution
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.hist(df_processed['Price_original'], bins=50, alpha=0.7)
plt.title('Original Price Distribution')
plt.xlabel('Price (₹)')

plt.subplot(1, 3, 2)
plt.hist(df_processed['Discount_Percentage'], bins=30, alpha=0.7, color='orange')
plt.title('Discount % Distribution')
plt.xlabel('Discount %')

plt.subplot(1, 3, 3)
df_processed['Category'].value_counts().plot(kind='bar')
plt.title('Category Distribution')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Category analysis
print("\n📊 Category-wise Analysis:")
category_stats = df_processed.groupby('Category').agg({
    'Price_original': ['mean', 'count'],
    'Discount_Percentage': 'mean'
}).round(2)
print(category_stats)

# 5. Machine Learning Models
print("\n🤖 Training ML models...")

# Prepare features
feature_cols = ['Month', 'Day', 'DayOfWeek']
categorical_cols = ['Category', 'Place']

# Create feature matrix
X = df_processed[feature_cols].copy()

# Add categorical features
for col in categorical_cols:
    if col in df_processed.columns:
        dummies = pd.get_dummies(df_processed[col], prefix=col, drop_first=True)
        X = pd.concat([X, dummies], axis=1)

y = df_processed['Price_original']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features for linear models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42),
    'LightGBM': lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
}

results = {}

for name, model in models.items():
    print(f"Training {name}...")
    
    if name in ['Linear Regression', 'Ridge Regression']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}
    print(f"  RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.3f}")

# 6. Results Summary
print("\n🏆 Model Performance Summary:")
results_df = pd.DataFrame(results).T
print(results_df.round(3).sort_values('R2', ascending=False))

# Best model
best_model = results_df['R2'].idxmax()
best_score = results_df.loc[best_model, 'R2']
print(f"\n🥇 Best Model: {best_model} (R² = {best_score:.3f})")

# 7. Business Insights
print("\n💼 Business Insights:")
print("=" * 50)

# Average prices by category
avg_prices = df_processed.groupby('Category')['Price_original'].mean().sort_values(ascending=False)
print("\nAverage Price by Category:")
for category, price in avg_prices.head().items():
    print(f"  {category}: ₹{price:.2f}")

# Discount patterns
discount_by_category = df_processed.groupby('Category')['Discount_Percentage'].mean().sort_values(ascending=False)
print("\nAverage Discount by Category:")
for category, discount in discount_by_category.head().items():
    print(f"  {category}: {discount:.1f}%")

# Monthly trends
monthly_avg = df_processed.groupby('Month')['Price_original'].mean()
peak_month = monthly_avg.idxmax()
low_month = monthly_avg.idxmin()
print(f"\nSeasonal Trends:")
print(f"  Highest prices: Month {peak_month} (₹{monthly_avg[peak_month]:.2f})")
print(f"  Lowest prices: Month {low_month} (₹{monthly_avg[low_month]:.2f})")

print("\n✅ Blinkit Analysis Complete!")
```

## 🏥 Running the Healthcare Analysis

### Complete Notebook Code for Colab:

```python
# ==========================================
# COLORECTAL CANCER ANALYSIS - GOOGLE COLAB
# ==========================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb

print("🏥 Starting Colorectal Cancer Analysis...")

# 2. Load Data
# Update path based on your upload method
df = pd.read_csv('Sample_Synthetic_Colorectal_Cancer_Global_Dataset.csv')
# df = pd.read_csv('/content/drive/MyDrive/mlproject/Sample_Synthetic_Colorectal_Cancer_Global_Dataset.csv')

print(f"📊 Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# 3. Data Preprocessing
def preprocess_cancer_data(df):
    df_clean = df.copy()
    
    # Convert binary columns
    binary_cols = ['Gender', 'Family_History', 'Smoking_History', 'Alcohol_Consumption', 
                   'Diabetes', 'Inflammatory_Bowel_Disease', 'Genetic_Mutation', 
                   'Early_Detection', 'Survival_5_years', 'Mortality', 'Urban_or_Rural']
    
    for col in binary_cols:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].map({'Yes': 1, 'No': 0, 'M': 1, 'F': 0, 
                                               'Urban': 1, 'Rural': 0})
    
    # Create risk scores
    df_clean['BMI_Score'] = df_clean['Obesity_BMI'].map({'Normal': 0, 'Overweight': 1, 'Obese': 2})
    df_clean['Diet_Score'] = df_clean['Diet_Risk'].map({'Low': 0, 'Moderate': 1, 'High': 2})
    df_clean['Activity_Score'] = df_clean['Physical_Activity'].map({'Low': 0, 'Moderate': 1, 'High': 2})
    
    # Composite risk score
    df_clean['Risk_Score'] = (
        df_clean['Family_History'] * 2 +
        df_clean['Smoking_History'] * 1.5 +
        df_clean['Genetic_Mutation'] * 2.5 +
        df_clean['BMI_Score'] * 1.3 +
        df_clean['Diet_Score'] * 1.1
    )
    
    return df_clean

# Process data
df_processed = preprocess_cancer_data(df)
print("✅ Data preprocessing completed")

# 4. Exploratory Data Analysis
print("\n📈 Creating visualizations...")

# Basic statistics
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.hist(df_processed['Age'], bins=20, alpha=0.7, color='skyblue')
plt.title('Age Distribution')
plt.xlabel('Age')

plt.subplot(2, 3, 2)
survival_by_country = df_processed.groupby('Country')['Survival_5_years'].mean()
survival_by_country.plot(kind='bar', color='lightgreen')
plt.title('Survival Rate by Country')
plt.xticks(rotation=45)

plt.subplot(2, 3, 3)
df_processed['Cancer_Stage'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title('Cancer Stage Distribution')

plt.subplot(2, 3, 4)
plt.hist(df_processed['Tumor_Size_mm'], bins=15, alpha=0.7, color='coral')
plt.title('Tumor Size Distribution')
plt.xlabel('Tumor Size (mm)')

plt.subplot(2, 3, 5)
df_processed.boxplot(column='Healthcare_Costs', by='Economic_Classification', ax=plt.gca())
plt.title('Healthcare Costs by Economic Status')

plt.subplot(2, 3, 6)
plt.hist(df_processed['Risk_Score'], bins=15, alpha=0.7, color='gold')
plt.title('Composite Risk Score')

plt.tight_layout()
plt.show()

# Risk factor analysis
print("\n🔍 Risk Factor Analysis:")
risk_factors = ['Family_History', 'Smoking_History', 'Genetic_Mutation']

for factor in risk_factors:
    with_factor = df_processed[df_processed[factor] == 1]['Survival_5_years'].mean()
    without_factor = df_processed[df_processed[factor] == 0]['Survival_5_years'].mean()
    impact = without_factor - with_factor
    print(f"  {factor}: With = {with_factor:.1%}, Without = {without_factor:.1%}, Impact = {impact:+.1%}")

# 5. Machine Learning Models
print("\n🤖 Training ML models...")

# Prepare features
feature_cols = ['Age', 'Gender', 'Tumor_Size_mm', 'Family_History', 'Smoking_History',
                'Genetic_Mutation', 'Early_Detection', 'BMI_Score', 'Diet_Score', 
                'Activity_Score', 'Urban_or_Rural', 'Risk_Score']

# Add categorical features
categorical_cols = ['Cancer_Stage', 'Treatment_Type', 'Economic_Classification']

X = df_processed[feature_cols].copy()

for col in categorical_cols:
    if col in df_processed.columns:
        dummies = pd.get_dummies(df_processed[col], prefix=col, drop_first=True)
        X = pd.concat([X, dummies], axis=1)

y = df_processed['Survival_5_years']

print(f"Feature matrix: {X.shape}")
print(f"Target distribution: {y.value_counts().to_dict()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Handle class imbalance
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

# Train models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
    'LightGBM': lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)
}

results = {}

for name, model in models.items():
    print(f"Training {name}...")
    
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train_balanced)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train_balanced, y_train_balanced)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    results[name] = {'Accuracy': accuracy, 'AUC': auc}
    print(f"  Accuracy: {accuracy:.3f}, AUC: {auc:.3f}")

# 6. Results Summary
print("\n🏆 Model Performance Summary:")
results_df = pd.DataFrame(results).T
print(results_df.round(3).sort_values('AUC', ascending=False))

best_model = results_df['AUC'].idxmax()
best_auc = results_df.loc[best_model, 'AUC']
print(f"\n🥇 Best Model: {best_model} (AUC = {best_auc:.3f})")

# 7. Clinical Insights
print("\n🏥 Clinical Insights:")
print("=" * 50)

# Treatment effectiveness
treatment_effectiveness = df_processed.groupby('Treatment_Type').agg({
    'Survival_5_years': 'mean',
    'Healthcare_Costs': 'mean',
    'Patient_ID': 'count'
})
print("\nTreatment Effectiveness:")
for treatment in treatment_effectiveness.index:
    survival = treatment_effectiveness.loc[treatment, 'Survival_5_years']
    cost = treatment_effectiveness.loc[treatment, 'Healthcare_Costs']
    count = treatment_effectiveness.loc[treatment, 'Patient_ID']
    print(f"  {treatment}: {survival:.1%} survival, ${cost:,.0f} avg cost, {count} patients")

# Global comparison
print("\nGlobal Survival Rates:")
country_survival = df_processed.groupby('Country')['Survival_5_years'].mean().sort_values(ascending=False)
for country, rate in country_survival.items():
    print(f"  {country}: {rate:.1%}")

# Key recommendations
print("\n💡 Key Recommendations:")
print("  1. Prioritize early detection programs")
print("  2. Focus on genetic screening for high-risk families")
print("  3. Implement lifestyle intervention programs")
print("  4. Optimize treatment selection based on cancer stage")

print("\n✅ Healthcare Analysis Complete!")
```

## 💡 Tips for Success in Google Colab

### Memory Management:
```python
# Clear memory periodically
import gc
gc.collect()

# Monitor memory usage
!cat /proc/meminfo | grep MemAvailable
```

### Faster Execution:
```python
# Use GPU if available
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Reduce dataset size for testing
df_sample = df.sample(n=1000, random_state=42)
```

### Save Results:
```python
# Save results to Google Drive
results_df.to_csv('/content/drive/MyDrive/mlproject/results.csv')

# Download files locally
from google.colab import files
files.download('results.csv')
```

### Visualization Tips:
```python
# Enable interactive plots in Colab
from google.colab import output
output.enable_custom_widget_manager()

# Use Plotly for interactive charts
import plotly.offline as pyo
pyo.init_notebook_mode()
```

## 🎯 Expected Runtime
- **Blinkit Analysis**: 10-15 minutes
- **Healthcare Analysis**: 5-10 minutes
- **Combined Analysis**: 15-25 minutes

## ⚠️ Common Issues & Solutions

1. **Package Installation Errors**:
   ```python
   !pip install --upgrade pip
   !pip install package_name --no-cache-dir
   ```

2. **Memory Errors**:
   ```python
   # Use smaller dataset
   df = df.sample(frac=0.1)
   ```

3. **File Upload Issues**:
   ```python
   # Try alternative upload
   !wget "your_direct_download_link"
   ```

4. **Slow Training**:
   ```python
   # Reduce model complexity
   model = RandomForestRegressor(n_estimators=50)
   ```

---

**Ready to start your ML journey in Google Colab! 🚀**