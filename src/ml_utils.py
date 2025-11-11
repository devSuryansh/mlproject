"""
ML Project Utility Functions
============================

This module contains utility functions for data preprocessing, model training,
and evaluation for the ML project datasets.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib


class BlinkitDataProcessor:
    """Data processor for Blinkit retail dataset"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
    
    def clean_price_columns(self, df):
        """Clean price columns and convert to numeric"""
        df = df.copy()
        df['Price_discount'] = df['Price_discount'].str.replace('₹ ', '').str.replace(',', '').astype(float)
        df['Price_original'] = df['Price_original'].str.replace('₹ ', '').str.replace(',', '').astype(float)
        return df
    
    def extract_features(self, df):
        """Extract features from Blinkit dataset"""
        df = df.copy()
        
        # Convert date
        df['Date'] = pd.to_datetime(df['Date'], format='%Y%m%d')
        
        # Create new features
        df['Discount_Amount'] = df['Price_original'] - df['Price_discount']
        df['Discount_Percentage'] = (df['Discount_Amount'] / df['Price_original']) * 100
        
        # Extract date components
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Day'] = df['Date'].dt.day
        df['DayOfWeek'] = df['Date'].dt.dayofweek
        
        # Extract weight information
        df['Weight_grams'] = df.apply(self._extract_weight, axis=1)
        df['Price_per_gram'] = df['Price_discount'] / df['Weight_grams']
        
        # Category extraction
        df['Category'] = df['Title'].apply(self._extract_category)
        
        # Stock status
        df['In_Stock'] = ~df['Tag'].str.contains('Out of Stock', na=False)
        
        return df
    
    def _extract_weight(self, row):
        """Extract weight from Details and Title columns"""
        text = str(row['Details']) + ' ' + str(row['Title'])
        text = text.lower()
        
        import re
        kg_pattern = r'(\d+(?:\.\d+)?)\s*kg'
        g_pattern = r'(\d+(?:\.\d+)?)\s*g'
        
        kg_match = re.search(kg_pattern, text)
        g_match = re.search(g_pattern, text)
        
        if kg_match:
            return float(kg_match.group(1)) * 1000
        elif g_match:
            return float(g_match.group(1))
        return 500  # Default weight
    
    def _extract_category(self, title):
        """Extract product category from title"""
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
        elif any(word in title for word in ['organic']):
            return 'Organic'
        else:
            return 'Other Vegetables'


class CancerDataProcessor:
    """Data processor for colorectal cancer dataset"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
    
    def preprocess_cancer_data(self, df):
        """Preprocess cancer dataset"""
        df = df.copy()
        
        # Convert binary columns
        binary_cols = ['Gender', 'Family_History', 'Smoking_History', 'Alcohol_Consumption', 
                       'Diabetes', 'Inflammatory_Bowel_Disease', 'Genetic_Mutation', 
                       'Early_Detection', 'Survival_5_years', 'Mortality', 'Urban_or_Rural']
        
        for col in binary_cols:
            if col in df.columns:
                df[col] = df[col].map({'Yes': 1, 'No': 0, 'M': 1, 'F': 0, 
                                       'Urban': 1, 'Rural': 0})
        
        # Create risk scores
        df['BMI_Category'] = df['Obesity_BMI'].map({'Normal': 0, 'Overweight': 1, 'Obese': 2})
        df['Diet_Risk_Score'] = df['Diet_Risk'].map({'Low': 0, 'Moderate': 1, 'High': 2})
        df['Activity_Score'] = df['Physical_Activity'].map({'Low': 0, 'Moderate': 1, 'High': 2})
        df['Screening_Score'] = df['Screening_History'].map({'Never': 0, 'Irregular': 1, 'Regular': 2})
        
        # Composite risk score
        df['Composite_Risk_Score'] = (
            df['Family_History'] * 2 +
            df['Smoking_History'] * 1.5 +
            df['Alcohol_Consumption'] * 1.2 +
            df['BMI_Category'] * 1.3 +
            df['Diet_Risk_Score'] * 1.1 +
            (2 - df['Activity_Score']) * 0.8 +
            df['Diabetes'] * 1.4 +
            df['Inflammatory_Bowel_Disease'] * 1.8 +
            df['Genetic_Mutation'] * 2.5 +
            (2 - df['Screening_Score']) * 1.6
        )
        
        # Age groups
        df['Age_Group'] = pd.cut(df['Age'], bins=[0, 50, 65, 80, 100], 
                                labels=['<50', '50-65', '65-80', '>80'])
        
        return df


class ModelEvaluator:
    """Model evaluation utilities"""
    
    @staticmethod
    def evaluate_regression_model(y_true, y_pred, model_name="Model"):
        """Evaluate regression model performance"""
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        print(f"{model_name} Performance:")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R²: {r2:.3f}")
        
        return {'RMSE': rmse, 'MAE': mae, 'R2': r2}
    
    @staticmethod
    def evaluate_classification_model(y_true, y_pred, y_pred_proba=None, model_name="Model"):
        """Evaluate classification model performance"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='binary')
        recall = recall_score(y_true, y_pred, average='binary')
        f1 = f1_score(y_true, y_pred, average='binary')
        
        results = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1_Score': f1
        }
        
        if y_pred_proba is not None:
            auc = roc_auc_score(y_true, y_pred_proba)
            results['AUC'] = auc
        
        print(f"{model_name} Performance:")
        for metric, value in results.items():
            print(f"  {metric}: {value:.3f}")
        
        return results
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, labels=None, title="Confusion Matrix"):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels, yticklabels=labels)
        plt.title(title)
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
    
    @staticmethod
    def plot_feature_importance(model, feature_names, top_n=15, title="Feature Importance"):
        """Plot feature importance for tree-based models"""
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
            
            plt.figure(figsize=(10, 8))
            sns.barplot(data=importance_df, y='feature', x='importance')
            plt.title(title)
            plt.xlabel('Importance')
            plt.tight_layout()
            plt.show()
            
            return importance_df
        else:
            print("Model does not have feature_importances_ attribute")
            return None


class ModelSaver:
    """Utility for saving and loading models"""
    
    @staticmethod
    def save_model(model, scaler, filename):
        """Save model and scaler"""
        model_data = {
            'model': model,
            'scaler': scaler
        }
        joblib.dump(model_data, filename)
        print(f"Model saved to {filename}")
    
    @staticmethod
    def load_model(filename):
        """Load model and scaler"""
        model_data = joblib.load(filename)
        return model_data['model'], model_data['scaler']


def generate_sample_predictions(model, scaler, sample_data, feature_names, model_type='regression'):
    """Generate predictions on sample data"""
    # Prepare sample data
    sample_df = pd.DataFrame([sample_data])
    
    # Add missing columns with default values
    for col in feature_names:
        if col not in sample_df.columns:
            sample_df[col] = 0
    
    # Reorder columns
    sample_df = sample_df[feature_names]
    
    # Scale if needed
    if scaler is not None:
        sample_scaled = scaler.transform(sample_df)
        if model_type == 'regression':
            prediction = model.predict(sample_scaled)
        else:
            prediction = model.predict_proba(sample_scaled)[:, 1]
    else:
        if model_type == 'regression':
            prediction = model.predict(sample_df)
        else:
            prediction = model.predict_proba(sample_df)[:, 1]
    
    return prediction[0]


def create_business_summary(df, dataset_type='blinkit'):
    """Create business summary and insights"""
    if dataset_type == 'blinkit':
        return _create_blinkit_summary(df)
    elif dataset_type == 'cancer':
        return _create_cancer_summary(df)


def _create_blinkit_summary(df):
    """Create Blinkit business summary"""
    summary = {}
    
    # Price statistics
    summary['avg_original_price'] = df['Price_original'].mean()
    summary['avg_discount_pct'] = df['Discount_Percentage'].mean()
    summary['total_products'] = len(df)
    summary['unique_categories'] = df['Category'].nunique()
    
    # Top categories by volume
    summary['top_categories'] = df['Category'].value_counts().head(5).to_dict()
    
    # Seasonal trends
    summary['monthly_trends'] = df.groupby('Month')['Price_original'].mean().to_dict()
    
    return summary


def _create_cancer_summary(df):
    """Create cancer dataset summary"""
    summary = {}
    
    # Survival statistics
    summary['overall_survival_rate'] = df['Survival_5_years'].mean()
    summary['total_patients'] = len(df)
    summary['countries_covered'] = df['Country'].nunique()
    
    # Risk factor impact
    risk_factors = ['Family_History', 'Smoking_History', 'Genetic_Mutation']
    for factor in risk_factors:
        if factor in df.columns:
            survival_with_factor = df[df[factor] == 1]['Survival_5_years'].mean()
            survival_without_factor = df[df[factor] == 0]['Survival_5_years'].mean()
            summary[f'{factor}_impact'] = survival_without_factor - survival_with_factor
    
    # Treatment effectiveness
    summary['treatment_effectiveness'] = df.groupby('Treatment_Type')['Survival_5_years'].mean().to_dict()
    
    return summary