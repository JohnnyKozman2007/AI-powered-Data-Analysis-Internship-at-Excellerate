import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from imblearn.over_sampling import SMOTE

# ======================
# 1. LOAD & PREPARE DATA
# ======================

print("🚀 LOADING AND PREPARING DATA...")
df = pd.read_csv('Cleaned_Preprocessed_Dataset_Week1.csv')
print(f"📊 Total records loaded: {len(df)}")
print(f"\n📋 Data columns: {list(df.columns)}")

# Create target variable (drop-off = 1, active/completed = 0)
df['drop_off'] = df.apply(
    lambda x: 1 if (
        x['Status Code'] == 1110 or  # Withdrawn
        'Low' in str(x.get('Engagement_Level', '')) or
        x.get('Engagement_Score', 100) < 40  # Very low engagement
    ) else 0,
    axis=1
)

print(f"\n🎯 Target variable created: drop_off")
print(f"📈 Class distribution:\n{df['drop_off'].value_counts()}")
print(f"   Drop-off rate: {(df['drop_off'].value_counts()[1]/len(df)*100):.1f}%")

# ======================
# 2. IDENTIFY AND PREPARE FEATURES
# ======================

print("\n🔍 ANALYZING FEATURE TYPES...")

# First, let's see what features we have
numeric_features = []
categorical_features = []

for col in df.columns:
    if col != 'drop_off':
        # Check if column is numeric
        if df[col].dtype in ['int64', 'float64']:
            numeric_features.append(col)
        else:
            # Try to see if it's convertible to numeric
            try:
                pd.to_numeric(df[col])
                numeric_features.append(col)
            except:
                categorical_features.append(col)

print(f"✅ Numeric features ({len(numeric_features)}):")
print(f"   {numeric_features[:10]}{'...' if len(numeric_features) > 10 else ''}")

print(f"\n✅ Categorical features ({len(categorical_features)}):")
for cat in categorical_features[:5]:  # Show first 5
    unique_vals = df[cat].dropna().unique()[:3]
    print(f"   {cat}: {list(unique_vals)}{'...' if len(df[cat].dropna().unique()) > 3 else ''}")

# ======================
# 3. SELECT FINAL FEATURES
# ======================

# Use these features (adjust based on your dataset)
selected_features = [
    'Engagement_Score',
    'Days_to_Apply', 
    'Application_Speed',
    'Opportunity_Duration_Days',
    'Time_of_Day_Score',
    'Day_of_Week_Score',
    'Age',  # Add if exists
    'Total_Applications',  # Add if exists
]

# Keep only features that exist in the dataset
available_features = [col for col in selected_features if col in df.columns]

# If we don't have enough features, use numeric ones
if len(available_features) < 3:
    print(f"\n⚠️ Warning: Only {len(available_features)} selected features found.")
    print("   Using top numeric features instead...")
    available_features = numeric_features[:6]  # Use top 6 numeric features

print(f"\n🎯 FINAL FEATURES SELECTED ({len(available_features)}):")
for feat in available_features:
    dtype = df[feat].dtype
    print(f"   {feat} ({dtype})")

# ======================
# 4. PREPROCESS FEATURES
# ======================

X = df[available_features].copy()
y = df['drop_off']

# Handle missing values
print(f"\n🧹 HANDLING MISSING VALUES...")
missing_before = X.isnull().sum().sum()
X = X.fillna(X.mean())  # Fill numeric with mean
print(f"   Filled {missing_before} missing values")

# Convert object/string columns to numeric if possible
for col in X.columns:
    if X[col].dtype == 'object':
        print(f"   Converting {col} from string to numeric...")
        try:
            # Try label encoding for categorical strings
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            print(f"     ✓ Successfully encoded {col}")
        except:
            # If label encoding fails, try one-hot or drop
            print(f"     ✗ Could not convert {col}, using frequency encoding")
            # Frequency encoding: replace with frequency of each value
            freq = X[col].value_counts(normalize=True)
            X[col] = X[col].map(freq)

# Ensure all features are numeric
X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(0)  # Fill any remaining NaN with 0

print(f"\n✅ FINAL DATA SHAPE: {X.shape}")
print(f"   Features: {X.shape[1]}, Samples: {X.shape[0]}")

# ======================
# 5. TRAIN-TEST SPLIT & SCALING
# ======================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\n🎯 TRAIN-TEST SPLIT COMPLETE")
print(f"   Training samples: {len(X_train)}")
print(f"   Testing samples: {len(X_test)}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"   Features scaled successfully")

# ======================
# 6. HANDLE IMBALANCE WITH SMOTE
# ======================

print("\n⚖️ APPLYING SMOTE TO BALANCE DATA...")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)

print(f"   Before SMOTE - Class 1: {(y_train == 1).sum()}, Class 0: {(y_train == 0).sum()}")
print(f"   After SMOTE  - Class 1: {(y_train_balanced == 1).sum()}, Class 0: {(y_train_balanced == 0).sum()}")

# ======================
# 7. DEFINE ALL MODELS
# ======================

print("\n🤖 INITIALIZING ALL MODELS...")

models = {
    'Logistic Regression': LogisticRegression(
        random_state=42,
        max_iter=1000,
        class_weight='balanced'
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced_subsample'
    ),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss',
        scale_pos_weight=len(y_train_balanced[y_train_balanced==0])/len(y_train_balanced[y_train_balanced==1])
    )
}

# ======================
# 8. TRAIN & EVALUATE ALL MODELS
# ======================

results = {}

print("\n" + "="*60)
print("🧪 TRAINING AND EVALUATING MODELS")
print("="*60)

for model_name, model in models.items():
    print(f"\n📋 MODEL: {model_name}")
    print("-" * 40)
    
    # Train model
    model.fit(X_train_balanced, y_train_balanced)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    # Store results
    results[model_name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    # Print results
    print(f"✅ Accuracy:  {accuracy:.3f}")
    print(f"✅ Precision: {precision:.3f}")
    print(f"✅ Recall:    {recall:.3f}")
    print(f"✅ F1-Score:  {f1:.3f}")
    print(f"✅ AUC-ROC:   {auc:.3f}")
    
    # Feature importance (for tree-based models)
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Feature': available_features,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        print(f"\n🔝 TOP 3 FEATURE IMPORTANCES:")
        for idx, row in feature_importance_df.head(3).iterrows():
            print(f"   {row['Feature']}: {row['Importance']:.3f}")

# ======================
# 9. COMPARE MODEL PERFORMANCE
# ======================

print("\n" + "="*60)
print("🏆 FINAL MODEL COMPARISON")
print("="*60)

# Create comparison DataFrame
comparison_df = pd.DataFrame.from_dict(results, orient='index')
comparison_df = comparison_df[['accuracy', 'precision', 'recall', 'f1', 'auc']].round(3)

print("\n📊 PERFORMANCE COMPARISON TABLE:")
print(comparison_df.to_string())

print("\n📈 METRIC COMPARISON:")
for metric in ['auc', 'f1', 'recall']:
    best_model = comparison_df[metric].idxmax()
    best_score = comparison_df.loc[best_model, metric]
    print(f"   Best {metric.upper()}: {best_model} ({best_score:.3f})")

# Determine best model based on AUC
best_model_name = comparison_df['auc'].idxmax()
print(f"\n🏅 BEST OVERALL MODEL: {best_model_name}")
print(f"   AUC Score: {comparison_df.loc[best_model_name, 'auc']:.3f}")

# ======================
# 10. GENERATE FINAL REPORTS
# ======================

print("\n" + "="*60)
print("📄 GENERATING DETAILED REPORTS")
print("="*60)

# For the best model
best_model = results[best_model_name]['model']
y_pred_best = results[best_model_name]['predictions']

print(f"\n📋 DETAILED REPORT FOR BEST MODEL ({best_model_name}):")
print("-" * 40)
print(classification_report(y_test, y_pred_best, target_names=['Active', 'Drop-off']))

print("\n🎯 CONFUSION MATRIX:")
cm = confusion_matrix(y_test, y_pred_best)
print(cm)
print(f"   True Negatives: {cm[0,0]}")
print(f"   False Positives: {cm[0,1]}")
print(f"   False Negatives: {cm[1,0]}")
print(f"   True Positives: {cm[1,1]}")

# ======================
# 11. SAVE RESULTS
# ======================

import joblib
import os
from datetime import datetime

# Create output directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f'model_outputs_{timestamp}'
os.makedirs(output_dir, exist_ok=True)

print(f"\n💾 SAVING RESULTS TO '{output_dir}/'...")

# Save all models
for model_name, result in results.items():
    filename = f"{output_dir}/{model_name.lower().replace(' ', '_')}_model.pkl"
    joblib.dump(result['model'], filename)
    print(f"   ✅ Saved: {filename}")

# Save scaler
joblib.dump(scaler, f"{output_dir}/scaler.pkl")
print(f"   ✅ Saved: {output_dir}/scaler.pkl")

# Save predictions and probabilities
predictions_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted_RF': results['Random Forest']['predictions'],
    'Predicted_LR': results['Logistic Regression']['predictions'],
    'Predicted_XGB': results['XGBoost']['predictions'],
    'Probability_RF': results['Random Forest']['probabilities'],
    'Probability_LR': results['Logistic Regression']['probabilities'],
    'Probability_XGB': results['XGBoost']['probabilities']
})

# Add original data
predictions_df = pd.concat([df[available_features].iloc[y_test.index].reset_index(drop=True), 
                            predictions_df], axis=1)

predictions_df.to_csv(f'{output_dir}/all_model_predictions.csv', index=False)
print(f"   ✅ Saved: {output_dir}/all_model_predictions.csv")

# Save comparison table
comparison_df.to_csv(f'{output_dir}/model_comparison.csv')
print(f"   ✅ Saved: {output_dir}/model_comparison.csv")

# Save feature list
with open(f'{output_dir}/features_used.txt', 'w') as f:
    f.write("Features used in modeling:\n")
    for feat in available_features:
        f.write(f"- {feat}\n")
print(f"   ✅ Saved: {output_dir}/features_used.txt")

# Save summary report
with open(f'{output_dir}/summary_report.txt', 'w') as f:
    f.write("MODEL COMPARISON SUMMARY REPORT\n")
    f.write("="*50 + "\n\n")
    f.write(f"Dataset: {len(df)} records\n")
    f.write(f"Drop-off rate: {(df['drop_off'].value_counts()[1]/len(df)*100):.1f}%\n")
    f.write(f"Features used: {len(available_features)}\n\n")
    f.write("MODEL PERFORMANCE:\n")
    f.write(comparison_df.to_string() + "\n\n")
    f.write(f"BEST MODEL: {best_model_name}\n")
    f.write(f"BEST AUC: {comparison_df.loc[best_model_name, 'auc']:.3f}\n")

print(f"   ✅ Saved: {output_dir}/summary_report.txt")

print("\n" + "="*60)
print("✅ ALL MODELS TRAINED AND EVALUATED SUCCESSFULLY!")
print("="*60)
print(f"\n📁 Output files saved in '{output_dir}/' directory")
print(f"🏅 Best model: {best_model_name}")
print(f"📊 Use '{output_dir}/all_model_predictions.csv' for your dashboard")
print(f"📋 Check '{output_dir}/summary_report.txt' for report updates")

# ======================
# 12. CREATE VISUALIZATION DATA (FIXED)
# ======================

print("\n📊 CREATING VISUALIZATION DATA FOR DASHBOARD...")

# Check what columns we have
print(f"Available probability columns: {[col for col in predictions_df.columns if 'Probability' in col]}")

# The column names are actually: 'Probability_RF', 'Probability_LR', 'Probability_XGB'
# Let's map the best model to the correct column
column_mapping = {
    'Random Forest': 'Probability_RF',
    'Logistic Regression': 'Probability_LR', 
    'XGBoost': 'Probability_XGB'
}

best_model_prob_col = column_mapping[best_model_name]
print(f"Using probability column: {best_model_prob_col} for {best_model_name}")

# Create risk categories based on best model probabilities
high_risk_threshold = 0.7
medium_risk_threshold = 0.3

predictions_df['Risk_Category'] = predictions_df.apply(
    lambda row: 'High Risk' if row[best_model_prob_col] > high_risk_threshold 
    else 'Medium Risk' if row[best_model_prob_col] > medium_risk_threshold 
    else 'Low Risk', axis=1
)

# Save visualization-ready data
viz_columns = ['Actual', 'Risk_Category', best_model_prob_col]
if 'Engagement_Score' in predictions_df.columns:
    viz_columns.append('Engagement_Score')
if 'Days_to_Apply' in predictions_df.columns:
    viz_columns.append('Days_to_Apply')

# Add any available features
for feat in available_features:
    if feat in predictions_df.columns and feat not in viz_columns:
        viz_columns.append(feat)

viz_data = predictions_df[viz_columns]
viz_data.to_csv(f'{output_dir}/dashboard_data.csv', index=False)
print(f"   ✅ Saved: {output_dir}/dashboard_data.csv (for dashboard visualizations)")

print(f"\n📈 RISK DISTRIBUTION:")
risk_counts = predictions_df['Risk_Category'].value_counts()
for risk_level, count in risk_counts.items():
    percentage = (count / len(predictions_df)) * 100
    print(f"   {risk_level}: {count} learners ({percentage:.1f}%)")

print("\n" + "="*60)
print("🎉 ALL TASKS COMPLETED SUCCESSFULLY!")
print("="*60)