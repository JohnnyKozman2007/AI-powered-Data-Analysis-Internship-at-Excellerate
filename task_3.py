"""
STUDENT DROP-OFF PREDICTION MODEL
Task: Build predictive model to identify students at risk of dropping out
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE

# 1. DATA PREPARATION
print("1. DATA PREPARATION")
print("-" * 40)
df = pd.read_csv('Cleaned_Preprocessed_Dataset_Week1.csv')

# Create target variable (drop-off = 1, stay = 0)
df['drop_off'] = df.apply(lambda x: 1 if (
    x['Status Code'] == 1110 or  # Withdrawn
    'Low' in str(x['Engagement_Level']) or  # Low engagement
    x['Engagement_Score'] < 40  # Very low score
) else 0, axis=1)

# Select key features
features = ['Engagement_Score', 'Speed_Score', 'Days_to_Apply', 
           'Opportunity_Duration_Days', 'Age_Score', 'Time_Score', 'Signup_Hour']
X = df[features].fillna(0)
y = df['drop_off']

print(f"Dataset: {len(df)} students")
print(f"Drop-off rate: {y.mean():.2%}")
print(f"Features used: {len(features)}")

# 2. HANDLE CLASS IMBALANCE
print("\n2. HANDLING CLASS IMBALANCE")
print("-" * 40)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Apply SMOTE to balance classes
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print(f"Before SMOTE - Drop-offs: {y_train.sum()}/{len(y_train)}")
print(f"After SMOTE  - Drop-offs: {y_train_bal.sum()}/{len(y_train_bal)}")

# 3. MODEL TRAINING
print("\n3. MODEL TRAINING (Random Forest)")
print("-" * 40)
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train_bal, y_train_bal)
print("Model trained successfully!")

# 4. MODEL EVALUATION
print("\n4. MODEL PERFORMANCE")
print("-" * 40)
y_pred = model.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, 
                          target_names=['Stay (0)', 'Drop-off (1)']))

print(f"ROC-AUC Score: {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.3f}")

# 5. FEATURE IMPORTANCE
print("\n5. FEATURE IMPORTANCE ANALYSIS")
print("-" * 40)
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("Top factors influencing drop-off predictions:")
for idx, row in importance_df.iterrows():
    print(f"{row['Feature']:30s}: {row['Importance']:.3f}")

# 6. TEST PREDICTION
print("\n6. SAMPLE PREDICTION")
print("-" * 40)
# Create a high-risk student profile
test_student = pd.DataFrame([{
    'Engagement_Score': 25,
    'Speed_Score': 30,
    'Days_to_Apply': 100,
    'Opportunity_Duration_Days': 604,
    'Age_Score': 50,
    'Time_Score': 25,
    'Signup_Hour': 23
}])

prediction = model.predict(test_student)
probability = model.predict_proba(test_student)[0, 1]

print(f"High-risk student profile:")
print(f"- Engagement Score: 25/100")
print(f"- Days to Apply: 100 days")
print(f"- Signup Time: 11 PM")
print(f"\nPrediction: {'DROP-OFF (High Risk)' if prediction[0]==1 else 'STAY (Low Risk)'}")
print(f"Confidence: {probability:.1%}")