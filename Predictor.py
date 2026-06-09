# =========================================
#Employee Attrition prediction using Ensemble learning models
# =========================================

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# =========================================
# 2. LOAD DATASET
# =========================================
data = pd.read_csv(r"C:\Users\Sushmitha\Attrition\WA_Fn-UseC_-HR-Employee-Attrition.csv")  

# QUICK PROFILING
print(data.info())
print(data.describe())
print(data.isnull().sum())
print(data['Attrition'].value_counts())

# =========================================
# 3. PREPROCESSING
# =========================================
# Separate features & target
X = data.drop('Attrition', axis=1)
y = data['Attrition']

# Encode categorical variables
categorical_cols = X.select_dtypes(include=['object']).columns
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# Impute missing values
imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Scale numeric features
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Outlier detection (example: cap at 1.5*IQR)
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
X = X.clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR, axis=1)

# =========================================
# 4. SEGMENTATION / CLUSTER FEATURE
# =========================================
kmeans = KMeans(n_clusters=3, random_state=42)
X['segment'] = kmeans.fit_predict(X)

le_y = LabelEncoder()
y = le_y.fit_transform(y)   # converts ['No','Yes'] → [0,1]
# =========================================
# 5. TRAIN/TEST SPLIT + BALANCE
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Handle imbalance
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

# =========================================
# 6. BASE MODELS
# =========================================
base_models = [
    ('lr', LogisticRegression(max_iter=1000)),
    ('dt', DecisionTreeClassifier()),
    ('knn', KNeighborsClassifier()),
    ('svc', SVC(probability=True)),
    ('rf', RandomForestClassifier(n_estimators=100)),
    ('mlp', MLPClassifier(max_iter=500))
]

# =========================================
# 7. STACKING / ENSEMBLE
# =========================================
stack = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(),
    cv=5,
    passthrough=True
)

# Voting ensemble for extra supercharging
voting = VotingClassifier(
    estimators=base_models + [('stack', stack)],
    voting='soft'
)

# =========================================
# 8. TRAIN MODEL
# =========================================
voting.fit(X_train, y_train)

# =========================================
# 9. EVALUATION
# =========================================
y_pred = voting.predict(X_test)
y_proba = voting.predict_proba(X_test)[:,1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Optional: feature importance (for tree-based models)
importances = voting.estimators_[4][1].feature_importances_
feature_importance_df = pd.DataFrame({'feature': X.columns, 'importance': importances})
feature_importance_df.sort_values(by='importance', ascending=False, inplace=True)
sns.barplot(data=feature_importance_df, x='importance', y='feature')
plt.title("Feature Importance (Random Forest)")
plt.show()

# =========================================
# 10. SAVE MODEL + PIPELINE
# =========================================
joblib.dump(voting, "stacked_attrition_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(imputer, "imputer.pkl")
joblib.dump(kmeans, "kmeans_segment.pkl")

# =========================================
# 11. OPTIONAL: RULE EXTRACTION FROM TREE
# =========================================
# dt_rules = DecisionTreeClassifier(max_depth=3).fit(X_train, y_train)
# from sklearn.tree import export_text
# print(export_text(dt_rules, feature_names=list(X.columns)))

