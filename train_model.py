"""
Heart Disease ML Model Trainer
Uses the same approach as your original file:
- Real Heart Disease dataset
- 4 models: KNN, Decision Tree, SVM, Random Forest
- Saves the BEST model for FastAPI deployment
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  ML CLASSIFICATION — Heart Disease Dataset")
print("=" * 60)

# Load your dataset (put heart_disease_cleveland.csv in this folder)
# Or use synthetic data if file not found
try:
    df = pd.read_csv("heart_disease_cleveland.csv")
    print("\n Loaded real dataset: heart_disease_cleveland.csv")
except FileNotFoundError:
    print("\n Dataset not found. Generating synthetic data...")
    np.random.seed(42)
    n = 300
    df = pd.DataFrame({
        'age': np.random.randint(29, 77, n),
        'sex': np.random.randint(0, 2, n),
        'cp': np.random.randint(0, 4, n),
        'trestbps': np.random.randint(94, 200, n),
        'chol': np.random.randint(126, 564, n),
        'fbs': np.random.randint(0, 2, n),
        'restecg': np.random.randint(0, 3, n),
        'thalach': np.random.randint(71, 202, n),
        'exang': np.random.randint(0, 2, n),
        'oldpeak': np.random.uniform(0, 6.2, n),
        'slope': np.random.randint(0, 3, n),
        'ca': np.random.randint(0, 4, n),
        'thal': np.random.randint(0, 3, n),
    })
    target = (
        (df['age'] > 55).astype(int) * 0.3 +
        (df['cp'] > 1).astype(int) * 0.2 +
        (df['chol'] > 240).astype(int) * 0.2 +
        (df['thalach'] < 150).astype(int) * 0.3
    )
    df['target'] = (target > 0.5).astype(int)

# Clean data
df.replace('?', np.nan, inplace=True)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)

print(f"\n Dataset shape : {df.shape}")
print(f"   Features      : {df.shape[1]-1}")
print(f"   Samples       : {df.shape[0]}")
print(f"\n Class distribution:")
vc = df['target'].value_counts().sort_index()
print(f"   No Disease (0) : {vc.get(0, 0)}")
print(f"   Heart Disease  : {vc.get(1, 0)}")

# Split
X = df.drop('target', axis=1)
y = df['target']
feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

print(f"\n Train: {len(X_train)} | Test: {len(X_test)}")

# Train all 4 models (same as your original)
models_cfg = {
    'KNN':           (KNeighborsClassifier(n_neighbors=7), True),
    'Decision Tree': (DecisionTreeClassifier(max_depth=5, random_state=42), False),
    'SVM':           (SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42), True),
    'Random Forest': (RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42), False),
}

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n" + "=" * 60)
print("  MODEL TRAINING & EVALUATION")
print("=" * 60)

for name, (model, scaled) in models_cfg.items():
    Xtr = X_train_sc if scaled else X_train.values
    Xte = X_test_sc  if scaled else X_test.values

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]
    cv_sc = cross_val_score(model, Xtr, y_train, cv=cv5, scoring='accuracy')

    results[name] = {
        'model': model,
        'scaled': scaled,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'AUC-ROC': roc_auc_score(y_test, y_prob),
        'CV_mean': cv_sc.mean(),
        'CV_std': cv_sc.std(),
    }

    r = results[name]
    print(f"\n  {name}")
    print(f"    Accuracy  : {r['Accuracy']:.4f}   F1-Score  : {r['F1-Score']:.4f}")
    print(f"    AUC-ROC   : {r['AUC-ROC']:.4f}   CV(5-fold): {r['CV_mean']:.4f}±{r['CV_std']:.4f}")

# Pick best model by F1-Score
best_name = max(results, key=lambda n: results[n]['F1-Score'])
best_model = results[best_name]['model']
best_scaled = results[best_name]['scaled']

print("\n" + "=" * 60)
print(f"  BEST MODEL: {best_name}")
print(f"  F1={results[best_name]['F1-Score']:.4f} | AUC={results[best_name]['AUC-ROC']:.4f}")
print("=" * 60)

# Save best model, scaler, and config
joblib.dump(best_model, 'heart_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(feature_names, 'feature_names.pkl')
joblib.dump(best_scaled, 'use_scaler.pkl')  # tells app.py if this model needs scaling

print("\n  Saved files for FastAPI:")
print("    - heart_model.pkl     (best model: " + best_name + ")")
print("    - scaler.pkl          (StandardScaler)")
print("    - feature_names.pkl   (feature list)")
print("    - use_scaler.pkl      (scaling flag)")
print("\n  Run server:  uvicorn app:app --reload")
