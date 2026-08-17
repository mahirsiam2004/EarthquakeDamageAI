"""
Earthquake Damage Grade — Data Preprocessing + ML training.
Trains LogisticRegression (baseline), RandomForest, and XGBoost.
Handles class imbalance via class_weight / scale_pos_weight.
Saves the best model + preprocessor + feature list to model/.
Run:  .venv/Scripts/python.exe train_model.py
"""
import os, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import xgboost as xgb
import joblib

warnings.filterwarnings('ignore')
os.makedirs('model', exist_ok=True)

df = pd.read_csv('generated_data/train.csv')
TARGET = 'damage_grade'
# XGBoost needs 0-indexed labels; remap grades 1/2/3 -> 0/1/2 uniformly.
y = (df[TARGET].astype(int) - 1)
X = df.drop(columns=[TARGET, 'building_id'])

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# ---- preprocessing ----
pre = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# class weights for imbalance
classes = np.array([0, 1, 2])
counts = y_train.value_counts().reindex(classes).values.astype(float)
cw = {int(c): len(y_train) / (3 * cnt) for c, cnt in zip(classes, counts)}

models = {
    'LogisticRegression': Pipeline([
        ('pre', pre),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced')),
    ]),
    'RandomForest': Pipeline([
        ('pre', pre),
        ('clf', RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                        max_depth=None, n_jobs=-1, random_state=42)),
    ]),
    'XGBoost': Pipeline([
        ('pre', pre),
        ('clf', xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1,
                                  subsample=0.9, colsample_bytree=0.9,
                                  objective='multi:softmax', num_class=3,
                                  eval_metric='mlogloss', random_state=42)),
    ],  # noqa
    ),
}

print('=' * 60)
print('TRAINING & EVALUATION')
print('=' * 60)
results = {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1m = f1_score(y_test, pred, average='macro')
    print(f'\n>> {name}')
    print(f'   Accuracy: {acc:.4f}   Macro-F1: {f1m:.4f}')
    print('   Classification report:')
    print(classification_report(y_test, pred, digits=3))
    results[name] = {'accuracy': acc, 'macro_f1': f1m}

# pick best by macro-F1
best = max(results, key=lambda k: results[k]['macro_f1'])
print(f'\nBEST MODEL: {best}  (macro-F1={results[best]["macro_f1"]:.4f})')

# save best model + metadata
joblib.dump(models[best], 'model/damage_model.joblib')
meta = {
    'model_name': best,
    'num_features': num_cols,
    'cat_features': cat_cols,
    'feature_order': num_cols + cat_cols,
    'metrics': results,
    'classes': [0, 1, 2],
    'label_map': {0: 'Low Damage (Grade 1)', 1: 'Medium Damage (Grade 2)', 2: 'High Damage (Grade 3)'},
}
with open('model/model_meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print('\nSaved -> model/damage_model.joblib + model/model_meta.json')
print('Done.')
