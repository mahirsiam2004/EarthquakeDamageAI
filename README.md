# Earthquake Damage Grade Prediction — AI Project

Multi-class classification of building damage grade (1 = Low, 2 = Medium, 3 = High)
after an earthquake, from building/geo features.

**Coursework AI project** — 1–3 members, Regression/Classification track.
Deliverables covered: 1) EDA, 2) Data Preprocessing, 3) ML algorithm implementation + a working frontend.

## Project structure
```
EarthquakeDamageAI/
├─ generate_dataset.py     # synthetic but signal-rich dataset (Gorkha-2015 schema)
├─ generated_data/
│   ├─ train.csv           # 9,000 rows, 40 cols, realistic imbalanced split
│   └─ demo_input.csv      # sample rows for live demo
├─ eda.py                  # exploratory analysis + 5 figures
├─ eda/figures/*.png       # distribution, superstructure rate, boxplots, correlation, age trend
├─ train_model.py          # preprocessing + LR / RandomForest / XGBoost, saves best model
├─ model/
│   ├─ damage_model.joblib # trained pipeline (preprocessing + classifier)
│   └─ model_meta.json     # feature list + metrics + labels
├─ app.py                  # Flask API + serves the UI
└─ static/index.html       # premium Apple-style predictor frontend
```

## Run it
```bash
cd EarthquakeDamageAI
uv venv .venv && .venv/Scripts/activate
uv pip install pandas numpy scikit-learn joblib matplotlib seaborn xgboost flask

# 1. dataset
.venv/Scripts/python.exe generate_dataset.py
# 2. EDA (figures -> eda/figures/)
.venv/Scripts/python.exe eda.py
# 3. train model
.venv/Scripts/python.exe train_model.py
# 4. launch frontend
.venv/Scripts/python.exe app.py
# open http://localhost:5000
```

## Results (validation, 20% hold-out)
- LogisticRegression (best): macro-F1 ≈ 0.61, accuracy ≈ 0.76
- RandomForest / XGBoost close behind; grade-3 (minority, ~4%) has lower recall — expected with imbalance.

## Use the REAL Kaggle data
The official "Earthquake - Gorkha, Nepal 2015" competition `train.csv` uses the same
column schema. Drop it in place of `generated_data/train.csv` and re-run `train_model.py`.
No code changes needed (the pipeline handles encoding/scaling automatically).

## Dataset / target
- `damage_grade`: 1 (low), 2 (medium), 3 (high) — **classification target**
- Features: geo ids, floors, age, area/height %, land surface, foundation/roof/position,
  plan config, legal status, 11 superstructure one-hots, 10 secondary-use one-hots, families.
