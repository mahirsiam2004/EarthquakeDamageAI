"""
Earthquake Damage Grade — Flask web app.
Serves the premium predictor UI and a /predict API that uses the trained
scikit-learn pipeline (preprocessing + classifier) saved by train_model.py.
Run:  .venv/Scripts/python.exe app.py   ->  http://localhost:5000
"""
import json, os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder='static')

MODEL = joblib.load('model/damage_model.joblib')
with open('model/model_meta.json') as f:
    META = json.load(f)
CLASS_NAMES = ['Low Damage (Grade 1)', 'Medium Damage (Grade 2)', 'High Damage (Grade 3)']
GRADE_HEX = ['#34C759', '#FF9500', '#FF3B30']

# columns the pipeline was trained on, in order
NUM = META['num_features']
CAT = META['cat_features']
ALL_COLS = NUM + CAT

# categorical value options for the form (mirror the generator)
OPTIONS = {
    'land_surface_condition': ['t', 'o', 's'],
    'foundation_type': ['r', 'h', 'w', 'u', 'x'],
    'roof_type': ['n', 'q', 'x'],
    'ground_floor_type': ['f', 'm', 's', 'v', 'x', 'z'],
    'other_floor_type': ['j', 'h', 's', 'l', 'x'],
    'position': ['j', 'o', 's', 't'],
    'plan_configuration': ['a', 'c', 'd', 'f', 'm', 'n', 'o', 'q', 's', 'u', 'x'],
    'legal_ownership_status': ['v', 'h', 'r', 'a', 'w', 'l'],
}
SUPER = ['has_superstructure_adobe_mud', 'has_superstructure_mud_mortar_stone',
         'has_superstructure_stone_flag', 'has_superstructure_cement_mortar_stone',
         'has_superstructure_mud_mortar_brick', 'has_superstructure_cement_mortar_brick',
         'has_superstructure_timber', 'has_superstructure_bamboo',
         'has_superstructure_rc_non_engineered', 'has_superstructure_rc_engineered',
         'has_superstructure_other']
SECONDARY = ['has_secondary_use_agriculture', 'has_secondary_use_hotel',
             'has_secondary_use_rental', 'has_secondary_use_institution',
             'has_secondary_use_school', 'has_secondary_use_industry',
             'has_secondary_use_health_post', 'has_secondary_use_gov_office',
             'has_secondary_use_police', 'has_secondary_use_other']


def build_row(data):
    """Construct a full training-style row from form data, defaults for missing."""
    row = {c: 0 for c in ALL_COLS}
    for c in NUM:
        row[c] = float(data.get(c, 0))
    for c in CAT:
        if c in OPTIONS:
            row[c] = data.get(c, OPTIONS[c][0])
    # superstructure: exactly one hot
    sup = data.get('superstructure', 'has_superstructure_mud_mortar_brick')
    if sup in SUPER:
        row[sup] = 1
    # secondary uses off by default (could be toggled later)
    return row


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/api/options')
def api_options():
    return jsonify({'options': OPTIONS, 'superstructure': SUPER,
                    'classes': CLASS_NAMES})


@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    row = build_row(data)
    X = pd.DataFrame([row], columns=ALL_COLS)
    try:
        proba = MODEL.predict_proba(X)[0]
        pred = int(MODEL.predict(X)[0])
    except Exception as e:
        return jsonify({'error': str(e)}), 400
    result = {
        'grade': int(pred) + 1,
        'label': CLASS_NAMES[pred],
        'color': GRADE_HEX[pred],
        'confidence': round(float(proba[pred]) * 100, 1),
        'probabilities': {CLASS_NAMES[i]: round(float(proba[i]) * 100, 1) for i in range(3)},
    }
    return jsonify(result)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
