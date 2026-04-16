from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

app = Flask(__name__)
CORS(app)

# ─── Global model objects ────────────────────────────────────────────────────
svm_model = None
scaler    = None
le_team   = None
le_opp    = None
le_ground = None
model_info = {}

MODEL_FILES = {
    'model':   'psl_low_score_svm.pkl',
    'scaler':  'psl_scaler.pkl',
    'team':    'psl_team_encoder.pkl',
    'opp':     'psl_opposition_encoder.pkl',
    'ground':  'psl_ground_encoder.pkl',
}

DATA_PATH = os.path.join('data', 'Lowest totals.csv')


# ─── Helpers ─────────────────────────────────────────────────────────────────

def extract_wickets(score_str):
    try:
        if '/' in str(score_str):
            return int(str(score_str).split('/')[1])
        return 10
    except:
        return 10


def train_and_save_model():
    """Train the SVM on the CSV data and persist all artefacts to disk."""
    global svm_model, scaler, le_team, le_opp, le_ground, model_info

    print("📂 Loading data …")
    df = pd.read_csv(DATA_PATH)

    # ── Cleaning ──────────────────────────────────────────────────────────────
    df['Opposition']  = df['Opposition'].str.replace('v ', '', regex=False)
    df['Score_Runs']  = df['Score'].astype(str).str.split('/').str[0].astype(int)
    df['VeryLow']     = (df['Score_Runs'] < 120).astype(int)

    # ── Feature engineering ───────────────────────────────────────────────────
    le_team   = LabelEncoder()
    le_opp    = LabelEncoder()
    le_ground = LabelEncoder()

    df['Team_Enc']        = le_team.fit_transform(df['Team'])
    df['Opposition_Enc']  = le_opp.fit_transform(df['Opposition'])
    df['Ground_Enc']      = le_ground.fit_transform(df['Ground'])
    df['Innings_Num']     = df['Inns'].astype(int)
    df['RR']              = pd.to_numeric(df['RR'],    errors='coerce')
    df['Overs_Faced']     = pd.to_numeric(df['Overs'], errors='coerce')
    df['Wickets_Lost']    = df['Score'].apply(extract_wickets)

    features = ['Team_Enc', 'Opposition_Enc', 'Ground_Enc',
                'Innings_Num', 'RR', 'Overs_Faced', 'Wickets_Lost']
    X = df[features].dropna()
    y = df['VeryLow'].loc[X.index]

    # ── Train / test split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ── SVM ──────────────────────────────────────────────────────────────────
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale',
                    random_state=42, probability=True)
    svm_model.fit(X_train_scaled, y_train)

    cv_scores    = cross_val_score(svm_model, X_train_scaled, y_train, cv=5)
    y_pred       = svm_model.predict(X_test_scaled)
    test_acc     = accuracy_score(y_test, y_pred)
    cm           = confusion_matrix(y_test, y_pred).tolist()
    report       = classification_report(
                        y_test, y_pred,
                        target_names=['Normal (≥120)', 'Very Low (<120)'],
                        output_dict=True)

    model_info = {
        'cv_accuracy':    round(float(cv_scores.mean()), 4),
        'cv_std':         round(float(cv_scores.std() * 2), 4),
        'test_accuracy':  round(float(test_acc), 4),
        'confusion_matrix': cm,
        'report':         report,
        'total_matches':  int(len(df)),
        'very_low_count': int(df['VeryLow'].sum()),
        'teams':          sorted(le_team.classes_.tolist()),
        'grounds':        sorted(le_ground.classes_.tolist()),
    }

    # ── Save artefacts ────────────────────────────────────────────────────────
    joblib.dump(svm_model, MODEL_FILES['model'])
    joblib.dump(scaler,    MODEL_FILES['scaler'])
    joblib.dump(le_team,   MODEL_FILES['team'])
    joblib.dump(le_opp,    MODEL_FILES['opp'])
    joblib.dump(le_ground, MODEL_FILES['ground'])

    print(f"✅ Model trained  |  CV acc: {cv_scores.mean():.3f}  |  Test acc: {test_acc:.3f}")
    return model_info


def load_saved_model():
    """Load all artefacts from disk (if they exist)."""
    global svm_model, scaler, le_team, le_opp, le_ground, model_info

    if not all(os.path.exists(f) for f in MODEL_FILES.values()):
        return False

    svm_model = joblib.load(MODEL_FILES['model'])
    scaler    = joblib.load(MODEL_FILES['scaler'])
    le_team   = joblib.load(MODEL_FILES['team'])
    le_opp    = joblib.load(MODEL_FILES['opp'])
    le_ground = joblib.load(MODEL_FILES['ground'])

    model_info = {
        'teams':   sorted(le_team.classes_.tolist()),
        'grounds': sorted(le_ground.classes_.tolist()),
        'loaded_from_disk': True,
    }
    print("✅ Model loaded from saved files.")
    return True


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/train', methods=['POST'])
def train():
    if not os.path.exists(DATA_PATH):
        return jsonify({'error': f'Data file not found at {DATA_PATH}. '
                                  'Please place "Lowest totals.csv" inside the data/ folder.'}), 400
    try:
        info = train_and_save_model()
        return jsonify({'success': True, 'model_info': info})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/model-info')
def get_model_info():
    if svm_model is None:
        return jsonify({'trained': False})
    return jsonify({'trained': True, **model_info})


@app.route('/api/predict', methods=['POST'])
def predict():
    if svm_model is None:
        return jsonify({'error': 'Model not trained yet. Click "Train Model" first.'}), 400

    data = request.json
    required = ['team', 'opposition', 'ground', 'innings', 'run_rate', 'overs_faced', 'wickets_lost']
    missing  = [k for k in required if k not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        team_enc   = le_team.transform([data['team']])[0]
        opp_enc    = le_opp.transform([data['opposition']])[0]
        ground_enc = le_ground.transform([data['ground']])[0]
    except ValueError as e:
        return jsonify({'error': str(e),
                        'available_teams':  le_team.classes_.tolist(),
                        'available_grounds': le_ground.classes_.tolist()}), 400

    features = np.array([[
        team_enc, opp_enc, ground_enc,
        int(data['innings']),
        float(data['run_rate']),
        float(data['overs_faced']),
        int(data['wickets_lost']),
    ]])

    scaled      = scaler.transform(features)
    prediction  = int(svm_model.predict(scaled)[0])
    probability = svm_model.predict_proba(scaled)[0]

    if prediction == 1:
        label      = 'VERY LOW SCORE (<120 runs)'
        confidence = round(float(probability[1]) * 100, 1)
        risk       = 'high'
    else:
        label      = 'NORMAL SCORE (≥120 runs)'
        confidence = round(float(probability[0]) * 100, 1)
        risk       = 'low'

    return jsonify({
        'prediction':  prediction,
        'label':       label,
        'confidence':  confidence,
        'risk':        risk,
        'prob_normal': round(float(probability[0]) * 100, 1),
        'prob_low':    round(float(probability[1]) * 100, 1),
    })


@app.route('/api/teams')
def get_teams():
    if svm_model is None:
        return jsonify({'error': 'Model not trained yet.'}), 400
    return jsonify({
        'teams':   le_team.classes_.tolist(),
        'grounds': le_ground.classes_.tolist(),
    })


# ─── Startup ─────────────────────────────────────────────────────────────────

if not load_saved_model() and os.path.exists(DATA_PATH):
    print("No saved model found — training now …")
    train_and_save_model()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
