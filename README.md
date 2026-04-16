# PSL Low Score Predictor — Flask App

A production-ready Flask web app built from **PSL_LowestScore.ipynb**.  
Uses an SVM model to predict whether a batting team will score below 120 runs.

---

## Project Structure

```
psl_flask_app/
│
├── app.py                  ← Flask app (all routes + ML logic)
├── requirements.txt        ← Python dependencies
│
├── data/
│   └── Lowest totals.csv   ← ⚠️  YOU MUST PLACE THIS FILE HERE
│
├── templates/
│   └── index.html          ← Single-page UI
│
└── static/                 ← (optional) for extra CSS/JS/images
```

---

## Setup Steps

### 1. Install dependencies
```bash
cd psl_flask_app
pip install -r requirements.txt
```

### 2. Add the CSV data file
Copy your dataset into the `data/` folder:
```
psl_flask_app/data/Lowest totals.csv
```
The CSV must have these columns:
`Team, Opposition, Score, Inns, Ground, Overs, RR`

### 3. Run the app
```bash
python app.py
```
Open your browser at: **http://localhost:5000**

---

## How It Connects to the Notebook

| Notebook step               | Where it lives in app.py          |
|-----------------------------|-----------------------------------|
| Load CSV & clean data       | `train_and_save_model()` function  |
| Feature engineering         | `train_and_save_model()` function  |
| Encode team/ground labels   | `LabelEncoder` instances (global) |
| Train SVM (RBF kernel)      | `train_and_save_model()` function  |
| Save model with joblib      | `MODEL_FILES` dict → `.pkl` files |
| `predict_low_score()` func  | `/api/predict` route              |
| Load saved model            | `load_saved_model()` function     |

---

## API Endpoints

| Method | Endpoint        | Description                                  |
|--------|-----------------|----------------------------------------------|
| GET    | `/`             | Web UI                                       |
| POST   | `/api/train`    | Train model on CSV and save to disk          |
| GET    | `/api/model-info` | Model accuracy stats + available teams    |
| POST   | `/api/predict`  | Predict score risk for a match scenario      |
| GET    | `/api/teams`    | List of known teams & grounds                |

### Example `/api/predict` request
```json
POST /api/predict
{
  "team":         "Qalandars",
  "opposition":   "Zalmi",
  "ground":       "Lahore",
  "innings":      1,
  "run_rate":     5.2,
  "overs_faced":  15.0,
  "wickets_lost": 5
}
```

### Example response
```json
{
  "prediction":   1,
  "label":        "VERY LOW SCORE (<120 runs)",
  "confidence":   87.4,
  "risk":         "high",
  "prob_normal":  12.6,
  "prob_low":     87.4
}
```

---

## Model Persistence (How pkl Files Work)

On the **first run** the app trains from CSV and creates:
```
psl_low_score_svm.pkl
psl_scaler.pkl
psl_team_encoder.pkl
psl_opposition_encoder.pkl
psl_ground_encoder.pkl
```

On **subsequent runs** `load_saved_model()` loads these instantly — no retraining needed.

You can also retrain at any time by clicking **Train Model** in the UI or calling `POST /api/train`.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Data file not found` | Put `Lowest totals.csv` in the `data/` folder |
| `ValueError: unknown label` | Team/ground not in training data — use the dropdown values |
| Port 5000 in use | Run with `python app.py --port 5001` or change port in `app.py` |
| Model not trained after restart | Click "Train Model" or ensure `.pkl` files exist |
