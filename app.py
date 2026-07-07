from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np

app = FastAPI(
    title="Heart Disease Prediction API",
    description="ML model (KNN/DT/SVM/RF) deployed as REST API",
    version="1.0.0"
)

# CORS - Allow Flutter app to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model files
try:
    model = joblib.load("heart_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")
    use_scaler = joblib.load("use_scaler.pkl")
    print(f"Model loaded: {type(model).__name__}")
    print(f"Features: {feature_names}")
    print(f"Uses scaler: {use_scaler}")
except FileNotFoundError as e:
    print(f"WARNING: Model files not found: {e}")
    print("Run: python train_model.py")
    model = None
    scaler = None
    feature_names = []
    use_scaler = False

class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    message: str
    risk_level: str
    model_used: str

@app.get("/")
def root():
    model_name = type(model).__name__ if model else "Not loaded"
    return {
        "message": "Heart Disease Prediction API",
        "model": model_name,
        "status": "running" if model else "model not loaded",
        "endpoints": {"predict": "POST /predict", "features": "GET /features"}
    }

@app.get("/features")
def get_features():
    return {"features": feature_names, "count": len(feature_names)}

@app.post("/predict", response_model=PredictionResponse)
def predict(data: PatientData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train_model.py first.")

    input_data = np.array([[
        data.age, data.sex, data.cp, data.trestbps, data.chol,
        data.fbs, data.restecg, data.thalach, data.exang,
        data.oldpeak, data.slope, data.ca, data.thal
    ]])

    # Scale if the best model requires it (KNN, SVM)
    if use_scaler:
        input_data = scaler.transform(input_data)

    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    if probability < 0.3:
        risk_level = "Low Risk"
    elif probability < 0.7:
        risk_level = "Moderate Risk"
    else:
        risk_level = "High Risk"

    message = "Heart Disease Detected" if prediction == 1 else "No Heart Disease Detected"

    return PredictionResponse(
        prediction=prediction,
        probability=round(probability, 4),
        message=message,
        risk_level=risk_level,
        model_used=type(model).__name__
    )

@app.post("/predict/batch")
def predict_batch(data_list: List[PatientData]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    for data in data_list:
        input_data = np.array([[
            data.age, data.sex, data.cp, data.trestbps, data.chol,
            data.fbs, data.restecg, data.thalach, data.exang,
            data.oldpeak, data.slope, data.ca, data.thal
        ]])
        if use_scaler:
            input_data = scaler.transform(input_data)
        pred = int(model.predict(input_data)[0])
        prob = float(model.predict_proba(input_data)[0][1])
        results.append({
            "prediction": pred,
            "probability": round(prob, 4),
            "risk": "High" if prob > 0.7 else "Low" if prob < 0.3 else "Moderate"
        })
    return {"results": results}
