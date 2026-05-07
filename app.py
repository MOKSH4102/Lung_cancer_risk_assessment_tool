# app.py - Main Flask Application
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Model configuration
MODEL_PATH = "lung_model.joblib"
FEATURE_COLUMNS = [
    "GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY",
    "PEER_PRESSURE", "CHRONIC DISEASE", "FATIGUE", "ALLERGY",
    "WHEEZING", "ALCOHOL", "COUGHING",
    "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN",
]

# Load model on startup
try:
    if os.path.exists(MODEL_PATH):
        model_bundle = joblib.load(MODEL_PATH)
        model = model_bundle["model"]
        feature_columns = model_bundle["feature_columns"]
        print("✅ Model loaded successfully!")
    else:
        print("⚠️ Model file not found. Using fallback prediction.")
        model = None
        feature_columns = FEATURE_COLUMNS
except Exception as e:
    print(f"⚠️ Error loading model: {e}")
    model = None
    feature_columns = FEATURE_COLUMNS

@app.route("/")
def home():
    """Main page route"""
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """Prediction API endpoint"""
    try:
        # Get form data
        data = request.get_json() if request.is_json else request.form
        
        # Extract and validate input data
        gender = 1 if data.get("gender") == "M" else 0
        age = int(data.get("AGE", 0))
        
        # Validate age
        if age < 1 or age > 120:
            return jsonify({
                "error": "Invalid age. Please enter age between 1 and 120.",
                "success": False
            }), 400
        
        # Build feature vector
        features = {
            "GENDER": gender,
            "AGE": age,
            "SMOKING": int(data.get("SMOKING", "1")),
            "YELLOW_FINGERS": int(data.get("YELLOW_FINGERS", "1")),
            "ANXIETY": int(data.get("ANXIETY", "1")),
            "PEER_PRESSURE": int(data.get("PEER_PRESSURE", "1")),
            "CHRONIC DISEASE": int(data.get("CHRONIC DISEASE", "1")),
            "FATIGUE": int(data.get("FATIGUE", "1")),
            "ALLERGY": int(data.get("ALLERGY", "1")),
            "WHEEZING": int(data.get("WHEEZING", "1")),
            "ALCOHOL": int(data.get("ALCOHOL", "1")),
            "COUGHING": int(data.get("COUGHING", "1")),
            "SHORTNESS OF BREATH": int(data.get("SHORTNESS OF BREATH", "1")),
            "SWALLOWING DIFFICULTY": int(data.get("SWALLOWING DIFFICULTY", "1")),
            "CHEST PAIN": int(data.get("CHEST PAIN", "1")),
        }
        
        # Create DataFrame for prediction
        X = pd.DataFrame([features], columns=feature_columns)
        
        # Make prediction
        if model is not None:
            try:
                # Use trained model
                probability = model.predict_proba(X)[0][1] * 100.0
            except Exception as e:
                print(f"Model prediction error: {e}")
                probability = calculate_fallback_risk(features)
        else:
            # Use fallback calculation
            probability = calculate_fallback_risk(features)
        
        # Determine risk level
        if probability <= 30:
            risk_level = "Low Risk"
            risk_class = "low"
            recommendation = "Continue maintaining healthy lifestyle habits. Regular check-ups are recommended."
            urgency = "routine"
        elif probability <= 60:
            risk_level = "Moderate Risk"
            risk_class = "moderate"
            recommendation = "Consider discussing with healthcare provider about screening options and lifestyle modifications."
            urgency = "monitor"
        else:
            risk_level = "High Risk"
            risk_class = "high"
            recommendation = "Please consult with a healthcare professional for comprehensive evaluation and screening."
            urgency = "urgent"
        
        # Prepare response
        response = {
            "success": True,
            "probability": round(probability, 1),
            "risk_level": risk_level,
            "risk_class": risk_class,
            "recommendation": recommendation,
            "urgency": urgency,
            "message": f"{risk_level} - {probability:.1f}% probability"
        }
        
        return jsonify(response)
        
    except ValueError as ve:
        return jsonify({
            "error": f"Invalid input data: {str(ve)}",
            "success": False
        }), 400
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({
            "error": "An error occurred during risk assessment. Please try again.",
            "success": False
        }), 500

def calculate_fallback_risk(features):
    """Fallback risk calculation when model is not available"""
    score = 0
    
    # Age factor (significant risk factor)
    age = features["AGE"]
    if age > 65:
        score += 25
    elif age > 50:
        score += 15
    elif age > 40:
        score += 8
    
    # Gender factor (males slightly higher risk)
    if features["GENDER"] == 1:  # Male
        score += 5
    
    # Risk factor weights (based on medical literature)
    weights = {
        "SMOKING": 20,  # Highest risk factor
        "CHRONIC DISEASE": 12,
        "SHORTNESS OF BREATH": 15,
        "COUGHING": 10,
        "WHEEZING": 12,
        "CHEST PAIN": 10,
        "YELLOW_FINGERS": 8,
        "SWALLOWING DIFFICULTY": 8,
        "FATIGUE": 6,
        "ALCOHOL": 5,
        "ALLERGY": 4,
        "ANXIETY": 3,
        "PEER_PRESSURE": 2
    }
    
    # Add weighted scores for present symptoms (value 2 means present)
    for factor, weight in weights.items():
        if features.get(factor, 1) == 2:
            score += weight
    
    # Add some variability and cap at 100%
    score += np.random.normal(0, 3)  # Small random component
    return min(100, max(0, score))

@app.route("/api/health")
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "version": "1.0.0"
    })

@app.errorhandler(404)
def not_found(error):
    return render_template("404.html"), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template("500.html"), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)