# train_model.py - Model Training Script
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import joblib
import numpy as np

# Configuration
CSV_PATH = "lung_cancer_dataset.csv"
MODEL_PATH = "lung_model.joblib"

# Feature columns (removed ALCOHOL from training features as mentioned in original)
FEATURE_COLUMNS = [
    "GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY",
    "PEER_PRESSURE", "CHRONIC DISEASE", "FATIGUE", "ALLERGY",
    "WHEEZING", "COUGHING",
    "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN",
]

# Column name normalization mapping
NORMALIZE_MAP = {
    "YELLOW FINGERS": "YELLOW_FINGERS",
    "PEER PRESSURE": "PEER_PRESSURE",
    "CHRONIC DISEASE": "CHRONIC DISEASE",
    "SHORTNESS OF BREATH": "SHORTNESS OF BREATH",
    "SWALLOWING DIFFICULTY": "SWALLOWING DIFFICULTY",
    "CHEST PAIN": "CHEST PAIN",
    "LUNG CANCER": "LUNG_CANCER",
}

def normalize_columns(cols):
    """Normalize column names to match expected format"""
    fixed = []
    for c in cols:
        key = c.strip().upper()
        key = " ".join(key.split())  # normalize spaces
        key = NORMALIZE_MAP.get(key, key)
        fixed.append(key)
    return fixed

def create_sample_dataset():
    """Create a sample dataset if CSV doesn't exist"""
    print("📊 Creating sample dataset...")
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'GENDER': np.random.choice(['M', 'F'], n_samples),
        'AGE': np.random.randint(20, 80, n_samples),
        'SMOKING': np.random.choice([1, 2], n_samples, p=[0.7, 0.3]),
        'YELLOW_FINGERS': np.random.choice([1, 2], n_samples, p=[0.8, 0.2]),
        'ANXIETY': np.random.choice([1, 2], n_samples, p=[0.6, 0.4]),
        'PEER_PRESSURE': np.random.choice([1, 2], n_samples, p=[0.7, 0.3]),
        'CHRONIC DISEASE': np.random.choice([1, 2], n_samples, p=[0.8, 0.2]),
        'FATIGUE': np.random.choice([1, 2], n_samples, p=[0.6, 0.4]),
        'ALLERGY': np.random.choice([1, 2], n_samples, p=[0.7, 0.3]),
        'WHEEZING': np.random.choice([1, 2], n_samples, p=[0.75, 0.25]),
        'ALCOHOL': np.random.choice([1, 2], n_samples, p=[0.6, 0.4]),
        'COUGHING': np.random.choice([1, 2], n_samples, p=[0.7, 0.3]),
        'SHORTNESS OF BREATH': np.random.choice([1, 2], n_samples, p=[0.8, 0.2]),
        'SWALLOWING DIFFICULTY': np.random.choice([1, 2], n_samples, p=[0.9, 0.1]),
        'CHEST PAIN': np.random.choice([1, 2], n_samples, p=[0.75, 0.25]),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable based on risk factors
    risk_score = (
        (df['AGE'] > 50).astype(int) * 0.3 +
        (df['SMOKING'] == 2).astype(int) * 0.4 +
        (df['CHRONIC DISEASE'] == 2).astype(int) * 0.2 +
        (df['SHORTNESS OF BREATH'] == 2).astype(int) * 0.3 +
        (df['COUGHING'] == 2).astype(int) * 0.2 +
        np.random.normal(0, 0.1, n_samples)
    )
    
    # Convert to binary outcome
    df['LUNG_CANCER'] = (risk_score > np.percentile(risk_score, 80)).astype(int)
    df['LUNG_CANCER'] = df['LUNG_CANCER'].map({0: 'NO', 1: 'YES'})
    
    df.to_csv(CSV_PATH, index=False)
    print(f"✅ Sample dataset saved to {CSV_PATH}")
    return df

def main():
    """Main training function"""
    print(f"🚀 Starting lung cancer risk model training...")
    
    # Load or create dataset
    try:
        print(f"📂 Loading dataset: {CSV_PATH}")
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        print(f"⚠️ Dataset not found at {CSV_PATH}")
        df = create_sample_dataset()
    
    # Normalize column names
    df.columns = normalize_columns(df.columns)
    
    print(f"📊 Dataset shape: {df.shape}")
    print(f"📋 Columns: {list(df.columns)}")
    
    # Data preprocessing
    if df["GENDER"].dtype == object:
        df["GENDER"] = df["GENDER"].str.strip().str.upper().map({"M": 1, "F": 0})
    
    if df["LUNG_CANCER"].dtype == object:
        df["LUNG_CANCER"] = df["LUNG_CANCER"].str.strip().str.upper().map({"YES": 1, "NO": 0})
    
    # Ensure all required features exist
    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        raise ValueError(f"⌚ Dataset missing required columns: {missing_features}")
    
    # Prepare features and target
    X = df[FEATURE_COLUMNS]
    y = df["LUNG_CANCER"]
    
    print(f"✅ Features: {len(X.columns)}")
    print(f"✅ Target distribution: {y.value_counts().to_dict()}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"📈 Training samples: {len(X_train)}")
    print(f"📊 Testing samples: {len(X_test)}")
    
    # Train models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    
    for name, model in models.items():
        print(f"\n🔥 Training {name}...")
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        try:
            auc_score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            print(f"✅ {name} - Accuracy: {accuracy:.4f}, AUC: {auc_score:.4f}")
        except:
            auc_score = accuracy
            print(f"✅ {name} - Accuracy: {accuracy:.4f}")
        
        if auc_score > best_score:
            best_score = auc_score
            best_model = model
            best_name = name
    
    print(f"\n🏆 Best model: {best_name} (Score: {best_score:.4f})")
    
    # Final evaluation
    y_pred = best_model.predict(X_test)
    print(f"\n📊 Final Model Performance:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    model_bundle = {
        "model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "model_type": best_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "features_info": {col: f"Feature {i+1}" for i, col in enumerate(FEATURE_COLUMNS)}
    }
    
    joblib.dump(model_bundle, MODEL_PATH)
    print(f"💾 Model saved successfully to: {MODEL_PATH}")

if __name__ == "__main__":
    main()