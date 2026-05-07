# run.py - Application Runner
import os
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    print("Installing requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError:
        print("❌ Error installing requirements")
        sys.exit(1)

def train_model():
    """Train the model if it doesn't exist"""
    if not os.path.exists("lung_model.joblib"):
        print("🔄 Training model...")
        try:
            subprocess.check_call([sys.executable, "train_model.py"])
            print("✅ Model trained successfully!")
        except subprocess.CalledProcessError:
            print("⚠️ Error training model, using fallback prediction")
    else:
        print("✅ Model already exists!")

def run_app():
    """Run the Flask application"""
    print("🚀 Starting Flask application...")
    try:
        subprocess.check_call([sys.executable, "app.py"])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except subprocess.CalledProcessError:
        print("❌ Error running application")

def main():
    """Main function"""
    print("=" * 50)
    print("🫁 Lung Cancer Risk Assessment Application")
    print("=" * 50)
    
    # Install requirements
    install_requirements()
    
    # Train model
    train_model()
    
    # Run application
    run_app()

if __name__ == "__main__":
    main()