import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.sklearn
import os

app = FastAPI(title="Wine Quality Prediction API")

# Load model at startup
# In a real production scenario, you might fetch the model from a remote MLflow server
# or load a specific version. For this demo, we assume the model is available locally
# in 'mlruns' or we can look for the latest run.

model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        # Try to find the latest run in the default experiment (experiment_id '0')
        # This assumes the training script has been run at least once locally.
        print("Attempting to load latest model from MLflow...")
        try:
            # Get the last run ID
            df = mlflow.search_runs(experiment_ids=["0"], order_by=["start_time DESC"], max_results=1)
            if df.empty:
                print("No MLflow runs found. Model not loaded.")
                return
            
            run_id = df.iloc[0]["run_id"]
            model_uri = f"runs:/{run_id}/model"
            print(f"Loading model from URI: {model_uri}")
            model = mlflow.sklearn.load_model(model_uri)
            print("Model loaded successfully.")
        except Exception as e:
             print(f"Error searching/loading from MLflow: {e}. Attempting to load 'model.pkl' fallback if exists (not implemented).")
    except Exception as e:
        print(f"Failed to load model: {e}")

class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

@app.post("/predict")
def predict(features: WineFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to DataFrame (feature names must match training columns)
        # Note: The keys in the Pydantic model must match the columns expected by the model.
        # We might need to map them if names differ, but here we assume snake_case matches.
        # The dataset columns are: "fixed acidity", "volatile acidity", etc. 
        # Pydantic uses underscores. We need to rename them.
        
        input_data = {
            "fixed acidity": [features.fixed_acidity],
            "volatile acidity": [features.volatile_acidity],
            "citric acid": [features.citric_acid],
            "residual sugar": [features.residual_sugar],
            "chlorides": [features.chlorides],
            "free sulfur dioxide": [features.free_sulfur_dioxide],
            "total sulfur dioxide": [features.total_sulfur_dioxide],
            "density": [features.density],
            "pH": [features.pH],
            "sulphates": [features.sulphates],
            "alcohol": [features.alcohol]
        }
        
        df_input = pd.DataFrame(input_data)
        prediction = model.predict(df_input)
        return {"prediction": float(prediction[0])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}
