import os
import pickle
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd

app = FastAPI(title="ML-DL-Ops API")

# Путь к модели 
MODEL_PATH = Path(os.getenv("MODEL_PATH", "model.pkl"))
pipeline = None

@app.on_event("startup")
def load_model():
    global pipeline
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Модель не найдена по пути {MODEL_PATH.absolute()}")
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    print(f"Модель успешно загружена из {MODEL_PATH}")

#выходные данные
class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: Optional[float] = None
    bedrooms: Optional[float] = None
    beds: Optional[float] = None
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

@app.post("/predict")
def predict(features: ListingFeatures):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель еще не загружена")
    
    #  JSON в DataFrame 
    input_data = pd.DataFrame([features.model_dump()])
    
    try:
        prediction = pipeline.predict(input_data)[0]
        return {"predicted_price": round(float(prediction), 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": pipeline is not None}