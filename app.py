import os
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH_DEFAULT = Path(os.getenv("MODEL_PATH", "model.pkl"))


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


def load_pipeline(path: Path) -> object:
    if not path.exists():
        raise RuntimeError(f"Модель не найдена по пути {path.absolute()}")
    with open(path, "rb") as f:
        return pickle.load(f)


def create_app(model_path: Path | None = None) -> FastAPI:
    app = FastAPI(title="ML-DL-Ops API")
    resolved_path = Path(model_path) if model_path is not None else MODEL_PATH_DEFAULT
    state = {"pipeline": None}

    def get_pipeline():
        if state["pipeline"] is None:
            state["pipeline"] = load_pipeline(resolved_path)
        return state["pipeline"]

    @app.get("/health")
    def health_check():
        return {"status": "ok", "model_loaded": state["pipeline"] is not None}

    @app.post("/predict")
    def predict(features: ListingFeatures):
        pipeline = get_pipeline()
        input_data = pd.DataFrame([features.model_dump()])
        try:
            prediction = pipeline.predict(input_data)[0]
            return {"predicted_price": round(float(prediction), 2)}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app



app = create_app()