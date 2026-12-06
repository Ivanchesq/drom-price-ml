"""Загружает готовый Pipeline и отвечает на POST /predict."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.preprocessing import FEATURE_COLUMNS, load_pipeline

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/app/models/model.pkl"))
pipeline = None


class CarRequest(BaseModel):
    car_name: str
    year: float
    engine_volume: float
    power: float
    mileage: float
    engine_type: str
    transmission: str
    drive: str
    wheel: str
    color: str
    body_type: str
    macro_region: str


class PredictionResponse(BaseModel):
    price_rub: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Нет файла модели: {MODEL_PATH}")
    pipeline = load_pipeline(MODEL_PATH)
    yield


app = FastAPI(title="Drom price", lifespan=lifespan)


@app.post("/predict", response_model=PredictionResponse)
def predict(car: CarRequest) -> PredictionResponse:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    frame = pd.DataFrame([car.model_dump()])[list(FEATURE_COLUMNS)]
    price = float(pipeline.predict(frame)[0])
    return PredictionResponse(price_rub=round(price, 2))