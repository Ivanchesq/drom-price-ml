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


class ListingRequest(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictionResponse(BaseModel):
    price_gbp: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Нет файла модели: {MODEL_PATH}")
    pipeline = load_pipeline(MODEL_PATH)
    yield


app = FastAPI(title="Airbnb price", lifespan=lifespan)


@app.post("/predict", response_model=PredictionResponse)
def predict(listing: ListingRequest) -> PredictionResponse:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    frame = pd.DataFrame([listing.model_dump()])[list(FEATURE_COLUMNS)]
    price = float(pipeline.predict(frame)[0])
    return PredictionResponse(price_gbp=round(price, 2))