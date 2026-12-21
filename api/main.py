from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from database.db import (
    get_predictions,
    init_db,
    save_prediction,
)

from src.predict import (
    load_model,
    predict_churn,
)


class PredictionRequest(BaseModel):
    customer: dict[str, Any] = Field(min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI):

    init_db()

    app.state.model = load_model()

    yield


app = FastAPI(
    title="Telco Churn Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():

    return {
        "status": "healthy",
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        result = predict_churn(
            request.customer,
            model=app.state.model,
        )

    except (ValueError, TypeError) as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    record_id = save_prediction(
        result["prediction"],
        result["churn_probability"],
    )

    return {
        "id": record_id,
        **result,
    }


@app.get("/predictions")
def history():

    return get_predictions()