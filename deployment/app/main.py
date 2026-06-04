from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .config import settings
from .predictor import Predictor
from .schemas import BatchRequest, BatchResponse, HealthResponse

predictor: Predictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = Predictor(str(settings.artifact_abs_path))
    yield


app = FastAPI(
    title="Housing Price Prediction API",
    description=(
        "Batch prediction service for real estate pricing. "
        "Accepts raw records in the same format as the source CSV "
        "and applies the full preprocessing pipeline internally."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/predict", response_model=BatchResponse)
async def predict_batch(request: BatchRequest):
    """Predict housing prices for a batch of properties.

    The batch size is limited to ``APP_MAX_BATCH_SIZE`` (default 100).
    Fields may be omitted — missing values are imputed with training-set
    medians (numeric) or modes (categorical).
    """
    batch_size = len(request.items)
    if batch_size > settings.max_batch_size:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Batch size {batch_size} exceeds the limit "
                f"of {settings.max_batch_size}."
            ),
        )

    items = [item.model_dump(by_alias=True) for item in request.items]
    predictions = predictor.predict(items)

    return BatchResponse(predictions=predictions, count=len(predictions))


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None,
        max_batch_size=settings.max_batch_size,
    )
