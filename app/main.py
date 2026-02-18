from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import ValidationError

from app.models import (
    TextInput,
    BatchTextInput,
    SentimentResult,
    BatchSentimentResult,
    ComparisonResult,
    ErrorResponse,
)
from app.analyzer import SentimentAnalyzer

app = FastAPI(
    title="Sentiment Analyzer API",
    description=(
        "REST API for sentiment analysis of English and Croatian text. "
        "Supports single and batch analysis using VADER, TextBlob, and multilingual models."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = SentimentAnalyzer()


# ---------- API Endpoints ----------


@app.post(
    "/analyze",
    response_model=SentimentResult,
    responses={400: {"model": ErrorResponse}},
    summary="Analyze sentiment of a single text",
    tags=["Sentiment Analysis"],
)
def analyze_sentiment(
    payload: TextInput,
    model: str = Query(
        default="vader",
        enum=["vader", "textblob", "multilingual"],
        description="ML model to use for analysis",
    ),
):
    """
    Analyze the sentiment of a single text string.

    - **text**: The text to analyze (must not be empty).
    - **model**: Choose `vader` (default), `textblob`, or `multilingual` (supports Croatian).

    Returns the original text, detected sentiment (`positive`, `negative`, or
    `neutral`), and a confidence score between 0 and 1.
    """
    result = analyzer.analyze(payload.text, model=model)
    return result


@app.post(
    "/analyze/batch",
    response_model=BatchSentimentResult,
    responses={400: {"model": ErrorResponse}},
    summary="Analyze sentiment of multiple texts",
    tags=["Sentiment Analysis"],
)
def analyze_batch(
    payload: BatchTextInput,
    model: str = Query(
        default="vader",
        enum=["vader", "textblob", "multilingual"],
        description="ML model to use for analysis",
    ),
):
    """
    Analyze the sentiment of multiple texts in a single request.

    - **texts**: A list of text strings to analyze.
    - **model**: Choose `vader` (default), `textblob`, or `multilingual` (supports Croatian).

    Returns a list of sentiment results, one per input text.
    """
    results = [analyzer.analyze(text, model=model) for text in payload.texts]
    return {"results": results}


@app.post(
    "/analyze/compare",
    response_model=ComparisonResult,
    responses={400: {"model": ErrorResponse}},
    summary="Compare VADER, TextBlob, and Multilingual results",
    tags=["Model Comparison"],
)
def compare_models(payload: TextInput):
    """
    Analyze the same text with VADER, TextBlob, and the multilingual model,
    returning results side by side for comparison.
    """
    return analyzer.compare(payload.text)


# ---------- Custom Validation Error Handler ----------


from fastapi.exceptions import RequestValidationError
from fastapi.requests import Request
from fastapi.responses import JSONResponse


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return a clean 400 error for validation failures."""
    errors = exc.errors()
    # Extract the most relevant error message
    for error in errors:
        if "Text cannot be empty" in str(error.get("msg", "")):
            return JSONResponse(
                status_code=400,
                content={"error": "Text cannot be empty", "status": 400},
            )
        if "Texts list cannot be empty" in str(error.get("msg", "")):
            return JSONResponse(
                status_code=400,
                content={"error": "Texts list cannot be empty", "status": 400},
            )
    # Generic validation error
    messages = "; ".join(
        e.get("msg", "Invalid input") for e in errors
    )
    return JSONResponse(
        status_code=400,
        content={"error": messages, "status": 400},
    )


# ---------- Frontend (Bonus) ----------

import os

static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(os.path.join(static_dir, "index.html"))
