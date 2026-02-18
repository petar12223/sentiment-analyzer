from pydantic import BaseModel, field_validator
from typing import List, Optional


class TextInput(BaseModel):
    """Request model for single text sentiment analysis."""
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Text cannot be empty")
        return v.strip()


class BatchTextInput(BaseModel):
    """Request model for batch text sentiment analysis."""
    texts: List[str]

    @field_validator("texts")
    @classmethod
    def texts_must_not_be_empty(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("Texts list cannot be empty")
        for i, text in enumerate(v):
            if not text or not text.strip():
                raise ValueError(f"Text at index {i} cannot be empty")
        return [text.strip() for text in v]


class SentimentResult(BaseModel):
    """Response model for sentiment analysis result."""
    text: str
    sentiment: str
    confidence: float


class BatchSentimentResult(BaseModel):
    """Response model for batch sentiment analysis results."""
    results: List[SentimentResult]


class ComparisonResult(BaseModel):
    """Response model for model comparison."""
    text: str
    vader: SentimentResult
    textblob: SentimentResult
    multilingual: SentimentResult


class ErrorResponse(BaseModel):
    """Response model for error responses."""
    error: str
    status: int
