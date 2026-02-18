import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


# ---------- POST /analyze ----------


class TestAnalyzeEndpoint:
    """Tests for the single-text sentiment analysis endpoint."""

    def test_positive_sentiment(self):
        response = client.post("/analyze", json={"text": "I love this product! It's amazing!"})
        assert response.status_code == 200
        data = response.json()
        assert data["sentiment"] == "positive"
        assert 0 <= data["confidence"] <= 1
        assert data["text"] == "I love this product! It's amazing!"

    def test_negative_sentiment(self):
        response = client.post(
            "/analyze",
            json={"text": "Terrible experience. The service was slow and the food was cold."},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["sentiment"] == "negative"
        assert 0 <= data["confidence"] <= 1

    def test_neutral_sentiment(self):
        response = client.post("/analyze", json={"text": "The meeting is scheduled for 3 PM."})
        assert response.status_code == 200
        data = response.json()
        assert data["sentiment"] in ("positive", "negative", "neutral")
        assert 0 <= data["confidence"] <= 1

    def test_empty_text_returns_400(self):
        response = client.post("/analyze", json={"text": ""})
        assert response.status_code == 400
        data = response.json()
        assert "error" in data
        assert data["status"] == 400

    def test_whitespace_only_text_returns_400(self):
        response = client.post("/analyze", json={"text": "   "})
        assert response.status_code == 400
        data = response.json()
        assert "error" in data

    def test_missing_text_field_returns_400(self):
        response = client.post("/analyze", json={})
        assert response.status_code == 400

    def test_model_selection_vader(self):
        response = client.post("/analyze?model=vader", json={"text": "Great job!"})
        assert response.status_code == 200
        assert response.json()["sentiment"] == "positive"

    def test_model_selection_textblob(self):
        response = client.post("/analyze?model=textblob", json={"text": "Great job!"})
        assert response.status_code == 200
        assert response.json()["sentiment"] == "positive"

    def test_model_selection_multilingual(self):
        response = client.post("/analyze?model=multilingual", json={"text": "Great job!"})
        assert response.status_code == 200
        assert response.json()["sentiment"] in ("positive", "negative", "neutral")
        assert 0 <= response.json()["confidence"] <= 1


# ---------- POST /analyze/batch ----------


class TestBatchEndpoint:
    """Tests for the batch sentiment analysis endpoint."""

    def test_batch_analysis(self):
        response = client.post(
            "/analyze/batch",
            json={"texts": ["I love it!", "I hate it!", "It is okay."]},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 3

    def test_batch_empty_list_returns_400(self):
        response = client.post("/analyze/batch", json={"texts": []})
        assert response.status_code == 400

    def test_batch_empty_string_in_list_returns_400(self):
        response = client.post("/analyze/batch", json={"texts": ["hello", ""]})
        assert response.status_code == 400


# ---------- POST /analyze/compare ----------


class TestCompareEndpoint:
    """Tests for the model comparison endpoint."""

    def test_compare_models(self):
        response = client.post(
            "/analyze/compare",
            json={"text": "This movie was absolutely fantastic!"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "vader" in data
        assert "textblob" in data
        assert "multilingual" in data
        assert data["vader"]["sentiment"] in ("positive", "negative", "neutral")
        assert data["textblob"]["sentiment"] in ("positive", "negative", "neutral")
        assert data["multilingual"]["sentiment"] in ("positive", "negative", "neutral")

    def test_compare_empty_text_returns_400(self):
        response = client.post("/analyze/compare", json={"text": ""})
        assert response.status_code == 400


# ---------- Croatian Language Support ----------


class TestCroatianLanguage:
    """Tests for Croatian text sentiment analysis using the multilingual model."""

    def test_croatian_positive(self):
        response = client.post(
            "/analyze?model=multilingual",
            json={"text": "Ovaj film je bio fantastičan! Obožavam ga."},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["sentiment"] == "positive"
        assert 0 <= data["confidence"] <= 1

    def test_croatian_negative(self):
        response = client.post(
            "/analyze?model=multilingual",
            json={"text": "Užasno iskustvo. Hrana je bila odvratna."},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["sentiment"] == "negative"
        assert 0 <= data["confidence"] <= 1
