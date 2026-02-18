from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from transformers import pipeline


class SentimentAnalyzer:
    """
    Sentiment analysis engine using VADER and TextBlob.

    VADER (Valence Aware Dictionary and sEntiment Reasoner):
        - Rule-based model specifically tuned for social media and short texts.
        - Provides a compound score from -1 (most negative) to +1 (most positive).
        - Excellent at handling slang, emojis, and punctuation emphasis.

    TextBlob:
        - Uses a pattern-based approach (Pattern library under the hood).
        - Returns polarity (-1 to +1) and subjectivity (0 to 1).
        - Good general-purpose sentiment analysis for standard English text.

    Multilingual (XLM-RoBERTa):
        - Transformer-based model trained on ~198M multilingual tweets.
        - Supports Croatian, English, and many other languages.
        - Uses cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual.
        - Best choice for non-English text.

    Default model is VADER because it performs well on a wide range of text types
    and provides more granular scoring with its compound metric.
    """

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
        self._multilingual = None

    @property
    def multilingual(self):
        """Lazy-load the multilingual model to avoid slow startup."""
        if self._multilingual is None:
            self._multilingual = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
            )
        return self._multilingual

    def analyze_vader(self, text: str) -> dict:
        """
        Analyze sentiment using VADER.

        Returns a dict with 'sentiment' (positive/negative/neutral) and
        'confidence' (0.0 to 1.0).
        """
        scores = self.vader.polarity_scores(text)
        compound = scores["compound"]

        if compound >= 0.05:
            sentiment = "positive"
        elif compound <= -0.05:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        # Map compound score (-1 to 1) to a confidence value (0 to 1)
        confidence = round(abs(compound), 2)
        # Ensure minimum confidence for non-neutral results
        if sentiment != "neutral" and confidence < 0.5:
            confidence = round(0.5 + abs(compound) * 0.5, 2)

        return {
            "text": text,
            "sentiment": sentiment,
            "confidence": confidence,
        }

    def analyze_textblob(self, text: str) -> dict:
        """
        Analyze sentiment using TextBlob.

        Returns a dict with 'sentiment' (positive/negative/neutral) and
        'confidence' (0.0 to 1.0).
        """
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity

        if polarity > 0.1:
            sentiment = "positive"
        elif polarity < -0.1:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        confidence = round(abs(polarity), 2)
        if sentiment != "neutral" and confidence < 0.5:
            confidence = round(0.5 + abs(polarity) * 0.5, 2)

        return {
            "text": text,
            "sentiment": sentiment,
            "confidence": confidence,
        }

    def analyze_multilingual(self, text: str) -> dict:
        """
        Analyze sentiment using the multilingual XLM-RoBERTa model.

        Supports Croatian, English, and many other languages.
        Returns a dict with 'sentiment' (positive/negative/neutral) and
        'confidence' (0.0 to 1.0).
        """
        result = self.multilingual(text, truncation=True, max_length=512)[0]
        label = result["label"].lower()
        score = round(result["score"], 2)

        label_map = {"positive": "positive", "negative": "negative", "neutral": "neutral"}
        sentiment = label_map.get(label, "neutral")

        return {
            "text": text,
            "sentiment": sentiment,
            "confidence": score,
        }

    def analyze(self, text: str, model: str = "vader") -> dict:
        """
        Analyze sentiment using the specified model.

        Args:
            text: The text to analyze.
            model: The model to use ('vader', 'textblob', or 'multilingual').
                   Defaults to 'vader'.

        Returns:
            A dict with 'text', 'sentiment', and 'confidence'.
        """
        if model == "textblob":
            return self.analyze_textblob(text)
        if model == "multilingual":
            return self.analyze_multilingual(text)
        return self.analyze_vader(text)

    def compare(self, text: str) -> dict:
        """
        Compare results from all three models side by side.

        Returns a dict with results from VADER, TextBlob, and multilingual.
        """
        return {
            "text": text,
            "vader": self.analyze_vader(text),
            "textblob": self.analyze_textblob(text),
            "multilingual": self.analyze_multilingual(text),
        }
