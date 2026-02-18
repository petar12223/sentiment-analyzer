# Sentiment Analyzer API

REST API mikroservis za analizu sentimenta engleskog i hrvatskog teksta. Izgrađen s **FastAPI** frameworkom i koristi **VADER**, **TextBlob** i **multilingual XLM-RoBERTa** ML modele.

---

## Značajke

- **POST /analyze** – Analiza sentimenta jednog teksta (positive / negative / neutral) s confidence score-om
- **POST /analyze/batch** – Batch analiza više tekstova odjednom
- **POST /analyze/compare** – Usporedba rezultata sva tri modela (VADER, TextBlob, Multilingual)
- **Hrvatski jezik** – Podrška za analizu hrvatskog teksta putem multilingual modela
- **Web frontend** – Interaktivno sučelje za unos teksta i vizualizaciju rezultata
- **Swagger dokumentacija** – Automatski generirana na `/docs`
- **Docker podrška** – Dockerfile za containerizaciju

---

## Korištene biblioteke i obrazloženje

| Biblioteka | Verzija | Razlog odabira |
|---|---|---|
| **FastAPI** | 0.115.6 | Moderan async Python web framework s automatskom OpenAPI dokumentacijom, validacijom putem Pydantica i odličnim performansama. |
| **VADER** (vaderSentiment) | 3.3.2 | Rule-based model optimiziran za kratke tekstove i društvene mreže. Ne zahtijeva GPU ni veliki model – radi brzo i pouzdano. Dobro prepoznaje emojije, sleng i naglašenu interpunkciju. |
| **TextBlob** | 0.18.0 | Pattern-based pristup sentimentu koji koristi lingvističku analizu. Služi kao drugi model za usporedbu jer koristi fundamentalno drugačiji pristup od VADER-a. |
| **Transformers** (HuggingFace) | 4.40+ | Omogućuje korištenje pretreniranih transformer modela. Koristi se `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` model treniran na ~198M tweetova koji podržava hrvatski, engleski i druge jezike. |
| **PyTorch** | 2.0+ | Backend za pokretanje transformer modela. |
| **Pydantic** | 2.10.4 | Validacija ulaznih podataka i definicija response modela – dolazi uz FastAPI. |
| **uvicorn** | 0.34.0 | ASGI server za pokretanje FastAPI aplikacije. |
| **pytest** | 8.3.4 | Framework za unit testove. |
| **httpx** | 0.28.1 | HTTP klijent potreban za FastAPI TestClient. |

---

## Pokretanje projekta

### Preduvjeti

- Python 3.8+
- pip

### 1. Kloniraj repozitorij

```bash
git clone <repo-url>
cd sentiment-analyzer
```

### 2. Kreiraj virtualno okruženje (preporučeno)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Instaliraj ovisnosti

```bash
pip install -r requirements.txt
```

### 4. Preuzmi TextBlob korpuse

```bash
python -m textblob.download_corpora
```

### 5. Pokreni server

```bash
uvicorn app.main:app --reload
```

Server će biti dostupan na: **http://127.0.0.1:8000**

- **API dokumentacija (Swagger):** http://127.0.0.1:8000/docs
- **Web frontend:** http://127.0.0.1:8000/

---

## Pokretanje s Dockerom

```bash
docker build -t sentiment-analyzer .
docker run -p 8000:8000 sentiment-analyzer
```

---

## Pokretanje testova

```bash
pytest tests/ -v
```

---

## Primjeri korištenja

### Pozitivan sentiment

**Request:**
```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was absolutely fantastic! I loved every minute of it."}'
```

**Response:**
```json
{
  "text": "This movie was absolutely fantastic! I loved every minute of it.",
  "sentiment": "positive",
  "confidence": 0.92
}
```

### Negativan sentiment

**Request:**
```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Terrible experience. The service was slow and the food was cold."}'
```

**Response:**
```json
{
  "text": "Terrible experience. The service was slow and the food was cold.",
  "sentiment": "negative",
  "confidence": 0.88
}
```

### Greška – prazan tekst

**Request:**
```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": ""}'
```

**Response (400):**
```json
{
  "error": "Text cannot be empty",
  "status": 400
}
```

### Batch analiza

```bash
curl -X POST http://127.0.0.1:8000/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love it!", "Terrible product.", "It is okay."]}'
```

### Usporedba modela

```bash
curl -X POST http://127.0.0.1:8000/analyze/compare \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is decent but could be better."}'
```

---

## Struktura projekta

```
sentiment-analyzer/
├── app/
│   ├── __init__.py        # Package init
│   ├── main.py            # FastAPI endpoints i konfiguracija
│   ├── analyzer.py        # Sentiment analysis logika (VADER + TextBlob)
│   └── models.py          # Pydantic modeli za request/response
├── static/
│   └── index.html         # Web frontend
├── tests/
│   ├── __init__.py
│   └── test_api.py        # Unit testovi za API
├── requirements.txt       # Python ovisnosti
├── Dockerfile             # Docker konfiguracija
├── .gitignore
└── README.md
```

---

## API Endpointi

| Metoda | Endpoint | Opis |
|---|---|---|
| POST | `/analyze` | Analiza sentimenta jednog teksta |
| POST | `/analyze/batch` | Batch analiza više tekstova |
| POST | `/analyze/compare` | Usporedba VADER i TextBlob rezultata |
| GET | `/docs` | Swagger/OpenAPI dokumentacija |
| GET | `/` | Web frontend |
