# FastAPI Lab – Changes

**Repo:** https://github.com/dhruvpuri0709/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs

A small set of changes that make the Iris API more useful to clients and more robust. The model and the `/predict` route are unchanged.

## What changed

### 1. More informative predictions ([`src/main.py`](src/main.py))

`/predict` used to return only a class number (`{"response": 0}`), so clients had to know what 0, 1 and 2 meant. It now also returns the **species name** and the **model's confidence** in that prediction:

```json
{"response": 0, "species": "setosa", "confidence": 1.0}
```

`response` is kept, so existing clients still work.

### 2. Input validation ([`src/main.py`](src/main.py))

All four measurements must be greater than 0 (`Field(..., gt=0)`). Invalid input, such as a negative length, now gets a clear `422` error from FastAPI instead of a nonsense prediction. Each field also has an example value, so `/docs` comes pre-filled with a valid request.

### 3. Model loaded once ([`src/predict.py`](src/predict.py))

The original code reloaded the model from disk on **every request**. It's now loaded once and reused (`lru_cache`), which makes each request faster. A new `predict_proba` function supplies the confidence score.

### 4. Paths that work from any folder ([`src/predict.py`](src/predict.py), [`src/train.py`](src/train.py))

The model path was hard-coded as `../model/iris_model.pkl`, so the API and the training script only worked when run from inside `src/`. Paths are now built from each file's own location, so both work from any folder.

### 5. Test accuracy reported when training ([`src/train.py`](src/train.py))

`train.py` now prints the held-out test accuracy after training (currently **0.9556**), so each retrain shows how good the saved model is.

## How to run

```bash
cd Labs/API_Labs/FastAPI_Labs
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/train.py          # prints: Test accuracy: 0.9556
cd src && uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs, or:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.8, "petal_width": 2.2}'
# {"response":2,"species":"virginica","confidence":1.0}
```

## Tested

| Request | Result |
|---|---|
| Setosa measurements (5.1, 3.5, 1.4, 0.2) | `{"response":0,"species":"setosa","confidence":1.0}` |
| Virginica measurements (6.7, 3.0, 5.8, 2.2) | `{"response":2,"species":"virginica","confidence":1.0}` |
| Negative sepal length | `422` validation error |
| Server started from `src/` and from the lab folder | Works from both |
