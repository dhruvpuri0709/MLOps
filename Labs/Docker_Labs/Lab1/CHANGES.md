# Docker Lab 1 – Changes

**Repo:** https://github.com/dhruvpuri0709/MLOps/tree/main/Labs/Docker_Labs/Lab1

## The problem with the original lab

The original image trained a model when the container ran, then the container exited. I built and ran it to check:

- **The model was lost.** `iris_model.pkl` was written inside the container and disappeared when it exited. A fresh container contained only `main.py` and `requirements.txt`, so the trained model could never be used.
- **The model was never evaluated.** There was no accuracy check, so a broken model would still print "training was successful".
- **The image was large:** 2.06 GB, from the full `python:3.10` base image.
- **Builds weren't reproducible:** `scikit-learn` and `joblib` were unpinned, so each build could install different versions.
- **It ran as root.**

## What I changed

I turned it into a **multi-stage build** that trains and checks the model while the image is built, then ships a small image that only makes predictions.

```
Stage 1 "trainer":  install deps → train → evaluate → fail the build if accuracy < MIN_ACCURACY → save model + metrics
Stage 2 "runtime":  install deps → copy ONLY the model + metrics + predict.py → run as non-root → predict
```

### 1. Multi-stage [`dockerfile`](dockerfile)
- **Trainer stage:** trains the model during `docker build`, so every image ships with a trained, tested model.
- **Runtime stage:** copies only the model, its metrics and `predict.py` from the trainer stage. No training code ends up in the final image.
- **`python:3.10-slim` base** instead of `python:3.10`.
- **Runs as `appuser`,** not root.
- **Dependencies are installed before the code is copied,** so Docker reuses that layer when only the code changes.

### 2. Quality gate ([`src/train.py`](src/train.py), renamed from `main.py`)
- **Evaluation:** it measures accuracy and macro F1 on the held-out test set.
- **The gate:** if accuracy is below `MIN_ACCURACY` (default 0.9, set with `--build-arg`), the script exits with an error, the model isn't saved, and **`docker build` fails**. A bad model can't be packaged.
- **Metrics file:** it saves `metrics.json` next to the model, with accuracy, F1, class names, the scikit-learn version and the training time.
- **Configurable output folder:** the output location is set with `OUTPUT_DIR`, so a volume can be mounted there.

### 3. New prediction entrypoint ([`src/predict.py`](src/predict.py))
- `docker run lab1:v2 6.7 3.0 5.8 2.2` returns the species, confidence and per-class probabilities, plus the model's test accuracy and training time, as JSON.
- With no arguments, it predicts a default example.
- Measurements must be greater than 0, and invalid input gets a clear error.

### 4. Retraining into a volume
Running only the trainer stage with a volume saves the model to your machine:
```bash
docker build --target trainer -t lab1-trainer:v2 .
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" lab1-trainer:v2
```

### 5. Reproducibility and hygiene
- **Pinned dependencies** in [`src/requirements.txt`](src/requirements.txt).
- **`.dockerignore`:** keeps local artifacts and `.tar` files out of the build.
- **`.gitignore`:** keeps `artifacts/` and `.tar` files out of git.
- **[`ReadMe.md`](ReadMe.md)** is updated with the new commands.

## Results

| | Original | New |
|---|---|---|
| Image size | 2.06 GB | **548 MB** (about 4× smaller) |
| Trained model usable after run | No, lost when the container exits | **Yes**, built into the image |
| Model evaluated | No | **Yes**: accuracy 1.0, F1 1.0 |
| Bad model blocked | No | **Yes**: the build fails below `MIN_ACCURACY` |
| Runs as | root | **appuser** |
| Dependencies | Unpinned | Pinned |

## Tested

| Test | Result |
|---|---|
| `docker build -t lab1:v2 .` | Trains during the build: `Test accuracy: 1.0000 \| F1 (macro): 1.0000` |
| `docker run --rm lab1:v2` | `"species": "setosa", "confidence": 1.0` |
| `docker run --rm lab1:v2 6.7 3.0 5.8 2.2` | `"species": "virginica", "confidence": 1.0` |
| `docker run --rm lab1:v2 -1 3 1 0.2` | `error: argument sepal_length: -1 must be greater than 0` |
| `docker build --build-arg MIN_ACCURACY=1.01 .` | **The build fails** (exit code 1): `Model accuracy 1.0000 is below the minimum 1.01, not saving it` |
| User inside the container | `appuser` |
| Files in the runtime image | `predict.py`, `requirements.txt`, `artifacts/iris_model.pkl`, `artifacts/metrics.json`. No training code. |
| Retrain with a volume | `iris_model.pkl` and `metrics.json` appear in the host folder |

## How to run

From `Labs/Docker_Labs/Lab1`, with Docker running:

```bash
docker build -t lab1:v2 .
docker run --rm lab1:v2
docker run --rm lab1:v2 6.7 3.0 5.8 2.2
```
