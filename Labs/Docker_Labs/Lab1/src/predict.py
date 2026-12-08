import argparse
import json
import os

import joblib

# The model and metrics are copied into the image from the training stage
MODEL_DIR = os.getenv("MODEL_DIR", "artifacts")

def positive_float(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"{value} must be greater than 0")
    return number

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict the Iris species from 4 measurements (cm)")
    for name in ["sepal_length", "sepal_width", "petal_length", "petal_width"]:
        parser.add_argument(name, type=positive_float)
    args = parser.parse_args()

    model = joblib.load(os.path.join(MODEL_DIR, "iris_model.pkl"))
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        metrics = json.load(f)

    features = [[args.sepal_length, args.sepal_width, args.petal_length, args.petal_width]]
    probabilities = model.predict_proba(features)[0]
    class_id = int(probabilities.argmax())

    print(json.dumps({
        "species": metrics["class_names"][class_id],
        "confidence": round(float(probabilities[class_id]), 4),
        "probabilities": {name: round(float(p), 4) for name, p in zip(metrics["class_names"], probabilities)},
        "model_test_accuracy": metrics["accuracy"],
        "model_trained_at": metrics["trained_at"],
    }, indent=2))
