# Import necessary libraries
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# Where to write the model and metrics (a volume can be mounted here to keep them on the host)
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "artifacts")
# Quality gate: training fails (and so does `docker build`) if accuracy is below this
MIN_ACCURACY = float(os.getenv("MIN_ACCURACY", "0.9"))

if __name__ == '__main__':
    # Load the Iris dataset
    iris = load_iris()
    X, y = iris.data, iris.target

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train a Random Forest classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate on the held-out test set
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "min_accuracy": MIN_ACCURACY,
        "class_names": iris.target_names.tolist(),
        "feature_names": iris.feature_names,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    print(f"Test accuracy: {metrics['accuracy']:.4f} | F1 (macro): {metrics['f1_macro']:.4f}")

    # Refuse to save a model that doesn't meet the quality gate
    if metrics["accuracy"] < MIN_ACCURACY:
        print(f"Model accuracy {metrics['accuracy']:.4f} is below the minimum {MIN_ACCURACY}, not saving it")
        sys.exit(1)

    # Save the model and its metrics
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(OUTPUT_DIR, "iris_model.pkl"))
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"The model training was successful, saved to {OUTPUT_DIR}/")
