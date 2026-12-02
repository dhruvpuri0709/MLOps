import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib
from data import load_data, split_data

# Save next to src/, regardless of where the script is run from
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "iris_model.pkl")

def fit_model(X_train, y_train):
    """
    Train a Decision Tree Classifier and save the model to a file.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values.
    """
    dt_classifier = DecisionTreeClassifier(max_depth=3, random_state=12)
    dt_classifier.fit(X_train, y_train)
    joblib.dump(dt_classifier, MODEL_PATH)
    return dt_classifier

if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = fit_model(X_train, y_train)
    # Report held-out accuracy so each retrain shows how good the saved model is
    print(f"Test accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
