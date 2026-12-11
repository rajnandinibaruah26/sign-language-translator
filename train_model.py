import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("data", "keypoints.csv")
MODEL_SAVE_PATH = os.path.join("models", "asl_classifier.pkl")


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Run collect_data.py first to record samples."
        )

    df = pd.read_csv(DATA_PATH).dropna()
    if df.empty:
        raise ValueError("keypoints.csv is empty. Record hand signs before training.")

    X = df.drop(columns=["label"]).values
    y = df["label"].values

    class_counts = df["label"].value_counts()
    print("\nSamples per sign:")
    print(class_counts.sort_index().to_string())

    if len(class_counts) < 2:
        raise ValueError("Record at least 2 different letters before training.")
    if class_counts.min() < 5:
        raise ValueError(
            f"At least 5 samples per letter are needed. Lowest count:\n{class_counts[class_counts < 5]}"
        )

    # 80% training, 20% testing (stratified so every letter is represented evenly)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline bundles feature scaling + MLP classifier into one saved object
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    max_iter=500,
                    random_state=42,
                ),
            ),
        ]
    )

    print("\nTraining model...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    labels = sorted(df["label"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print(cm_df)

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_SAVE_PATH)
    print(f"\nSaved trained model to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()