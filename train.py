"""
Train an Artificial Neural Network (ANN) that predicts bank customer churn.

Run:  python train.py

Saves:
  models/churn_model.keras   the trained neural network
  models/encoders.pkl        Gender and Geography encoders + column order
  models/scaler.pkl          the fitted StandardScaler
  models/metrics.json        scores, history and layer summary (used by app.py)
  outputs/accuracy_loss_curves.png
  outputs/dropout_comparison.png
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info messages

import joblib
import matplotlib
matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

from data.generate_data import generate_churn_data
from plots import plot_dropout_comparison, plot_history
from preprocessing import TARGET, encode_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "churn_data.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

SEED = 42
MAX_EPOCHS = 100
BATCH_SIZE = 32


def load_data() -> pd.DataFrame:
    """Read the CSV, creating it first if it does not exist."""
    if not DATA_PATH.exists():
        print("churn_data.csv not found, generating it...")
        generate_churn_data().to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def prepare_data(df: pd.DataFrame):
    """Split, encode and scale the data."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]

    # ---- Split into train (70%), validation (15%) and test (15%) ----
    # train      = the model learns from it
    # validation = watched during training to detect overfitting
    # test       = touched only once, for the final honest score
    # stratify keeps the same share of churners in every split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

    # ---- Encoders: fitted on the TRAINING data only ----
    gender_encoder = LabelEncoder().fit(X_train["Gender"])
    geography_encoder = OneHotEncoder(sparse_output=False).fit(X_train[["Geography"]])
    X_train, X_val, X_test = (
        encode_features(part, gender_encoder, geography_encoder)
        for part in (X_train, X_val, X_test))

    # ---- Feature scaling ----
    # Salary is in the 100,000s while NumOfProducts is 1-4. StandardScaler gives
    # every column mean 0 and standard deviation 1 so no column dominates.
    # fit_transform on train, only transform on the others (avoids data leakage).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    encoders = {
        "gender": gender_encoder,
        "geography": geography_encoder,
        "feature_columns": list(X_train.columns),
    }
    splits = (X_train_scaled, X_val_scaled, X_test_scaled,
              y_train.values, y_val.values, y_test.values)
    return splits, encoders, scaler


def build_model(n_features: int, use_dropout: bool = True) -> keras.Model:
    """A feed-forward ANN: information flows from input to output in one direction."""
    model = keras.Sequential(name="churn_ann" if use_dropout else "churn_ann_no_dropout")

    # Input layer: one value per feature
    model.add(keras.Input(shape=(n_features,)))

    # Hidden layer 1: 64 neurons. ReLU = max(0, x), which lets the network
    # learn non-linear patterns (e.g. risk that rises and then falls with age)
    model.add(layers.Dense(64, activation="relu", name="hidden_1"))
    # Dropout: randomly switch off 30% of neurons on each training step, so the
    # network cannot rely on any single neuron (reduces overfitting)
    if use_dropout:
        model.add(layers.Dropout(0.3, name="dropout_1"))

    # Hidden layer 2: 32 neurons combine the patterns found by layer 1
    model.add(layers.Dense(32, activation="relu", name="hidden_2"))
    if use_dropout:
        model.add(layers.Dropout(0.2, name="dropout_2"))

    # Hidden layer 3: 16 neurons, a compact summary of the customer
    model.add(layers.Dense(16, activation="relu", name="hidden_3"))

    # Output layer: 1 neuron. Sigmoid squeezes the result into 0..1,
    # which we read as "probability of churn"
    model.add(layers.Dense(1, activation="sigmoid", name="output"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),  # adaptive gradient descent
        loss="binary_crossentropy",  # the standard loss for yes/no problems
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    keras.utils.set_random_seed(SEED)  # repeatable results
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    splits, encoders, scaler = prepare_data(load_data())
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    n_features = X_train.shape[1]

    # ---- Train the main model ----
    model = build_model(n_features)
    model.summary()

    # Early stopping: stop when validation loss has not improved for 20 epochs,
    # and go back to the weights from the best epoch
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=20, restore_best_weights=True)

    print("\nTraining the model (with Dropout)...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[early_stop], verbose=2,
    ).history
    epochs_run = len(history["loss"])
    best_epoch = early_stop.best_epoch + 1

    # ---- Comparison model WITHOUT Dropout (only to show what Dropout does) ----
    print(f"\nTraining a comparison model without Dropout for {epochs_run} epochs...")
    keras.utils.set_random_seed(SEED)
    plain_history = build_model(n_features, use_dropout=False).fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs_run, batch_size=BATCH_SIZE, verbose=0,
    ).history

    # ---- Evaluate the saved (best-epoch) model ----
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    test_probability = model.predict(X_test, verbose=0).ravel()
    test_prediction = (test_probability >= 0.5).astype(int)

    metrics = {
        "val_accuracy": float(val_accuracy),
        "val_loss": float(val_loss),
        "test_accuracy": float(accuracy_score(y_test, test_prediction)),
        "test_precision": float(precision_score(y_test, test_prediction)),
        "test_recall": float(recall_score(y_test, test_prediction)),
        "test_f1": float(f1_score(y_test, test_prediction)),
        "test_roc_auc": float(roc_auc_score(y_test, test_probability)),
        # Accuracy of a lazy model that always answers "will stay"
        "baseline_accuracy": float(1 - y_test.mean()),
        "confusion_matrix": confusion_matrix(y_test, test_prediction).tolist(),
        "best_epoch": best_epoch,
        "history": history,
        "history_no_dropout": plain_history,
        "layers": [
            {
                "Layer": layer.name,
                "Type": type(layer).__name__,
                "Neurons / Rate": str(getattr(layer, "units", getattr(layer, "rate", ""))),
                "Activation": getattr(getattr(layer, "activation", None), "__name__", "-"),
                "Parameters": int(layer.count_params()),
            }
            for layer in model.layers
        ],
        "total_parameters": int(model.count_params()),
        "n_features": n_features,
    }

    # ---- Save everything ----
    model.save(MODEL_DIR / "churn_model.keras")
    joblib.dump(encoders, MODEL_DIR / "encoders.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    for name, figure in (
        ("accuracy_loss_curves.png", plot_history(history, best_epoch)),
        ("dropout_comparison.png", plot_dropout_comparison(history, plain_history)),
    ):
        figure.savefig(OUTPUT_DIR / name, dpi=150)
        plt.close(figure)

    print("\n" + "=" * 50)
    print(f"Best epoch          : {best_epoch} of {epochs_run}")
    print(f"Validation accuracy : {metrics['val_accuracy']:.1%}")
    print(f"Test accuracy       : {metrics['test_accuracy']:.1%}"
          f"  (always-'stay' baseline: {metrics['baseline_accuracy']:.1%})")
    print(f"Test ROC-AUC        : {metrics['test_roc_auc']:.3f}")
    print(f"Test precision      : {metrics['test_precision']:.1%}")
    print(f"Test recall         : {metrics['test_recall']:.1%}")
    print("=" * 50)
    print("Done! Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
