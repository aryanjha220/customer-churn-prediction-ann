"""
Streamlit dashboard for the churn ANN.

Run:  streamlit run app.py   (after python train.py)
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from tensorflow import keras

from plots import plot_churn_rate, plot_dropout_comparison, plot_history
from preprocessing import TARGET, encode_features

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "churn_data.csv"
MODEL_FILES = ["churn_model.keras", "encoders.pkl", "scaler.pkl", "metrics.json"]

st.set_page_config(page_title="Customer Churn Predictor", page_icon="🏦", layout="wide")


# ---------------------------------------------------------------- Loading
# The `version` argument is the file's modification time, so the cache refreshes
# automatically after you re-run train.py
@st.cache_resource
def load_artifacts(version: float):
    """Load the model and preprocessing objects once."""
    model = keras.models.load_model(MODEL_DIR / "churn_model.keras")
    encoders = joblib.load(MODEL_DIR / "encoders.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
    return model, encoders, scaler, metrics


@st.cache_data
def load_data(version: float):
    return pd.read_csv(DATA_PATH)


def predict_probability(customer: dict, model, encoders, scaler) -> float:
    """Apply the same steps as training: encode -> order columns -> scale -> predict."""
    row = encode_features(pd.DataFrame([customer]), encoders["gender"], encoders["geography"])
    row = row[encoders["feature_columns"]]
    scaled = scaler.transform(row)
    return float(model.predict(scaled, verbose=0)[0][0])


def risk_level(probability: float):
    """Return (label, message function) for a churn probability."""
    if probability < 0.30:
        return "Low", st.success
    if probability < 0.60:
        return "Medium", st.warning
    return "High", st.error


def show(figure):
    st.pyplot(figure)
    plt.close(figure)  # free memory


# ---------------------------------------------------------------- Tab 1
def predict_tab(model, encoders, scaler):
    st.subheader("Customer details")

    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3, gap="large")
        with col1:
            st.markdown("**Profile**")
            geography = st.selectbox("Geography", list(encoders["geography"].categories_[0]))
            gender = st.selectbox("Gender", list(encoders["gender"].classes_))
            age = st.slider("Age", 18, 90, 40)
        with col2:
            st.markdown("**Account**")
            credit_score = st.slider("Credit score", 350, 850, 650)
            tenure = st.slider("Tenure (years with bank)", 0, 10, 5)
            products = st.selectbox("Number of products", [1, 2, 3, 4])
        with col3:
            st.markdown("**Money and activity**")
            balance = st.number_input("Account balance", 0.0, 250_000.0, 75_000.0, step=1_000.0)
            salary = st.number_input("Estimated salary", 10_000.0, 200_000.0, 100_000.0,
                                     step=1_000.0)
            has_card = st.toggle("Has a credit card", value=True)
            is_active = st.toggle("Is an active member", value=True)
        submitted = st.form_submit_button("Predict churn", type="primary",
                                          use_container_width=True)

    if not submitted:
        st.info("Fill in the details and press **Predict churn**.")
        return

    customer = {
        "CreditScore": credit_score, "Geography": geography, "Gender": gender,
        "Age": age, "Tenure": tenure, "Balance": balance, "NumOfProducts": products,
        "HasCrCard": int(has_card), "IsActiveMember": int(is_active),
        "EstimatedSalary": salary,
    }
    probability = predict_probability(customer, model, encoders, scaler)
    level, message = risk_level(probability)
    result = "Will Churn" if probability >= 0.5 else "Will Stay"

    st.subheader("Prediction")
    a, b, c = st.columns(3)
    a.metric("Churn probability", f"{probability:.1%}", border=True)
    b.metric("Risk level", level, border=True)
    c.metric("Result", result, border=True)
    st.progress(probability)
    message(f"**{level} risk: {result}.** The model estimates a "
            f"{probability:.1%} chance that this customer leaves.")
    st.caption("Risk bands: Low below 30%, Medium 30% to below 60%, High 60% and above. "
               "'Will Churn' means 50% or more.")


# ---------------------------------------------------------------- Tab 2
def performance_tab(metrics):
    st.subheader("Model scores")
    a, b, c, d = st.columns(4)
    a.metric("Validation accuracy", f"{metrics['val_accuracy']:.1%}", border=True)
    b.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}", border=True)
    c.metric("Test ROC-AUC", f"{metrics['test_roc_auc']:.3f}", border=True)
    d.metric("Test recall", f"{metrics['test_recall']:.1%}", border=True)
    st.caption(
        f"Always guessing 'stays' would already score {metrics['baseline_accuracy']:.1%} "
        "accuracy, so also look at ROC-AUC (0.5 = random, 1.0 = perfect) and recall "
        "(the share of real churners the model catches at the 50% cut-off).")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("ANN architecture")
        st.dataframe(pd.DataFrame(metrics["layers"]), hide_index=True,
                     use_container_width=True)
        st.caption(f"{metrics['n_features']} input features, "
                   f"{metrics['total_parameters']:,} trainable parameters. "
                   "Optimizer: Adam. Loss: binary cross-entropy.")
    with right:
        st.subheader("Confusion matrix (test data)")
        st.dataframe(pd.DataFrame(metrics["confusion_matrix"],
                                  index=["Actually stayed", "Actually churned"],
                                  columns=["Predicted stay", "Predicted churn"]),
                     use_container_width=True)

    st.subheader("Accuracy and loss across epochs")
    show(plot_history(metrics["history"], metrics["best_epoch"]))
    st.caption("Training accuracy can look lower than validation accuracy early on, because "
               "Dropout is switched on during training and off during validation.")

    st.subheader("What Dropout changes")
    with_d, without_d = metrics["history"], metrics["history_no_dropout"]
    show(plot_dropout_comparison(with_d, without_d))
    gap_with = with_d["val_loss"][-1] - with_d["loss"][-1]
    gap_without = without_d["val_loss"][-1] - without_d["loss"][-1]
    st.markdown(
        "Both networks have the same Dense layers and ran for the same number of epochs. "
        "**Overfitting** shows up as training loss falling while validation loss rises. "
        f"At the last epoch, the gap (validation minus training loss) was "
        f"**{gap_without:.3f} without Dropout** and **{gap_with:.3f} with Dropout**.")


# ---------------------------------------------------------------- Tab 3
def insights_tab(df):
    overall = df[TARGET].mean()
    a, b, c = st.columns(3)
    a.metric("Customers", f"{len(df):,}", border=True)
    b.metric("Churned", f"{df[TARGET].sum():,}", border=True)
    c.metric("Overall churn rate", f"{overall:.1%}", border=True)

    age_group = pd.cut(df["Age"], bins=[17, 29, 39, 49, 59, 120],
                       labels=["18-29", "30-39", "40-49", "50-59", "60+"])
    activity = df["IsActiveMember"].map({0: "Inactive", 1: "Active"})

    charts = [
        ("Churn rate by geography", df.groupby("Geography")[TARGET].mean()),
        ("Churn rate by age group", df.groupby(age_group, observed=False)[TARGET].mean()),
        ("Churn rate by active member status", df.groupby(activity)[TARGET].mean()),
    ]
    columns = st.columns(2)
    for i, (title, rates) in enumerate(charts):
        with columns[i % 2]:
            show(plot_churn_rate(rates, title, overall))
    with columns[1]:
        st.markdown("**Numbers behind the charts**")
        for title, rates in charts:
            table = rates.map("{:.1%}".format).rename("Churn rate").rename_axis("Group")
            st.dataframe(table, use_container_width=True)
    st.caption("This data is synthetic: the patterns were built into the generator "
               "and say nothing about real banks.")


# ---------------------------------------------------------------- Page
def main():
    st.title("🏦 Customer Churn Predictor")
    st.caption("An Artificial Neural Network that estimates whether a bank customer will leave.")

    missing = [name for name in MODEL_FILES if not (MODEL_DIR / name).exists()]
    if missing or not DATA_PATH.exists():
        st.error("Model or data files are missing. Run `python train.py` first, "
                 "then refresh this page.")
        st.stop()

    model, encoders, scaler, metrics = load_artifacts(
        (MODEL_DIR / "metrics.json").stat().st_mtime)
    df = load_data(DATA_PATH.stat().st_mtime)

    tab1, tab2, tab3 = st.tabs(["🔮 Predict Churn", "📈 Training Performance",
                                "📊 Data Insights (EDA)"])
    with tab1:
        predict_tab(model, encoders, scaler)
    with tab2:
        performance_tab(metrics)
    with tab3:
        insights_tab(df)


main()
