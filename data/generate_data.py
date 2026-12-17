"""
Synthetic bank customer churn data generator.

Creates data/churn_data.csv so the project runs without downloading anything.
The data is FAKE, but it follows believable patterns (for example, inactive
customers leave more often), so the neural network has something to learn.

Run directly:  python data/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_PATH = Path(__file__).resolve().parent / "churn_data.csv"


def generate_churn_data(n_customers: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame of synthetic bank customers."""
    rng = np.random.default_rng(seed)  # fixed seed = same data every run

    # ---- 1. Customer features ------------------------------------------------
    credit_score = np.clip(rng.normal(650, 96, n_customers), 350, 850).round().astype(int)
    geography = rng.choice(["France", "Germany", "Spain"], n_customers, p=[0.50, 0.25, 0.25])
    gender = rng.choice(["Female", "Male"], n_customers, p=[0.46, 0.54])
    age = np.clip(rng.gamma(shape=9, scale=2.4, size=n_customers) + 18, 18, 90).round().astype(int)
    tenure = rng.integers(0, 11, n_customers)  # years with the bank: 0 to 10

    # About a third of customers keep no money in this account
    has_zero_balance = rng.random(n_customers) < 0.33
    balance = np.clip(rng.normal(120_000, 30_000, n_customers), 0, 250_000)
    balance = np.where(has_zero_balance, 0, balance).round(2)

    num_products = rng.choice([1, 2, 3, 4], n_customers, p=[0.51, 0.45, 0.03, 0.01])
    has_card = rng.binomial(1, 0.70, n_customers)
    is_active = rng.binomial(1, 0.52, n_customers)
    salary = rng.uniform(10_000, 200_000, n_customers).round(2)

    # ---- 2. Churn "score": positive terms raise risk, negative terms lower it
    score = (
        -2.65
        + 2.6 * np.exp(-((age - 52) / 11.0) ** 2)   # risk peaks around age 52
        + 0.02 * (age - 38)
        + 0.9 * (geography == "Germany")
        + 0.35 * (gender == "Female")
        - 1.1 * is_active
        - 0.003 * (credit_score - 650)
        + 0.4 * (balance > 0)
        - 0.04 * (tenure - 5)
        - 0.6 * (num_products == 2)                 # two products = most loyal
        + 1.8 * (num_products == 3)
        + 2.6 * (num_products == 4)
        + 0.6 * ((geography == "Germany") & (is_active == 0))  # an interaction
    )
    # A sigmoid turns the score into a probability between 0 and 1
    churn_probability = 1 / (1 + np.exp(-score))
    # Flip a weighted coin per customer: real behaviour is never fully predictable
    exited = rng.binomial(1, churn_probability)

    return pd.DataFrame({
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": salary,
        "Exited": exited,          # TARGET: 1 = left the bank, 0 = stayed
    })


def main() -> None:
    df = generate_churn_data()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df):,} rows to {OUTPUT_PATH}")
    print(f"Churn rate: {df['Exited'].mean():.1%}")


if __name__ == "__main__":
    main()
