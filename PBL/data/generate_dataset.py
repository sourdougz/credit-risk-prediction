"""
Synthetic Credit Risk Dataset Generator
Generates realistic borrower data reflecting industry financial distributions and risk dynamics.
"""

import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import RAW_DATA_PATH


def generate_credit_risk_dataset(n_samples: int = 15000, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a realistic credit risk dataset with financial attributes and default labels.
    """
    np.random.seed(random_state)

    # 1. Monthly Income (INR): Log-normal distribution centered around 65,000 INR
    income = np.random.lognormal(mean=11.0, sigma=0.65, size=n_samples)
    income = np.clip(income, 12000, 1500000).round(-2)

    # 2. Age: 21 to 65
    age = np.random.normal(loc=38, scale=10, size=n_samples).astype(int)
    age = np.clip(age, 21, 68)

    # 3. Employment Type
    emp_types = ["salaried", "self_employed", "business", "unemployed"]
    emp_probs = [0.60, 0.25, 0.12, 0.03]
    employment_type = np.random.choice(emp_types, size=n_samples, p=emp_probs)

    # 4. Employment Months (dependent on age and emp_type)
    max_possible_months = (age - 20) * 12
    emp_months = np.random.exponential(scale=60, size=n_samples).astype(int)
    emp_months = np.minimum(emp_months, max_possible_months)
    # If unemployed, employment months close to 0
    emp_months = np.where(employment_type == "unemployed", np.random.randint(0, 4, size=n_samples), emp_months)
    emp_months = np.clip(emp_months, 0, 480)

    # 5. Monthly Debt: Base debt calculated as a fraction of income
    base_dti = np.random.beta(a=2.5, b=5.0, size=n_samples)  # center around 0.30 - 0.35
    # High risk individuals have inflated debt
    debt = (income * base_dti).round(-2)
    debt = np.clip(debt, 0, income * 1.5)

    # 6. Credit Score (300 to 850 CIBIL/FICO scale)
    # Influenced slightly by employment and income
    score_mean = 690 + (income > 80000) * 30 - (employment_type == "unemployed") * 80
    credit_score = np.random.normal(loc=score_mean, scale=80, size=n_samples).astype(int)
    credit_score = np.clip(credit_score, 300, 850)

    # 7. Credit Utilisation % (0 to 100%, negatively correlated with credit score)
    util_mean = 85 - (credit_score - 300) * 0.08
    credit_utilisation = np.random.normal(loc=util_mean, scale=18, size=n_samples)
    credit_utilisation = np.clip(credit_utilisation, 2.0, 100.0).round(1)

    # 8. Repayment History
    # Dependent on credit score
    repayment_history = []
    for cs in credit_score:
        if cs >= 760:
            probs = [0.82, 0.15, 0.03, 0.00]
        elif cs >= 680:
            probs = [0.60, 0.30, 0.08, 0.02]
        elif cs >= 580:
            probs = [0.25, 0.40, 0.25, 0.10]
        else:
            probs = [0.05, 0.15, 0.40, 0.40]
        repayment_history.append(
            np.random.choice(["positive", "mostly_positive", "irregular", "poor"], p=probs)
        )
    repayment_history = np.array(repayment_history)

    # 9. Loan Purpose
    purposes = ["personal", "home_improvement", "education", "business", "debt_consolidation"]
    loan_purpose = np.random.choice(purposes, size=n_samples, p=[0.35, 0.20, 0.15, 0.15, 0.15])

    # 10. Loan Amount: Requested loan based on income and purpose
    loan_multiplier = np.random.uniform(2, 18, size=n_samples)
    loan_amount = (income * loan_multiplier).round(-3)
    loan_amount = np.clip(loan_amount, 25000, 3500000)

    # 11. Loan Tenure (months)
    tenure_choices = [12, 24, 36, 48, 60, 84]
    loan_tenure = np.random.choice(tenure_choices, size=n_samples, p=[0.10, 0.25, 0.35, 0.15, 0.10, 0.05])

    # 12. Calculate Probability of Default (PD) using Latent Risk Score Model
    dti = debt / (income + 1e-6)
    loan_to_income = loan_amount / ((income * 12) + 1e-6)

    # Mapped scores
    repay_weights = {"positive": -1.6, "mostly_positive": -0.6, "irregular": 0.9, "poor": 2.2}
    emp_weights = {"salaried": -0.4, "business": 0.0, "self_employed": 0.2, "unemployed": 1.5}
    purpose_weights = {"education": -0.2, "home_improvement": -0.3, "personal": 0.1, "business": 0.3, "debt_consolidation": 0.4}

    repay_contrib = np.array([repay_weights[r] for r in repayment_history])
    emp_contrib = np.array([emp_weights[e] for e in employment_type])
    purpose_contrib = np.array([purpose_weights[p] for p in loan_purpose])

    # Standardized features contribution
    z_score = (credit_score - 680) / 80
    z_util = (credit_utilisation - 40) / 25
    z_dti = (dti - 0.35) / 0.15
    z_lti = (loan_to_income - 1.2) / 0.8
    z_emp_months = np.log1p(emp_months) / 3.0

    latent_risk = (
        -1.3  # Base default rate bias (~18-20% default rate)
        - 1.1 * z_score
        + 0.95 * z_util
        + 1.05 * z_dti
        + 0.65 * z_lti
        - 0.55 * z_emp_months
        + repay_contrib
        + emp_contrib
        + purpose_contrib
        + np.random.logistic(loc=0, scale=0.65, size=n_samples)  # Unobserved stochastic factor
    )

    prob_default = 1.0 / (1.0 + np.exp(-latent_risk))
    loan_default = (prob_default >= 0.50).astype(int)

    df = pd.DataFrame({
        "monthly_income": income,
        "monthly_debt": debt,
        "age": age,
        "employment_months": emp_months,
        "credit_score": credit_score,
        "credit_utilisation_pct": credit_utilisation,
        "loan_amount": loan_amount,
        "loan_tenure_months": loan_tenure,
        "employment_type": employment_type,
        "repayment_history": repayment_history,
        "loan_purpose": loan_purpose,
        "loan_default": loan_default
    })

    return df


if __name__ == "__main__":
    print(f"Generating synthetic credit risk dataset...")
    df = generate_credit_risk_dataset(n_samples=15000, random_state=42)
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved {len(df)} records to {RAW_DATA_PATH}")
    print(f"Default rate: {df['loan_default'].mean():.2%}")
    print("\nSample records:")
    print(df.head(3))
