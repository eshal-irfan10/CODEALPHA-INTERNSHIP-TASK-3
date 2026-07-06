"""
Task 3: Sales Prediction using Python
Predict sales based on advertising spend across platforms (TV, Radio, Newspaper).
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Advertising.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"


def load_and_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.columns = df.columns.str.strip()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()
    df = df.drop_duplicates()
    return df


def explore_data(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("DATA OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print("\nSummary statistics:")
    print(df.describe().round(2))
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nCorrelation with Sales:")
    print(df.corr()[TARGET].sort_values(ascending=False).round(3))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=axes[0, 0], fmt=".2f")
    axes[0, 0].set_title("Feature Correlation Matrix")

    for ax, col in zip(axes.flat[1:], FEATURES):
        sns.regplot(data=df, x=col, y=TARGET, ax=ax, scatter_kws={"alpha": 0.6})
        ax.set_title(f"{col} Spend vs Sales")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_eda.png", dpi=150)
    plt.close()


def select_features(df: pd.DataFrame) -> list[str]:
    """Feature selection using correlation threshold and variance check."""
    corr = df[FEATURES].corrwith(df[TARGET]).abs()
    selected = corr[corr >= 0.15].index.tolist()
    if not selected:
        selected = FEATURES.copy()

    low_variance = [c for c in selected if df[c].std() < 1e-6]
    selected = [c for c in selected if c not in low_variance]

    print("\n" + "=" * 60)
    print("FEATURE SELECTION")
    print("=" * 60)
    for col in FEATURES:
        status = "SELECTED" if col in selected else "EXCLUDED (low correlation)"
        print(f"  {col}: corr={corr[col]:.3f} -> {status}")
    return selected


def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = []
    fitted = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")

        results.append(
            {
                "Model": name,
                "R2": r2_score(y_test, y_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
                "MAE": mean_absolute_error(y_test, y_pred),
                "CV R2 (mean)": cv_scores.mean(),
            }
        )
        fitted[name] = model

    results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(results_df.round(4).to_string(index=False))
    return results_df, fitted


def analyze_advertising_impact(df: pd.DataFrame, model, features: list[str]) -> None:
    print("\n" + "=" * 60)
    print("ADVERTISING IMPACT ANALYSIS")
    print("=" * 60)

    if hasattr(model, "coef_"):
        coefs = pd.Series(model.coef_, index=features, name="Coefficient")
        print("\nLinear model coefficients (per $1k spend impact on sales units):")
        print(coefs.round(4))
    elif hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=features, name="Importance")
        print("\nRandom Forest feature importance:")
        print(imp.round(4))

    avg_spend = df[features].mean()
    scenarios = {
        "Current Average": avg_spend,
        "Boost TV +20%": avg_spend.copy(),
        "Boost Radio +20%": avg_spend.copy(),
        "Boost Newspaper +20%": avg_spend.copy(),
        "Balanced +10% All": avg_spend * 1.10,
    }
    scenarios["Boost TV +20%"]["TV"] *= 1.20
    scenarios["Boost Radio +20%"]["Radio"] *= 1.20
    scenarios["Boost Newspaper +20%"]["Newspaper"] *= 1.20

    scenario_df = pd.DataFrame(scenarios).T
    scenario_df["Predicted Sales"] = model.predict(scenario_df[features])
    baseline = scenario_df.loc["Current Average", "Predicted Sales"]
    scenario_df["Sales Lift"] = scenario_df["Predicted Sales"] - baseline

    print("\nWhat-if scenario analysis (predicted sales units):")
    print(scenario_df.round(2))

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4C72B0" if v >= 0 else "#C44E52" for v in scenario_df["Sales Lift"]]
    scenario_df["Sales Lift"].plot(kind="bar", ax=ax, color=colors)
    ax.set_ylabel("Sales Lift (units)")
    ax.set_title("Impact of 20% Platform Spend Increase on Predicted Sales")
    ax.axhline(0, color="black", linewidth=0.8)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_advertising_impact.png", dpi=150)
    plt.close()

    return scenario_df


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=results_df, x="Model", y="R2", hue="Model", legend=False, palette="viridis", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Model Performance (R² on Test Set)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_model_comparison.png", dpi=150)
    plt.close()


def plot_actual_vs_predicted(y_test, y_pred, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred, alpha=0.7, edgecolors="k", linewidth=0.5)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title(f"Actual vs Predicted — {model_name}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_actual_vs_predicted.png", dpi=150)
    plt.close()


def print_business_insights(df: pd.DataFrame, features: list[str], scenario_df: pd.DataFrame) -> None:
    tv_lift = scenario_df.loc["Boost TV +20%", "Sales Lift"]
    radio_lift = scenario_df.loc["Boost Radio +20%", "Sales Lift"]
    paper_lift = scenario_df.loc["Boost Newspaper +20%", "Sales Lift"]

    best_platform = max(
        [("TV", tv_lift), ("Radio", radio_lift), ("Newspaper", paper_lift)],
        key=lambda x: x[1],
    )

    print("\n" + "=" * 60)
    print("BUSINESS & MARKETING INSIGHTS")
    print("=" * 60)
    print(
        f"""
1. Highest ROI platform: {best_platform[0]} — a 20% spend increase yields
   ~{best_platform[1]:.2f} additional sales units (model estimate).

2. TV advertising shows the strongest relationship with sales
   (correlation: {df['TV'].corr(df[TARGET]):.2f}). Prioritize TV budget
   when scaling campaigns.

3. Radio is a strong secondary channel (correlation: {df['Radio'].corr(df[TARGET]):.2f})
   and complements TV for broader reach.

4. Newspaper spend has weak correlation with sales
   (correlation: {df['Newspaper'].corr(df[TARGET]):.2f}). Consider reallocating
   newspaper budget toward TV and Radio.

5. Recommended strategy: Allocate ~60-70% to TV, ~25-35% to Radio, and
   minimize Newspaper unless brand-awareness (not sales) is the goal.

6. Use the trained regression model to simulate budget changes before
   committing spend — e.g. predict sales for planned Q3 ad budgets.
"""
    )


def main():
    sns.set_theme(style="whitegrid")

    df = load_and_clean_data(DATA_PATH)
    explore_data(df)
    selected_features = select_features(df)

    X = df[selected_features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results_df, fitted = train_models(X_train, X_test, y_train, y_test)
    plot_model_comparison(results_df)

    best_model = fitted["Linear Regression"]
    y_pred = best_model.predict(X_test)
    plot_actual_vs_predicted(y_test, y_pred, "Linear Regression")

    scenario_df = analyze_advertising_impact(df, best_model, selected_features)
    print_business_insights(df, selected_features, scenario_df)

    results_df.to_csv(OUTPUT_DIR / "model_results.csv", index=False)
    scenario_df.to_csv(OUTPUT_DIR / "scenario_analysis.csv")

    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
