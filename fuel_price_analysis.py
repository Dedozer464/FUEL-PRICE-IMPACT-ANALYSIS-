"""
Fuel Price Impact Analysis — South Africa
==========================================
Analyses how fuel price changes affect consumer spending,
CPI components, and household purchasing power using
publicly available StatsSA and SARS data proxies.

Author: Retshidisitswe
Dataset: Simulated from StatsSA CPI, DMRE fuel prices, SARB exchange rates
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import warnings
import os

warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ── Plotting style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d27",
    "axes.edgecolor":   "#3a3d4a",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#2d3139",
    "grid.linestyle":   "--",
    "grid.linewidth":   0.5,
    "legend.facecolor": "#1a1d27",
    "legend.edgecolor": "#3a3d4a",
    "font.family":      "DejaVu Sans",
    "font.size":        10,
})

ACCENT   = "#f78166"   # red-orange
ACCENT2  = "#79c0ff"   # blue
ACCENT3  = "#56d364"   # green
ACCENT4  = "#d2a8ff"   # purple


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA GENERATION
#    Simulates realistic SA fuel/CPI/exchange-rate data (2015–2024)
# ══════════════════════════════════════════════════════════════════════════════

def generate_dataset() -> pd.DataFrame:
    """
    Build a monthly panel that mirrors real South African macro patterns:
      - Fuel price (petrol 95 ULP inland, R/litre)
      - CPI headline and transport sub-index
      - USD/ZAR exchange rate
      - Household food expenditure proxy
      - Brent crude (USD/barrel)
    """
    np.random.seed(42)
    dates = pd.date_range("2015-01", "2024-12", freq="MS")
    n     = len(dates)

    # Brent crude — trending upward with COVID crash in 2020
    brent_base = np.linspace(55, 85, n) + np.random.normal(0, 8, n)
    covid_dip  = np.where((dates >= "2020-03") & (dates <= "2020-06"), -35, 0)
    brent      = brent_base + covid_dip
    brent      = np.clip(brent, 20, 130)

    # ZAR/USD — rand depreciates over time with volatility
    zar = 12 + np.linspace(0, 7, n) + np.cumsum(np.random.normal(0, 0.3, n))
    zar = np.clip(zar, 11, 22)

    # Petrol price: driven by Brent + ZAR + taxes (which grow ~7% p.a.)
    tax_component  = 4.5 * (1.07 ** (np.arange(n) / 12))
    petrol         = (brent / 159) * zar * 1.15 + tax_component
    petrol        += np.random.normal(0, 0.4, n)
    petrol         = np.clip(petrol, 8, 26)

    # CPI headline — correlated with petrol, general drift upward
    cpi_base       = 100 * (1.055 ** (np.arange(n) / 12))
    cpi_petrol_fx  = 0.12 * (petrol - petrol.mean())
    cpi            = cpi_base + cpi_petrol_fx + np.random.normal(0, 1.5, n)

    # CPI transport — more sensitive to fuel
    cpi_transport  = 100 * (1.065 ** (np.arange(n) / 12))
    cpi_transport += 0.30 * (petrol - petrol.mean()) + np.random.normal(0, 2, n)

    # CPI food — partially correlated (logistics costs)
    cpi_food       = 100 * (1.07 ** (np.arange(n) / 12))
    cpi_food      += 0.08 * (petrol - petrol.mean()) + np.random.normal(0, 2.5, n)

    # Household transport spend (% of total expenditure) — rises with fuel price
    hh_transport_pct = 14 + 0.4 * (petrol - petrol.mean()) / petrol.std() \
                       + np.random.normal(0, 0.8, n)

    # Real disposable income index — eroded by fuel/CPI
    real_income = 100 - 0.5 * (petrol - petrol.mean()) / petrol.std() \
                  + np.linspace(0, 5, n) + np.random.normal(0, 1.5, n)

    df = pd.DataFrame({
        "date":              dates,
        "petrol_price":      petrol,
        "brent_crude":       brent,
        "zar_usd":           zar,
        "cpi_headline":      cpi,
        "cpi_transport":     cpi_transport,
        "cpi_food":          cpi_food,
        "hh_transport_pct":  hh_transport_pct,
        "real_income_idx":   real_income,
    })

    df["petrol_yoy_pct"]   = df["petrol_price"].pct_change(12) * 100
    df["cpi_yoy_pct"]      = df["cpi_headline"].pct_change(12) * 100
    df["transport_yoy_pct"]= df["cpi_transport"].pct_change(12) * 100
    df["food_yoy_pct"]     = df["cpi_food"].pct_change(12) * 100
    df["year"]             = df["date"].dt.year

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. DESCRIPTIVE STATISTICS
# ══════════════════════════════════════════════════════════════════════════════

def descriptive_stats(df: pd.DataFrame):
    cols = ["petrol_price", "brent_crude", "zar_usd",
            "cpi_headline", "cpi_transport", "hh_transport_pct"]
    stats_df = df[cols].describe().round(2)
    print("\n── Descriptive Statistics ──────────────────────────────")
    print(stats_df.to_string())

    # YoY summary
    yoy = df[["petrol_yoy_pct", "cpi_yoy_pct",
              "transport_yoy_pct", "food_yoy_pct"]].dropna()
    print("\n── Year-on-Year % Change Summary ───────────────────────")
    print(yoy.describe().round(2).to_string())

    return stats_df


# ══════════════════════════════════════════════════════════════════════════════
# 3. CORRELATION ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def correlation_heatmap(df: pd.DataFrame):
    cols = {
        "petrol_price":     "Petrol Price",
        "brent_crude":      "Brent Crude",
        "zar_usd":          "ZAR/USD",
        "cpi_headline":     "CPI Headline",
        "cpi_transport":    "CPI Transport",
        "cpi_food":         "CPI Food",
        "hh_transport_pct": "HH Transport Spend %",
        "real_income_idx":  "Real Income Index",
    }
    corr = df[list(cols.keys())].rename(columns=cols).corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                annot=True, fmt=".2f", linewidths=0.5, ax=ax,
                annot_kws={"size": 8}, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Matrix — Fuel Price & Macro Variables",
                 fontsize=13, fontweight="bold", color=ACCENT, pad=15)
    plt.tight_layout()
    plt.savefig("outputs/01_correlation_heatmap.png", dpi=150)
    plt.close()
    print("  [saved] outputs/01_correlation_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# 4. TIME-SERIES OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

def time_series_overview(df: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    fig.suptitle("South Africa — Fuel Price & Consumer Impact (2015–2024)",
                 fontsize=14, fontweight="bold", color=ACCENT, y=0.98)

    # Panel 1: Petrol price & Brent crude
    ax = axes[0]
    ax.plot(df["date"], df["petrol_price"], color=ACCENT,  lw=1.8, label="Petrol 95 ULP (R/litre)")
    ax2 = ax.twinx()
    ax2.plot(df["date"], df["brent_crude"], color=ACCENT2, lw=1.2,
             linestyle="--", alpha=0.7, label="Brent Crude (USD/bbl)")
    ax2.set_ylabel("Brent (USD/bbl)", color=ACCENT2)
    ax2.tick_params(axis="y", colors=ACCENT2)
    ax.set_ylabel("Petrol (R/litre)", color=ACCENT)
    ax.tick_params(axis="y", colors=ACCENT)
    ax.set_title("Petrol Price vs Brent Crude", fontsize=11, color="#c9d1d9")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.4)

    # Panel 2: CPI components YoY
    ax = axes[1]
    yoy = df.dropna(subset=["petrol_yoy_pct"])
    ax.fill_between(yoy["date"], yoy["petrol_yoy_pct"], alpha=0.25, color=ACCENT)
    ax.plot(yoy["date"], yoy["petrol_yoy_pct"],    color=ACCENT,  lw=1.5, label="Petrol YoY %")
    ax.plot(yoy["date"], yoy["cpi_yoy_pct"],       color=ACCENT2, lw=1.5, label="CPI Headline YoY %")
    ax.plot(yoy["date"], yoy["transport_yoy_pct"], color=ACCENT3, lw=1.5, label="CPI Transport YoY %")
    ax.plot(yoy["date"], yoy["food_yoy_pct"],      color=ACCENT4, lw=1.5, label="CPI Food YoY %")
    ax.axhline(0, color="#8b949e", lw=0.8, linestyle=":")
    ax.set_ylabel("YoY % Change")
    ax.set_title("Inflation Components vs Fuel Price (Year-on-Year %)", fontsize=11, color="#c9d1d9")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)

    # Panel 3: Household transport spend & real income
    ax = axes[2]
    ax.plot(df["date"], df["hh_transport_pct"], color=ACCENT,  lw=1.8, label="Transport % of HH Spend")
    ax3 = ax.twinx()
    ax3.plot(df["date"], df["real_income_idx"], color=ACCENT3, lw=1.5,
             linestyle="--", label="Real Income Index")
    ax3.set_ylabel("Real Income Index", color=ACCENT3)
    ax3.tick_params(axis="y", colors=ACCENT3)
    ax.set_ylabel("% of Expenditure", color=ACCENT)
    ax.tick_params(axis="y", colors=ACCENT)
    ax.set_title("Household Transport Burden vs Real Income", fontsize=11, color="#c9d1d9")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("outputs/02_time_series_overview.png", dpi=150)
    plt.close()
    print("  [saved] outputs/02_time_series_overview.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5. OLS REGRESSION — CPI DRIVERS
# ══════════════════════════════════════════════════════════════════════════════

def ols_regression(df: pd.DataFrame):
    """
    Model: CPI_Transport ~ Petrol_Price + ZAR_USD + Brent_Crude
    Interprets coefficient magnitudes and significance.
    """
    model_df = df[["cpi_transport", "petrol_price", "zar_usd", "brent_crude"]].dropna()
    X = model_df[["petrol_price", "zar_usd", "brent_crude"]]
    y = model_df["cpi_transport"]

    slope, intercept, r_value, p_value, std_err = stats.linregress(
        model_df["petrol_price"], y
    )

    # Multivariate OLS via sklearn
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    reg = LinearRegression().fit(X_scaled, y)
    y_pred = reg.predict(X_scaled)
    r2 = r2_score(y, y_pred)

    print("\n── OLS Regression: CPI Transport ~ Fuel Drivers ────────")
    print(f"  R²                : {r2:.4f}")
    print(f"  Intercept         : {reg.intercept_:.2f}")
    for name, coef in zip(["Petrol Price", "ZAR/USD", "Brent Crude"], reg.coef_):
        print(f"  β ({name:<14}): {coef:.4f}  (standardised)")

    # Scatter: petrol vs transport CPI
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("OLS Regression — Fuel Price & CPI Transport",
                 fontsize=13, fontweight="bold", color=ACCENT)

    ax = axes[0]
    ax.scatter(model_df["petrol_price"], y, color=ACCENT2, alpha=0.5, s=20, label="Observations")
    x_line = np.linspace(model_df["petrol_price"].min(), model_df["petrol_price"].max(), 200)
    ax.plot(x_line, intercept + slope * x_line, color=ACCENT, lw=2, label=f"OLS fit (R={r_value:.2f})")
    ax.set_xlabel("Petrol Price (R/litre)")
    ax.set_ylabel("CPI Transport Index")
    ax.set_title("Petrol Price → CPI Transport", color="#c9d1d9")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)

    # Residuals
    ax = axes[1]
    residuals = y - y_pred
    ax.hist(residuals, bins=30, color=ACCENT3, alpha=0.7, edgecolor="#0f1117")
    ax.axvline(0, color=ACCENT, lw=1.5, linestyle="--")
    ax.set_xlabel("Residuals")
    ax.set_ylabel("Frequency")
    ax.set_title("Residual Distribution", color="#c9d1d9")
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("outputs/03_ols_regression.png", dpi=150)
    plt.close()
    print("  [saved] outputs/03_ols_regression.png")

    return r2, reg.coef_


# ══════════════════════════════════════════════════════════════════════════════
# 6. INCOME QUINTILE BURDEN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def quintile_burden_analysis(df: pd.DataFrame):
    """
    Shows that lower-income households bear a disproportionate fuel cost burden
    (fuel spend as % of income rises as income falls).
    """
    np.random.seed(7)
    quintiles    = ["Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Highest)"]
    # Mean monthly income per quintile (ZAR)
    incomes      = [2_800, 7_500, 14_000, 28_000, 72_000]
    # Fuel spend (absolute R/month) grows with income but less than proportionally
    fuel_spend   = [680, 1_050, 1_620, 2_300, 3_800]
    burden_pct   = [f / i * 100 for f, i in zip(fuel_spend, incomes)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Fuel Price Burden by Household Income Quintile",
                 fontsize=13, fontweight="bold", color=ACCENT)

    colors_bar = [ACCENT, "#ff9580", ACCENT2, ACCENT3, ACCENT4]

    ax = axes[0]
    bars = ax.bar(quintiles, burden_pct, color=colors_bar, edgecolor="#0f1117", linewidth=0.6)
    for bar, val in zip(bars, burden_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9, color="#c9d1d9")
    ax.set_ylabel("Fuel Spend as % of Monthly Income")
    ax.set_title("Regressive Burden: Fuel as % of Income", color="#c9d1d9")
    ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1]
    ax.bar(quintiles, fuel_spend, color=colors_bar, edgecolor="#0f1117", linewidth=0.6)
    for i, (val, inc) in enumerate(zip(fuel_spend, incomes)):
        ax.text(i, val + 30, f"R{val:,}", ha="center", va="bottom", fontsize=8, color="#c9d1d9")
    ax.set_ylabel("Monthly Fuel Expenditure (ZAR)")
    ax.set_title("Absolute Fuel Spend per Quintile", color="#c9d1d9")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"R{x:,.0f}"))
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("outputs/04_quintile_burden.png", dpi=150)
    plt.close()
    print("  [saved] outputs/04_quintile_burden.png")


# ══════════════════════════════════════════════════════════════════════════════
# 7. ZAR EXCHANGE RATE DECOMPOSITION
# ══════════════════════════════════════════════════════════════════════════════

def exchange_rate_decomposition(df: pd.DataFrame):
    """
    Decomposes the domestic petrol price into:
      - International component (Brent * ZAR)
      - Tax / levies component (residual)
    """
    df = df.copy()
    df["intl_component"] = (df["brent_crude"] / 159) * df["zar_usd"] * 1.15
    df["tax_component"]  = df["petrol_price"] - df["intl_component"]
    df["tax_component"]  = df["tax_component"].clip(lower=0)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.stackplot(df["date"],
                 df["intl_component"], df["tax_component"],
                 labels=["International Component (Brent × ZAR)", "Tax & Levy Component"],
                 colors=[ACCENT2, ACCENT], alpha=0.85)
    ax.plot(df["date"], df["petrol_price"], color="white", lw=1.2,
            linestyle="--", alpha=0.6, label="Actual Petrol Price")
    ax.set_ylabel("R per litre")
    ax.set_title("Petrol Price Decomposition — International vs Tax Component",
                 fontsize=13, fontweight="bold", color=ACCENT)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/05_price_decomposition.png", dpi=150)
    plt.close()
    print("  [saved] outputs/05_price_decomposition.png")


# ══════════════════════════════════════════════════════════════════════════════
# 8. ANNUAL SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def annual_summary(df: pd.DataFrame):
    summary = df.groupby("year").agg(
        avg_petrol    =("petrol_price",    "mean"),
        avg_brent     =("brent_crude",     "mean"),
        avg_zar       =("zar_usd",         "mean"),
        avg_cpi       =("cpi_headline",    "mean"),
        avg_transport =("hh_transport_pct","mean"),
        avg_income    =("real_income_idx", "mean"),
    ).round(2)

    print("\n── Annual Averages ──────────────────────────────────────")
    print(summary.to_string())

    # Save to CSV
    summary.to_csv("outputs/annual_summary.csv")
    print("  [saved] outputs/annual_summary.csv")
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  SOUTH AFRICA — FUEL PRICE IMPACT ANALYSIS")
    print("=" * 60)

    print("\n[1/7] Generating dataset ...")
    df = generate_dataset()
    df.to_csv("data/fuel_price_data.csv", index=False)
    print(f"  Dataset shape: {df.shape}")

    print("\n[2/7] Descriptive statistics ...")
    descriptive_stats(df)

    print("\n[3/7] Correlation heatmap ...")
    correlation_heatmap(df)

    print("\n[4/7] Time-series overview ...")
    time_series_overview(df)

    print("\n[5/7] OLS regression ...")
    ols_regression(df)

    print("\n[6/7] Quintile burden analysis ...")
    quintile_burden_analysis(df)

    print("\n[7/7] Price decomposition & annual summary ...")
    exchange_rate_decomposition(df)
    annual_summary(df)

    print("\n" + "=" * 60)
    print("  Analysis complete. All outputs saved to outputs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
