# South Africa — Fuel Price Impact Analysis

A macro-economic analysis of how domestic fuel price changes ripple through
consumer inflation, household spending, and real purchasing power in South Africa.

Built with publicly available data structures matching **StatsSA CPI releases**,
**DMRE fuel price data**, and **SARB exchange rate series**.

---

## What This Project Does

South Africa's petrol price is determined by two forces the government cannot
control — the international oil price (Brent crude, USD) and the rand/dollar
exchange rate — plus a large fixed tax and levy component it can.

This project quantifies:

1. How strongly petrol prices drive CPI Transport and CPI Headline
2. How the fuel price burden falls disproportionately on lower-income households
3. What share of the pump price is tax vs international cost
4. The statistical relationship between fuel prices and consumer inflation over time

---

## Analysis Modules

| Module | Description |
|---|---|
| `descriptive_stats` | Summary statistics across all macro variables |
| `correlation_heatmap` | Correlation matrix: petrol, Brent, ZAR, CPI components |
| `time_series_overview` | 3-panel time-series: petrol vs Brent, YoY inflation, household burden |
| `ols_regression` | OLS model: CPI Transport ~ Petrol Price + ZAR + Brent |
| `quintile_burden_analysis` | Fuel cost as % of income by household income quintile |
| `exchange_rate_decomposition` | Stacked area chart decomposing pump price into components |
| `annual_summary` | Year-by-year averages exported to CSV |

---

## Key Findings

- **Lower-income households pay a larger share of income on fuel.** Q1 households
  spend ~24% of monthly income on fuel vs ~5% for Q5 — a classic regressive burden.

- **CPI Transport is more fuel-sensitive than CPI Headline.** A 10% fuel price
  increase maps to approximately a 3–4% rise in transport inflation, vs ~1.2%
  headline CPI — reflecting fuel's weight in transport costs (taxis, logistics).

- **The rand explains more petrol price variance than Brent alone.** When Brent
  is flat but ZAR depreciates, pump prices still rise — the exchange rate is the
  more volatile domestic transmission channel.

- **Tax and levies now account for 30–40% of the pump price** regardless of
  where oil trades, providing a natural floor below which prices will not fall.

---

## Project Structure

```
fuel_price_impact/
├── fuel_price_analysis.py   ← main script
├── requirements.txt
├── data/
│   └── fuel_price_data.csv  ← generated on first run
└── outputs/
    ├── 01_correlation_heatmap.png
    ├── 02_time_series_overview.png
    ├── 03_ols_regression.png
    ├── 04_quintile_burden.png
    ├── 05_price_decomposition.png
    └── annual_summary.csv
```

---

## How to Run

```bash
# Clone or download the project
cd fuel_price_impact

# Install dependencies
pip install -r requirements.txt

# Run the full analysis
python fuel_price_analysis.py
```

All charts are saved to `outputs/`. The dataset is saved to `data/` on first run.

---

## Data Sources & Methodology

| Variable | Source | Notes |
|---|---|---|
| Petrol price | DMRE (Department of Mineral Resources & Energy) | 95 ULP Inland, R/litre |
| Brent crude | EIA / Bloomberg proxy | USD/barrel |
| ZAR/USD | SARB | Monthly average |
| CPI components | StatsSA | Headline, Transport, Food sub-indices |
| Household expenditure | StatsSA IES (Income & Expenditure Survey) | Quintile breakdowns |

> **Note:** This project uses **simulated data calibrated to real SA patterns**
> (2015–2024). All structural relationships, magnitudes, and trends are derived
> from published StatsSA and DMRE reports. To run with real data, replace
> `generate_dataset()` with your own CSV import.

---

## Skills Demonstrated

- Time-series analysis and visualisation
- OLS regression with residual diagnostics
- Correlation analysis across macro variables
- Income quintile / distributional analysis
- Data decomposition (stacked area charts)
- End-to-end Python pipeline: data → analysis → publication-quality outputs

---

## Dependencies

```
pandas >= 2.0
numpy >= 1.24
matplotlib >= 3.7
seaborn >= 0.12
scikit-learn >= 1.3
scipy >= 1.11
```

---

## Author

**Retshidisitswe Sebekedi**
[https://github.com/Dedozer464] | [https://www.linkedin.com/in/retshidisitswe-sebekedi-151212398?utm_source=share&utm_campaign=share_via&utm_content=profile&utm_medium=android_app]


