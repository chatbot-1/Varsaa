# Varsaa — Rainfall Index Insurance Simulator

A small parametric-insurance research prototype asking: **Would a drought policy for sesame farmers in Jalaun have paid when rainfall was low, what would it have paid, and what might it cost?** It uses historical district-level Kharif rainfall to fit rainfall distributions, define a linear payout, backtest and price candidate designs, and compare payouts with reported sesame yields.

## Study choices and data

- **Region and crop:** Jalaun district, Uttar Pradesh; sesame is the crop used to motivate the policy.
- **Season:** Kharif, June–September. The project’s processed annual seasonal series is the input used in fitting, backtesting and pricing.
- **Rainfall:** 44 seasonal observations from 1981–2024. The notebooks describe these district estimates as CHIRPS daily precipitation aggregated using Google Earth Engine. The raw files and checks are in `data/raw/`; analysis uses `data/processed/`.
- **Agricultural outcomes:** sesame area, production and yield from 1997–98 through 2022–23. The basis-risk analysis matches the agricultural year to rainfall by its starting calendar year, a documented working assumption. There are 25 matched seasons.
- Rainfall is a district spatial average, not a farm-level gauge. The rainfall and yield data files do not provide a farm-level link.

## Method

1. Clean seasonal rainfall and sesame data; inspect daily rainfall and explore historical patterns (`notebooks/01_data.ipynb`, `02_explore.ipynb`).
2. Fit a gamma distribution with location fixed at zero and a normal comparison; inspect density and Q–Q plots (`03_fit.ipynb`).
3. Define a capped linear payout: zero at or above trigger, increasing linearly between trigger and exit, and the full limit at or below exit (`src/payout.py`).
4. Backtest three trigger designs with exit fixed at the observed 5th percentile and limit 1,000 (`04_price.ipynb`).
5. Estimate expected payout from the historical average and 100,000 independent gamma-simulated seasons; price a normal-fit sensitivity as well. Apply a 27.5% loading. Bootstrap 1,000 resamples, refitting gamma each time for the middle design.
6. Calibrate trigger and exit on 1981–2004, then report backtest performance on 2005–2024 as a simple out-of-sample check.
7. Compare the middle design’s payout indicator with relative low yield (at or below the matched-sample 20th percentile) and yield at least 20% below the matched-sample median; report both two-by-two tables and a descriptive rainfall–yield regression (`05_basis_risk.ipynb`).

Thresholds are candidates selected from this historical record, not validated product terms. Historical and fitted estimates answer different questions; the fitted gamma price is model-dependent.

## Current results

Gamma fit: shape **15.934**, scale **52.368 mm**, location fixed at **0 mm**. Its AIC is **597.139**, compared with **596.810** for the normal fit: the difference is small and slightly favors the normal by AIC, while gamma is retained for the project’s mandated pricing exercise. The observed 5th-percentile threshold is **523.2 mm**.

For limit 1,000 and a 27.5% loading:

| Candidate design | Trigger / exit (mm) | Historical payout years | Historical mean payout | Gamma expected payout | Loaded premium | Gamma payout probability |
|---|---:|---:|---:|---:|---:|---:|
| p15 / p5 | 601.7 / 523.2 | 7 / 44 | 117.17 | 85.47 | 108.98 | 12.6% |
| p17.5 / p5 | 618.6 / 523.2 | 8 / 44 | 125.95 | 94.64 | 120.66 | 14.8% |
| p20 / p5 | 635.9 / 523.2 | 9 / 44 | 136.94 | 104.66 | 133.44 | 17.3% |

The middle design’s gamma expected payout bootstrap mean is **92.12** per 1,000 limit; the 5th–95th percentile range is **41.52–147.28**. With the same 27.5% loading, the corresponding loaded-premium range is **52.94–187.78**. This is uncertainty from resampling the 44 seasons and refitting gamma, conditional on the selected thresholds and model; it does not include all sources of uncertainty.

For the middle design, the fitted normal model estimates expected payout at **100.13** per 1,000, about **5.49** above the gamma Monte Carlo estimate of **94.64**. The resulting premiums at 27.5% loading are **127.66** (normal) and **120.66** (gamma). This model sensitivity is meaningful relative to the small AIC difference; neither model is proven accurate for rare droughts. The lower-tail empirical CDF discrepancies through the observed p20 are **0.059** for gamma and **0.052** for normal, descriptive diagnostics rather than formal tests.

An early-period calibration (1981–2004) gives a p17.5 trigger of **645.2 mm** and p5 exit of **523.5 mm**. In the 20-season 2005–2024 evaluation period, this policy paid in **5 seasons (25%)** and had an average payout of **150.16** per 1,000, including zero-payout seasons. This small holdout is more honest than a full-sample backtest but is still highly uncertain.

For basis risk, 25 agricultural seasons match. The yield 20th-percentile threshold is **0.13 tonnes/ha**: among six low-yield seasons, three had no payout; among six payout seasons, three were not low-yield years. The simple rainfall–yield regression has R² **0.006** and slope p-value **0.708**. These small-sample district-level associations are descriptive and do not establish causation or farmer-level protection.

The second exploratory low-yield definition (yield below 80% of the matched-sample median) produces the same 6-versus-6 split in this dataset. Neither definition is a verified economic-loss threshold or a farmer-specific yield baseline.

## Figures and outputs

- Distribution fit: [`figures/rainfall_distribution_fit.png`](figures/rainfall_distribution_fit.png), [`figures/rainfall_distribution_qq.png`](figures/rainfall_distribution_qq.png)
- Historical payouts and payout curve: [`figures/historical_payout_backtest.png`](figures/historical_payout_backtest.png), [`figures/payout_function.png`](figures/payout_function.png)
- Bootstrap price uncertainty: [`figures/bootstrap_expected_payout.png`](figures/bootstrap_expected_payout.png)
- Lower-tail distribution comparison: [`figures/rainfall_lower_tail_cdf.png`](figures/rainfall_lower_tail_cdf.png)
- Yield association and residuals: [`figures/basis_risk_yield_regression.png`](figures/basis_risk_yield_regression.png)
- Year-by-year and analysis tables: `data/processed/historical_payout_backtest.csv`, `policy_pricing_comparison.csv`, `bootstrap_expected_payouts.csv`, `out_of_sample_*.csv`, and the `basis_risk_*.csv` files.

## Run locally

From the repository root, create/activate a Python environment, install dependencies, and start the dashboard:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # Streamlit app and runtime functions
streamlit run app/streamlit_app.py
```

To run the notebooks and tests, install development dependencies instead with `pip install -r requirements-dev.txt`. Open and run notebooks in order from the `notebooks/` folder. They read and write paths relative to the repository root and include saved outputs from the current run. `03_fit.ipynb`, `04_price.ipynb`, and `05_basis_risk.ipynb` call reusable functions in `src/`.

Run unit tests from the repository root with `python -m pytest -q tests`.

## Limitations and next improvements

- Only 44 rainfall seasons support tail fitting; the bootstrap range is wide and does not capture model misspecification or climate non-stationarity.
- Gamma Monte Carlo prices assume rainfall is stationary and simulated seasons are independent; temporal dependence and changing drought probabilities are not modeled.
- The gamma and normal fits are both plausible summaries; the AIC difference is negligible. Gamma is retained because the project brief requires it, not because it clearly wins the fit comparison.
- Full-period thresholds are estimated from the same historical record used for the primary backtest, so those results are in-sample. The separate early-calibration/later-evaluation check has only 20 evaluation seasons.
- The 27.5% loading is illustrative, not an expense, reinsurance, capital, tax, or regulatory calculation.
- Yield is available for only 25 matched seasons. Agricultural-year alignment is assumed, district yields have other drivers, and the regression is not causal.
- A crop-stage rainfall index, better aligned loss data, out-of-sample validation, and a second rainfall source would improve a product assessment.

## Plain-language summary

This project tests a simple promise: if Jalaun’s monsoon rainfall is low, an insurance policy pays more, up to a fixed maximum. Across 44 seasons, the middle design would have paid in 8 years and averaged about 126 per 1,000 of cover. A model-based estimate puts the average payout near 95 and an illustrative loaded premium near 121. Because the record is short, the estimated payout is uncertain: the bootstrap range is about 42 to 147. The index also missed half of the low-yield seasons in the available match, showing that district rainfall does not reliably represent every harvest. These are learning estimates, not a real insurance quote.

## Suggested short post

I built a rainfall-index insurance simulator for sesame in Jalaun, India. It fits historical monsoon rainfall, compares three payout triggers, prices them with gamma simulation, a normal-model sensitivity and bootstrap uncertainty, and checks where rainfall payouts disagree with reported yields. The most important finding: a clear rainfall rule is easy to simulate, but matching it to farmers’ actual losses is much harder. This is an exploratory project with district-level data and a short yield record.

## Project layout

```text
README.md
requirements.txt
data/raw/ and data/processed/
notebooks/00_environment_check.ipynb
notebooks/01_data.ipynb
notebooks/02_explore.ipynb
notebooks/03_fit.ipynb
notebooks/04_price.ipynb
notebooks/05_basis_risk.ipynb
src/helpers.py, src/payout.py, src/pricing.py
app/streamlit_app.py
figures/
tests/
requirements-dev.txt
```
