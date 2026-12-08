# Airport passenger flow project (Group 9)
_Last update: 2026-12-01_

---
The project code has 3 scripts to be run in order. Each one reads what the previous one wrote (sequential).

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `clean_cbp.py` | `data/raw/` (CBP Airport Wait Times exports) | `data/processed/cbp_clean.csv`, `cbp_hourly_grid.csv`, `cbp_quality_report.txt` |
| 2 | `eda_features.py` | `data/processed/cbp_hourly_grid.csv` | `data/processed/model_table_<TAG>.csv`, `outputs/<TAG>/eda/` |
| 3 | `model_tournament.py` | `data/processed/model_table_<TAG>.csv` | `outputs/<TAG>/tournament/` |

`<TAG>` is the airport and terminal, for example `JFK_terminal_4_iat`.

---
## Requirements

The code was executed in `Python 3.14.7` within a virtual environment and requires the following list of libraries:

```
lightgbm==4.7.0
matplotlib==3.11.2
ngboost==0.6.1
numpy==2.5.5
openpyxl==3.1.5
pandas==2.3.3
quantile-forest==1.5.0
scikit-learn==1.9.1
scipy==1.18.1
statsmodels==0.15.0
```

A `pip install <library>` could be used if one of them is missing.

Also for replicability, a `requirements.txt` is provided with the exact versions used in the virtual environment, and each airport/terminal execution has a `run_info.json` file with the libraries used in that exact run.

---

## 1. Raw data extraction

1. Open https://awt.cbp.gov
2. Pick an airport or terminal. Set the dates. The site offered 2023-05-03 to 2026-11-28 when this was written and only keeps the last three years, so the earliest dates disappear over time.
3. Click **Create Report**, then **Export to CSV**. Use CSV, not Excel: the Excel file stores dates as plain numbers and has no site ID or update time.
4. Put the file in `data/raw/` without opening or editing it. Write down the download date.

The full history of one terminal comes in a single export (JFK Terminal 4: about 30,000 rows, 5 MB). Exports with overlapping dates are fine, duplicates are removed.

## 2. Execution

The pipeline must be executed in this order. In this case, the execution is being made for the JFK (New York) airport.

```
python clean_cbp.py --input data/raw --output data/processed
python eda_features.py --airport JFK
python model_tournament.py --table data/processed/model_table_JFK_terminal_4_iat.csv --quick
python model_tournament.py --table data/processed/model_table_JFK_terminal_4_iat.csv
```

`--quick` is a test run with small models (a few minutes). The full run fits every model six times (five validation folds and the final test).

For another airport or terminal, repeat steps 2 and 3 with the params "airport" or "terminal", for example:  `--airport LAX` or `--terminal "exact terminal name"`.

## 3. Outputs

| File | Content |
|---|---|
| `leaderboard_test.csv` | CRPS, pinball loss, RMSE, coverage, interval width, PIT, run-time |
| `cv_leaderboard.csv`, `cv_folds.csv` | rolling-origin validation on the training period |
| `significance_vs_benchmark.csv` | Diebold-Mariano and paired t-tests against the tree + copula benchmark |
| `copula_strength.csv`, `copula_strength.png` | Forecast loss for each copula strength rho, on training data only |
| `staffing_costs.csv` | Cost per hour by model and fractile, and for the booths actually opened |
| `feature_importance.csv`, `tree_segments.txt` | Interpretability of the models. |
| `test_forecasts.csv` | Every test forecast, so any table or figure can be rebuilt |
| `pit_histograms.png`, `forecast_last_week.png`, `feature_importance.png` | Figures |
| `run_info.json` | Settings, seed, service rate, package versions |

### Using the baseline script with the cleaned data

The baseline script was written for the Hugging Face file. To run it on the official data, replace its download-and-read step with this. It gives the cleaned file the Hugging Face column names, so the rest of that script stays as it is.

```python
DATA_FILE = "data/processed/cbp_clean.csv"

HF_NAMES = {
    "date": "flight_date", "hour": "hour_of_day",
    "passengers_total": "total_passengers", "flights": "flight_count", "booths": "booths_used",
    "passengers_us": "us_citizen_count", "passengers_non_us": "non_us_citizen_count",
    "passengers_global_entry": "global_entry_count",
    "wait_avg": "avg_wait", "wait_max": "max_wait",
    "wait_us_avg": "us_citizen_avg_wait", "wait_us_max": "us_citizen_max_wait",
    "wait_non_us_avg": "non_us_citizen_avg_wait", "wait_non_us_max": "non_us_citizen_max_wait",
    "source_updated_at": "scraped_at",
}
df = pd.read_csv(DATA_FILE, parse_dates=["date"]).rename(columns=HF_NAMES)
df["hour_range"] = [f"{h:02d}00 - {(h + 1) % 24:02d}00" for h in df["hour_of_day"]]
df = df[df["airport"].isin(AIRPORTS) & (df["flight_date"] <= SNAPSHOT_END)]
```

## 4. Assumptions and configurations

They are the settings at the top of `eda_features.py` and `model_tournament.py`.

- **Airport and terminal**: default is the busiest terminal of the airport selected.
- **Forecast horizon**: day-ahead: forecasts for a day are made at midnight before it. Passenger counts less than 24 hours old are never used.
- **Flights as a feature** (`USE_FLIGHT_COUNT`): CBP gives flights that actually arrived, not the schedule. Using it assumes the schedule held and flatters every model. The tree + copula benchmark cannot run without it, so with it switched off the benchmark falls back to the plain regression tree.
- **Hours scored**  (`SCORE_ONLY_HOURS_WITH_ARRIVALS`): only hours with at least one arriving flight, to match the benchmark.
- **One terminal at a time, or all terminals of an airport in one model**: these scripts do one terminal at a time. The baseline script pools the terminals of an airport.
- **Service rate and cost ratio for staffing**: the service rate is estimated from the busiest quarter of training hours. It is an assumption, not an observation.
- **Model sizes**: fixed, not tuned. Tune can be a future work and would be made only with the validation folds.
- **NGBoost distribution**: Normal. Passenger counts cannot be negative and have many zeros, so this is a simplification.

## 5. Limitations

- **The benchmark is not the paper's system, it is the nearest thing hourly data allow.** Guo et al. had one row per passenger: a tree per passenger, then a copula across the passengers of a flight. Here the unit is the flight: a tree for passengers per flight, then a copula across the flights of the hour (`tree_copula`). The working-paper version of Guo et al. fits a Gamma distribution in each leaf (check this against the published article); this pipeline uses the raw leaf outcomes.
- **The copula strength rho is not a measurement of how alike flights are.** CBP never reports one flight's passengers, only the hourly total and the number of flights, so "passengers per flight" is an hourly average. In a check with simulated flights that were fully independent, the method still chose rho between 0.7 and 0.9 and rho = 0 still looked worst. Report rho as a setting for the width of the forecast.
- **`tree_copula` was written from the baseline charts, not from the baseline script.** Its features, tree size and rho grid still have to be matched to that script.
- **Conformal calibration is written out in the script**, not taken from MAPIE, because the rolling version needed for time series is short and easier to explain. Report Section 5.6 names MAPIE.
- **No SHAP values.** Feature importance is by shuffling one feature at a time.
- **No OpenSky or weather features.**
- **Clock changes are ignored.** Times are local airport time as CBP reports them.
- **Missing hours become zeros.** CBP leaves out hours with no arriving flight; the hourly grid sets those to 0 passengers. Days with no rows at all stay empty and are not used.

## 6. Models Used

| Name | Short Description |
|---|---|
| seasonal_naive | Quantiles of the same weekday and hour over the last 8 weeks. |
| sarima | SARIMA with calendar and flight covariates, normal errors. |
| tree_copula | __Benchmark:__ based on the two phases (Guo et al.): <br> 1. A regression tree predicts passengers per flight. <br> 2. The flights of the hour are added up, tied together by a Gaussian copula with one strength rho, chosen on training data. |
| regression_tree | One regression tree on hourly totals, no copula; the forecast distribution is the spread of past outcomes in the leaf. |
| quantile_forest | Quantile regression forest (Meinshausen, 2006). |
| lightgbm_quantile | Gradient boosting, one model per quantile, quantiles sorted afterwards so they cannot cross. |
| lightgbm_conformal | Same as last one, then widened or narrowed by conformal calibration using the errors of the most recent weeks (a rolling version of conformalized quantile regression, (Romano et al., 2019)). |
| ngboost | Natural gradient boosting with a normal predictive distribution. |