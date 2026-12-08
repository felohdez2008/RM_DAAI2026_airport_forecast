"""
---------------------------------------------------------------------------------
-- Script name: eda_features.py
-- Description: Explore the cleaned data, then build the features table that the
--              models will use.
-- Step of the pipeline: 2
------------------------------------ Inputs -------------------------------------
-- Last step's (clean_cbp.py) output file from the processed folder:
-- cbp_hourly_grid.csv
------------------------------------ Outputs ------------------------------------
-- In the processed data folder:
--  data/processed/model_table_<TAG>.csv
--      one row per hour: target, features, split
--  outputs/<TAG>/eda/
--      figures and summary tables
-- Note: <TAG> is the airport and terminal, e.g. JFK_terminal_4_iat
-------------------------------- Run Params -------------------------------------
-- airport : 3 letter code of a specific airport to run.
-- grid : Relative route for last step's output.
-- outputs : Name for the outputs folder.
-- processed : Relative route for the processed data folder.
-- terminal : Complete case-sensitive name for the airport terminal.
---------------------------------------------------------------------------------
---------------------------------- Comments -------------------------------------
-- The forecast for every hour of day D is assumed to be made at midnight
-- before D (a day-ahead forecast). So a feature may only use
--  (a) the calendar, which is known in advance, or
--  (b) passenger counts that are at least HORIZON_HOURS old.
-- Nothing in this script is fitted on the data (no scaling, no encoding learned
-- from the data), so there is nothing here that could leak from test to train.
-- The train/test split is by date: first 80% of days to train, last 20% to test.
---------------------------------------------------------------------------------
"""
import argparse
import matplotlib
import matplotlib.pyplot    as plt
import numpy                as np
import pandas               as pd
import re
from matplotlib.colors      import LinearSegmentedColormap
from pandas.tseries.holiday import USFederalHolidayCalendar
from pathlib                import Path

matplotlib.use("Agg")

"""
---------------------------------------------------------------------------------
-- 1. Settings.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
# Forecast variable
TARGET = "passengers_total"
# Train/test split proportion
TEST_SHARE = 0.20
# Minimum lag in hours
HORIZON_HOURS = 24

# The number of flights arriving in an hour is a strong predictor. A real
# forecaster would know the SCHEDULED number in advance; CBP only gives the
# number that ACTUALLY arrived. Using it assumes the schedule held, which makes
# every model look a little better than it would in live use.
# Can be set to False for the strict version.
USE_FLIGHT_COUNT = True

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
BLUE_RED = LinearSegmentedColormap.from_list("blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#c0392b"])

plt.rcParams.update({
    "axes.axisbelow": True,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.labelcolor": MUTED,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlecolor": TEXT,
    "axes.titlelocation": "left",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.dpi": 150,
    "font.size": 10,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

def save(figure, folder, name):
    """
    Saves a figure to the outputs folder and closes it.
    """
    figure.savefig(folder / name)
    plt.close(figure)


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 2. Loading the data and inspecting it.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def load_terminal(grid_path, airport, terminal):
    """
    Reads the hourly grid and keep one terminal.
    Returns (hourly table, tag).
    """
    grid = pd.read_csv(grid_path, parse_dates=["datetime", "date"])
    print(f"INFO: Loaded {grid_path}: {grid.shape[0]} rows, {grid.shape[1]} columns")

    at_airport = grid[grid["airport"] == airport.upper()]
    if at_airport.empty:
        raise SystemExit(f"ERROR: No rows for airport {airport}. Found: {sorted(grid['airport'].unique())}")

    totals = at_airport.groupby("terminal")[TARGET].sum().sort_values(ascending=False)
    if terminal is None:
        terminal = totals.index[0]
        print(f"INFO: No terminal given, using the busiest one: {terminal}")
    elif terminal not in totals.index:
        raise SystemExit(f"ERROR: Terminal '{terminal}' not found. Found: {list(totals.index)}")

    hourly = (at_airport[at_airport["terminal"] == terminal]
              .sort_values("datetime").reset_index(drop=True))

    # One row per hour and no gaps: the lag features below rely on this.
    seconds_between_rows = hourly["datetime"].diff().dropna().dt.total_seconds()
    assert (seconds_between_rows == 3600).all(), \
        "WARNING: The hourly grid has duplicate or missing hours. Re-run clean_cbp.py."

    tag = f"{airport.upper()}_{re.sub(r'[^a-z0-9]+', '_', terminal.lower()).strip('_')}"
    return hourly, tag


def describe_data(hourly, folder):
    """
    Describes the data shape, its types, and generates summary
    statistics and data-quality counts.
    """
    reported = hourly[hourly["reported_by_cbp"]]
    days = hourly.groupby("date")["day_has_data"].first()

    columns = [TARGET, "flights", "booths", "wait_avg", "wait_max",
               "passengers_us", "passengers_non_us", "passengers_global_entry"]
    summary = reported[columns].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T.round(1)
    summary.to_csv(folder / "summary_statistics.csv")

    # Unusually high hours, judged against the same weekday and hour:
    # more than 3 interquartile ranges above the upper quartile.
    group = hourly.assign(dow=hourly["datetime"].dt.dayofweek).groupby(["dow", "hour"])[TARGET]
    q1, q3 = group.transform(lambda s: s.quantile(0.25)), group.transform(lambda s: s.quantile(0.75))
    extreme = hourly[TARGET] > q3 + 3 * (q3 - q1)

    overview = pd.Series({
        "First date": hourly["date"].min().date(),
        "Last date": hourly["date"].max().date(),
        "Days in range": len(days),
        "Days with no data at all (kept empty, not used)": int((~days).sum()),
        "Hours in range": len(hourly),
        "Hours reported by CBP": int(hourly["reported_by_cbp"].sum()),
        "Hours with no flight (set to 0 passengers)": int((hourly["day_has_data"] & ~hourly["reported_by_cbp"]).sum()),
        "Share of usable hours with 0 passengers": round(float((hourly.loc[hourly["day_has_data"], TARGET] == 0).mean()), 3),
        "Extreme peak hours (kept)": int(extreme.sum()),
        "Mean passengers per reported hour": round(float(reported[TARGET].mean()), 1),
    }, name="value")
    overview.to_csv(folder / "data_overview.csv", header=True)

    print("\nDATA OVERVIEW"); print(overview.to_string())
    print("\nSUMMARY STATISTICS (hours reported by CBP)"); print(summary.to_string())
    print("\nCOLUMN TYPES"); print(hourly.dtypes.to_string())


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 3. Exploratory analysis figures.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def make_figures(hourly, folder, title_suffix):
    usable = hourly[hourly["day_has_data"]]
    reported = hourly[hourly["reported_by_cbp"]]

    # (a) How is the target distributed?
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(usable[TARGET], bins=50, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.set_title(f"Passengers per hour{title_suffix}")
    ax.set_xlabel("Passengers arriving in the hour")
    ax.set_ylabel("Number of hours")
    ax.text(0.98, 0.92, f"{(usable[TARGET] == 0).mean():.0%} of hours have no passengers",
            transform=ax.transAxes, ha="right", color=MUTED)
    save(fig, folder, "a_target_distribution.png")

    # (b) Level over time: trend, seasonality, breaks, missing days.
    daily = usable.groupby("date")[TARGET].sum()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(daily.index, daily.values, color = "#b6d5f8", linewidth=0.8, label="Daily total")
    ax.plot(daily.index, daily.rolling(28, min_periods=14).mean(), color=BLUE, linewidth=2,
            label="28-day average")
    ax.set_title(f"Passengers per day{title_suffix}")
    ax.set_ylabel("Passengers per day")
    ax.legend(loc="lower left", ncols=2)
    save(fig, folder, "b_daily_passengers.png")

    # (c) The weekly shape: which hours of which weekdays are busy.
    by_slot = (usable.assign(dow=usable["datetime"].dt.dayofweek)
               .pivot_table(index="dow", columns="hour", values=TARGET, aggfunc="mean"))
    fig, ax = plt.subplots(figsize=(9, 3.2))
    image = ax.imshow(by_slot.values, aspect="auto", cmap=BLUE_RAMP)
    ax.set_yticks(range(7), WEEKDAYS)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("Hour the flight arrived (local time)")
    ax.grid(False)
    ax.set_title(f"Average passengers by weekday and hour{title_suffix}")
    fig.colorbar(image, ax=ax, label="Average passengers per hour", pad=0.02)
    save(fig, folder, "c_weekday_hour_heatmap.png")

    # (d) Seasonality over the year.
    by_month = daily.groupby(daily.index.month).mean()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(by_month.index, by_month.values, color=BLUE, width=0.7)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title(f"Seasonality of monthly passengers{title_suffix}")
    ax.set_ylabel("Passengers per day")
    ax.grid(axis="x", visible=False)
    save(fig, folder, "d_monthly_pattern.png")

    # (e) Passengers against flights.
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(reported["flights"], reported[TARGET], s=8, color=BLUE, alpha=0.15, linewidths=0)
    ax.set_title("Passengers and flights in the same hour")
    ax.set_xlabel("Flights arriving in the hour")
    ax.set_ylabel("Passengers")
    save(fig, folder, "e_passengers_vs_flights.png")

    # (f) Correlation matrix of the measured variables.
    names = {TARGET: "Passengers", "flights": "Flights", "booths": "Booths open",
             "wait_avg": "Average wait", "wait_max": "Longest wait",
             "passengers_non_us": "Non-US passengers", "passengers_global_entry": "Global Entry"}
    correlation = reported[list(names)].rename(columns=names).corr()
    correlation.round(3).to_csv(folder / "correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(6.2, 5))
    image = ax.imshow(correlation.values, cmap=BLUE_RED, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), correlation.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), correlation.index); ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            value = correlation.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > 0.6 else TEXT)
    ax.set_title("Correlation between variables (reported hours)")
    fig.colorbar(image, ax=ax, label="correlation", pad=0.02)
    save(fig, folder, "f_correlation_matrix.png")

    # (g) Passengers per open booth: the starting point for the service rate
    # used in the staffing model.
    per_booth = (reported[TARGET] / reported["booths"].where(reported["booths"] > 0)).dropna()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(per_booth[per_booth <= per_booth.quantile(0.99)], bins=50, color=BLUE,
            edgecolor="white", linewidth=0.6)
    ax.axvline(per_booth.median(), color=TEXT, linewidth=1)
    ax.text(per_booth.median(), 1.01, f"Median: {per_booth.median():.0f}",
            transform=ax.get_xaxis_transform(), color=TEXT, va="bottom", ha="center", fontsize=9)
    ax.set_title("Passengers per open booth, per hour", pad=18)
    ax.set_xlabel("Passengers per booth-hour (highest 1% not shown)")
    ax.set_ylabel("Number of hours")
    save(fig, folder, "g_passengers_per_booth.png")
    per_booth.describe(percentiles=[0.5, 0.75, 0.9]).round(1).to_csv(folder / "passengers_per_booth.csv")


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 4. Feature creation and choosing.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def build_features(hourly):
    """
    Adds the feature columns (all start with f_) and returns the model table.
    """
    table = hourly[["datetime", "date", "hour", "reported_by_cbp", "day_has_data", "booths"]].copy()
    table["y"] = hourly[TARGET].astype(float)
    when = table["datetime"]

    # Calendar: known in advance.
    table["f_hour"] = when.dt.hour
    table["f_dow"] = when.dt.dayofweek
    table["f_month"] = when.dt.month
    table["f_is_weekend"] = (when.dt.dayofweek >= 5).astype(int)
    holidays = USFederalHolidayCalendar().holidays(start=when.min(), end=when.max())
    table["f_is_holiday"] = table["date"].isin(holidays).astype(int)
    
    # Hour 23 and hour 0 are neighbours. Sine and cosine tell the models that.
    for name, value, period in [("hour", when.dt.hour, 24), ("dow", when.dt.dayofweek, 7),
                                ("doy", when.dt.dayofyear, 365.25)]:
        table[f"f_{name}_sin"] = np.sin(2 * np.pi * value / period)
        table[f"f_{name}_cos"] = np.cos(2 * np.pi * value / period)

    # Past passenger counts. shift(k) takes the value k rows = k hours earlier,
    # which is only correct because the grid has one row per hour and no gaps.
    lags = [lag for lag in (24, 48, 168, 336) if lag >= HORIZON_HOURS]
    for lag in lags:
        table[f"f_y_lag_{lag}"] = table["y"].shift(lag)
    weekly = [w * 168 for w in (1, 2, 3, 4) if w * 168 >= HORIZON_HOURS]
    table["f_y_same_hour_4w_mean"] = pd.concat([table["y"].shift(lag) for lag in weekly], axis=1).mean(axis=1)
    table["f_y_last_7d_mean"] = table["y"].rolling(168, min_periods=120).mean().shift(HORIZON_HOURS)

    if USE_FLIGHT_COUNT:
        flights = hourly["flights"].astype(float)
        table["f_flights"] = flights
        table["f_flights_day_total"] = flights.groupby(table["date"]).transform("sum")
        table["f_flights_lag_168"] = flights.shift(168)

        # Passengers per flight in earlier hours: the main predictors of the tree + copula
        # benchmark, given to every model so the comparison is fair. An hour with no
        # flight has no load, so it is left out of the averages.
        load = (table["y"] / flights).where(flights > 0)
        days_back = [d for d in range(1, 29) if 24 * d >= HORIZON_HOURS]
        weeks_back = [w for w in range(1, 5) if 168 * w >= HORIZON_HOURS]
        recent = load.rolling(168, min_periods=24).mean().shift(HORIZON_HOURS)
        table["f_load_same_hour_28d"] = (
            pd.concat([load.shift(24 * d) for d in days_back], axis=1).mean(axis=1).fillna(recent))
        table["f_load_same_hour_weekday_4w"] = (
            pd.concat([load.shift(168 * w) for w in weeks_back], axis=1).mean(axis=1)
            .fillna(table["f_load_same_hour_28d"]))
        table["f_flights_same_hour_28d"] = pd.concat([flights.shift(24 * d) for d in days_back], axis=1).mean(axis=1)

    # A row can be used if we know its target and all of its features.
    features = [c for c in table.columns if c.startswith("f_")]
    table["usable"] = table["day_has_data"] & table["y"].notna() & table[features].notna().all(axis=1)

    # Chronological split by date, never random: the test period is the future.
    dates = np.sort(table["date"].unique())
    first_test_date = dates[int(np.floor(len(dates) * (1 - TEST_SHARE)))]
    table["split"] = np.where(table["date"] < first_test_date, "train", "test")
    return table, features


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 5. Script's "main" definition: running the script with params.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def main():
    parser = argparse.ArgumentParser(description="EDA and feature table for one airport terminal.")
    parser.add_argument("--grid", default="data/processed/cbp_hourly_grid.csv")
    parser.add_argument("--airport", default="JFK")
    parser.add_argument("--terminal", default=None, help="Exact terminal name; default is the busiest")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--outputs", default="outputs")
    args = parser.parse_args()

    hourly, tag = load_terminal(args.grid, args.airport, args.terminal)
    folder = Path(args.outputs) / tag / "eda"
    folder.mkdir(parents=True, exist_ok=True)

    describe_data(hourly, folder)
    make_figures(hourly, folder, f", {hourly['airport'].iloc[0]} {hourly['terminal'].iloc[0]}")

    table, features = build_features(hourly)
    table_path = Path(args.processed) / f"model_table_{tag}.csv"
    table.to_csv(table_path, index=False, date_format="%Y-%m-%d %H:%M:%S")

    usable = table[table["usable"]]
    print("\nMODEL TABLE")
    print(f"  features ({len(features)}): {', '.join(f[2:] for f in features)}")
    for part in ("train", "test"):
        rows = usable[usable["split"] == part]
        print(f"  {part}: {rows['date'].min().date()} to {rows['date'].max().date()}, "
              f"{rows['date'].nunique()} days, {len(rows)} usable hours")
    print(f"  not usable (no data that day, or a feature is missing): {int((~table['usable']).sum())} hours")
    print(f"\nWrote {table_path} and the figures in {folder}")


if __name__ == "__main__":
    main()
"""
----------------------------------- Code End ------------------------------------
---------------------------------- Script End -----------------------------------
---------------------------------------------------------------------------------
"""
