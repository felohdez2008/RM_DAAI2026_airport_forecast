"""
---------------------------------------------------------------------------------
-- Script name: model_tournament.py
-- Description: Fit every forecasting model, score the forecasts, and turn them
--              into staffing decisions.
-- Step of the pipeline: 3
------------------------------------ Inputs -------------------------------------
-- Last step's (eda_features.py) output file from the processed folder:
-- model_table_<TAG>.csv
------------------------------------ Outputs ------------------------------------
-- In the outputs data folder:
--  outputs/<TAG>/tournament/
--      Tables and figures for reporting.
-- Note: <TAG> is the airport and terminal, e.g. JFK_terminal_4_iat
-------------------------------- Run Params -------------------------------------
-- table : the relative route of the model_table_<TAG>.csv file to run.
-- quick : uses small models and 2 folds. Used to validate the pipeline exec.
---------------------------------------------------------------------------------
---------------------------------- Comments -------------------------------------
-- FORECAST
--  For every hour of day D, a set of quantiles (5%, 10%, ... 95%) of the number
--  of passengers, made at midnight before D. A model is good if its quantiles
--  are close to what happened (pinball loss, CRPS) and honest about uncertainty
--  (calibration: the 90% interval should contain about 90% of outcomes).
-- HOURS USED
--  Only hours with at least one arriving flight (SCORE_ONLY_HOURS_WITH_ARRIVALS).
--  The benchmark needs the number of flights in the hour, so every model is
--  given it, and an hour with no flight is not a forecast worth scoring.
-- VALIDATION
--  Rolling origin on the training period: fit on everything before a 28-day
--  block, forecast the block, move forward. Then one final run: fit on the whole
--  training period, forecast the test period once. Nothing from the test period
--  is used to fit or tune anything.
---------------------------------------------------------------------------------
"""
import argparse
import json
import lightgbm          as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy             as np
import pandas            as pd
import statsmodels.api   as sm
import time
import warnings
from ngboost                            import NGBRegressor
from ngboost.distns                     import Normal
from pathlib                            import Path
from quantile_forest                    import RandomForestQuantileRegressor
from scipy                              import stats
from scipy.special                      import ndtr
from sklearn.tree                       import DecisionTreeRegressor, export_text
from statsmodels.tsa.statespace.sarimax import SARIMAX

matplotlib.use("Agg")

"""
---------------------------------------------------------------------------------
-- 1. Settings.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
SEED = 42
QUANTILES = np.round(np.arange(0.05, 0.96, 0.05), 2)
REPORT_QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]        # pinball loss shown for these
BENCHMARK = "tree_copula"                                
SCORE_ONLY_HOURS_WITH_ARRIVALS = True                    

COPULA_STRENGTHS = np.round(np.arange(0, 1.01, 0.05), 2) # values of rho that are tried
COPULA_DRAWS = 2000                                      # simulated outcomes per hour, as in the baseline
TREE_DEPTH_GRID = [3, 4, 6, 8, 10, 14]                   # tree depths that are tried (baseline grid)
TREE_LEAF_GRID = [25, 50, 100, 200, 400]                 # min samples per leaf that are tried (baseline grid)

CV_FOLDS = 5                 # rolling-origin folds inside the training period
CV_BLOCK_DAYS = 28           # length of each validation block
MIN_TRAIN_DAYS = 180         # a fold needs at least this much history
CONFORMAL_WINDOW_DAYS = 56   # conformal calibration looks at this many recent days
SARIMA_TRAIN_DAYS = 120      # SARIMA is fitted on the most recent days only (speed)
RUN_SARIMA = True

# Staffing: Booths needed = passengers / SERVICE_RATE.
# None means: estimate it from the training period (see estimate_service_rate).
# A fractile t is the right choice when one hour of a missing booth costs
# 1 / (1 - t) times one hour of an open booth, so 0.75 means "4 times".
SERVICE_RATE = None
STAFFING_FRACTILES = [0.50, 0.75, 0.90]

# Model sizes. Future work: hyperparameter tunning.
FULL = dict(tree_min_leaf=50, forest_trees=300, forest_min_leaf=10,
            lgbm_trees=400, lgbm_learning_rate=0.05, ngb_trees=500, ngb_learning_rate=0.04)
QUICK = dict(tree_min_leaf=50, forest_trees=40, forest_min_leaf=10,
             lgbm_trees=60, lgbm_learning_rate=0.1, ngb_trees=80, ngb_learning_rate=0.1)

COLOURS = {
    "lightgbm_conformal": "#2E7CD6",
    "lightgbm_quantile": "#ee7fac",
    "ngboost": "#6a4ce2",
    "quantile_forest": "#f2a600",
    "regression_tree": "#00b894",
    "sarima": "#f47230",
    "seasonal_naive": "#008a17",
    "tree_copula": "#697BBC"
    }

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "axes.axisbelow": True,
    "axes.edgecolor": GRID,
    "axes.grid": True, 
    "axes.labelcolor": MUTED, 
    "axes.spines.right": False,
    "axes.spines.top": False, 
    "axes.titlecolor": TEXT,
    "axes.titlelocation": "left",
    "axes.titlesize": 11, 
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


def tidy(quantiles):
    """
    Sorts each row so quantiles cannot cross, and does not allow negative passengers.
    """
    return np.clip(np.sort(quantiles, axis=1), 0, None)


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 2. Classes for models that learn from the feature columns.
-- With fit and predict functions. Results are one row per hour, one column per
-- quantile.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
class RegressionTree:
    """
    One single tree. The forecast for an hour is the set of quantiles of the
    training outcomes that ended up in the same leaf.
    """

    def __init__(self, settings):
        self.tree = DecisionTreeRegressor(min_samples_leaf=settings["tree_min_leaf"], random_state=SEED)

    def fit(self, X, y):
        self.tree.fit(X, y)
        leaf_of_row = self.tree.apply(X)
        self.leaf_quantiles = {leaf: np.quantile(y[leaf_of_row == leaf], QUANTILES)
                               for leaf in np.unique(leaf_of_row)}
        return self

    def predict(self, X):
        return tidy(np.vstack([self.leaf_quantiles[leaf] for leaf in self.tree.apply(X)]))


class TreeCopula:
    """
    The benchmark: a tree, then a copula. The tree is fitted on the log of the load
    (passengers per flight) with depth and leaf size chosen by validation, each
    leaf keeps a KDE-smoothed distribution of the log-loads, and the hourly total
    is simulated as the sum of the flights' loads tied together by a one-factor
    Gaussian copula with strength rho.
    
    In the copula, an hour with n flights is the sum of n loads. Each load is drawn
    from the leaf, and a Gaussian copula with one strength rho ties the n draws
    together: rho = 0 treats the flights as independent, rho = 1 gives every
    flight the same draw. rho is chosen on the training data only.

    CBP gives the hourly total and the number of flights, never one flight's
    passengers. The "load" is an hourly average, and an average varies less than
    a single flight does. rho has to make up for that as well, so the chosen rho
    comes out far above the true dependence between flights.
    rho is a setting for how wide the forecast is, not as a measurement of how
    alike flights are.
    """

    def __init__(self, settings):
        self.settings = settings

    @staticmethod
    def _fit_dist_tree(X, load, depth, leaf):
        """
        Decision tree on log(load); every leaf gets a KDE-smoothed PPF of the log-loads.
        """
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=SEED)
        ly = np.log(load)
        tree.fit(X, ly)
        leaves = tree.apply(X)
        u = np.linspace(0.0005, 0.9995, 2000)
        qf = {}
        for leaf_id in np.unique(leaves):
            v = ly[leaves == leaf_id]
            s = min(v.std(ddof=1), (np.quantile(v, .75) - np.quantile(v, .25)) / 1.349) or v.std(ddof=1) or 1e-3
            h = 0.9 * s * len(v) ** (-0.2)
            grid = np.linspace(v.min() - 4 * h, v.max() + 4 * h, 400)
            cdf = stats.norm.cdf((grid[:, None] - v[None, :]) / h).mean(1)
            qf[leaf_id] = np.interp(u, cdf, grid)
        return tree, u, qf

    @staticmethod
    def _ppf(model, X, U):
        """
        Load quantiles for every row, from the leaf PPFs (exp of the log-scale PPF).
        """
        tree, u, qf = model
        leaves = tree.apply(X)
        out = np.empty_like(U)
        for leaf_id in np.unique(leaves):
            m = leaves == leaf_id
            out[m] = np.interp(U[m], u, qf[leaf_id])
        return np.exp(out)

    def _simulate(self, model, X, flights, rho, seed=SEED):
        """
        Quantiles of the hourly total for every row, from COPULA_DRAWS simulated hours.
        """
        if len(X) == 0:
            return np.zeros((0, len(QUANTILES)))
        rng = np.random.default_rng(seed)                                        # same random numbers for every rho
        z0 = rng.standard_normal((len(X), COPULA_DRAWS), dtype=np.float32)       # one draw for the whole hour
        total = np.zeros((len(X), COPULA_DRAWS))
        for k in range(int(flights.max())):
            eps = rng.standard_normal((len(X), COPULA_DRAWS), dtype=np.float32)  # one draw per flight
            m = flights > k
            z = np.sqrt(rho) * z0[m] + np.sqrt(1 - rho) * eps[m]
            total[m] += self._ppf(model, X[m], ndtr(z))
        quantiles = np.quantile(total, QUANTILES, axis=1).T                      # no flight: all quantiles are 0
        return tidy(quantiles)

    def fit(self, X, y, flights):
        has_flights = flights > 0
        X, y, flights = X[has_flights], y[has_flights], flights[has_flights]
        load = y / flights
        n = len(y)
        idx = np.arange(n)
        folds = [(idx < n // 2, idx >= n // 2), (idx >= n // 2, idx < n // 2)]  # rows are in time order

        # Choose depth and leaf size on the load distribution, as in the baseline.
        best = None
        for depth in TREE_DEPTH_GRID:
            for leaf in TREE_LEAF_GRID:
                sc = []
                for a, b in folds:
                    model = self._fit_dist_tree(X[a], load[a], depth, leaf)
                    U = np.tile(REPORT_QUANTILES, (int(b.sum()), 1))
                    q = self._ppf(model, X[b], U)
                    gap = load[b][:, None] - q
                    sc.append(np.mean([np.maximum(t * gap[:, i], (t - 1) * gap[:, i]).mean()
                                       for i, t in enumerate(REPORT_QUANTILES)]))
                if best is None or np.mean(sc) < best[2]:
                    best = (depth, leaf, np.mean(sc))
        self.depth, self.leaf_size, _ = best

        # Choose rho inside the training data only, on the pinball loss of the hourly total.
        loss = np.zeros(len(COPULA_STRENGTHS))
        for a, b in folds:
            model = self._fit_dist_tree(X[a], load[a], self.depth, self.leaf_size)
            for k, rho in enumerate(COPULA_STRENGTHS):
                q = self._simulate(model, X[b], flights[b], rho)
                loss[k] += pinball_loss(y[b], q).mean() / len(folds)
        self.rho_curve = loss
        self.rho = float(COPULA_STRENGTHS[np.argmin(loss)])

        self.model = self._fit_dist_tree(X, load, self.depth, self.leaf_size)  # final tree: all training rows
        self.tree = self.model[0]
        return self

    def predict(self, X, flights):
        return self._simulate(self.model, X, flights, self.rho)


class QuantileForest:
    """
    Random forest that predicts quantiles directly.
    The forecast for an hour is the set of quantiles of the training outcomes
    that ended up in the same leaf across all trees.
    """
    
    def __init__(self, settings):
        self.forest = RandomForestQuantileRegressor(
            n_estimators=settings["forest_trees"], min_samples_leaf=settings["forest_min_leaf"],
            random_state=SEED, n_jobs=-1)

    def fit(self, X, y):
        self.forest.fit(X, y)
        return self

    def predict(self, X):
        return tidy(np.asarray(self.forest.predict(X, quantiles=[float(q) for q in QUANTILES])))


class LightGBMQuantile:
    """
    LightGBM with the quantile objective. The forecast for an hour is the set of
    quantiles of the training outcomes that ended up in the same leaf across all trees.
    """
    
    def __init__(self, settings):
        self.models = [lgb.LGBMRegressor(
            objective="quantile", alpha=float(q), n_estimators=settings["lgbm_trees"],
            learning_rate=settings["lgbm_learning_rate"], num_leaves=31, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
            for q in QUANTILES]

    def fit(self, X, y):
        for model in self.models:
            model.fit(X, y)
        return self

    def predict(self, X):
        return tidy(np.column_stack([model.predict(X) for model in self.models]))


class NGBoostNormal:
    """
    NGBoost with a Normal distribution. The forecast for an hour is the set of
    quantiles of the Normal distribution predicted by the model.
    """
    def __init__(self, settings):
        self.model = NGBRegressor(Dist=Normal, n_estimators=settings["ngb_trees"],
                                  learning_rate=settings["ngb_learning_rate"],
                                  random_state=SEED, verbose=False)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        params = self.model.pred_dist(X).params
        z = stats.norm.ppf(QUANTILES)
        return tidy(params["loc"][:, None] + params["scale"][:, None] * z[None, :])


FEATURE_MODELS = {"regression_tree": RegressionTree, "quantile_forest": QuantileForest,
                  "lightgbm_quantile": LightGBMQuantile, "ngboost": NGBoostNormal}


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 3. Models that work on the series itself.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def seasonal_naive(y_all, positions):
    """
    Quantiles of the same weekday and hour in the 8 weeks before the forecast day.
    """
    same_slot = np.full((len(positions), 8), np.nan)
    for week in range(1, 9):
        earlier = positions - 168 * week
        ok = earlier >= 0
        same_slot[ok, week - 1] = y_all[earlier[ok]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return tidy(np.nanquantile(same_slot, QUANTILES, axis=1).T)


def sarima(y_all, covariates, first, number_of_days):
    """
    SARIMA(1,0,1)(1,0,1) with a 24-hour season, fitted once, then rolled forward.

    Each midnight it forecasts the next 24 hours, then it is shown what happened
    that day (the parameters stay fixed) and forecasts the next day.
    """
    start_fit = max(0, first - SARIMA_TRAIN_DAYS * 24)
    z = stats.norm.ppf(QUANTILES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y_all[start_fit:first], exog=covariates[start_fit:first],
                        order=(1, 0, 1), seasonal_order=(1, 0, 1, 24), trend="c")
        result = model.fit(disp=False, maxiter=100)
        quantiles = np.empty((number_of_days * 24, len(QUANTILES)))
        for day in range(number_of_days):
            a, b = first + day * 24, first + (day + 1) * 24
            forecast = result.get_forecast(steps=24, exog=covariates[a:b])
            mean, spread = np.asarray(forecast.predicted_mean), np.asarray(forecast.se_mean)
            quantiles[day * 24:(day + 1) * 24] = mean[:, None] + spread[:, None] * z[None, :]
            result = result.extend(y_all[a:b], exog=covariates[a:b])
    return tidy(quantiles)


def rolling_conformal(quantiles, y, day, first_day):
    """
    Conformalized quantile regression with a rolling calibration window.

    For each forecast day we look at how far outcomes fell outside each 
    interval over the previous CONFORMAL_WINDOW_DAYS days, and
    widen or narrow that interval by the amount that would have given the right
    coverage. Only days before the forecast day are used. Because hourly data
    are not exchangeable, the usual coverage guarantee does not hold exactly.
    """
    adjusted = quantiles.copy()
    half = len(QUANTILES) // 2
    for target_day in np.unique(day[day >= first_day]):
        window = (day < target_day) & (day >= target_day - np.timedelta64(CONFORMAL_WINDOW_DAYS, "D"))
        today = day == target_day
        if window.sum() < 24 * 7:
            # too little history: leave as is
            continue                                            
        for k in range(half):
            low, high = k, len(QUANTILES) - 1 - k
            miss = np.maximum(quantiles[window, low] - y[window], y[window] - quantiles[window, high])
            wanted = QUANTILES[high] - QUANTILES[low]
            level = min(1.0, wanted * (1 + 1 / miss.size))
            correction = np.quantile(miss, level)
            adjusted[today, low] -= correction
            adjusted[today, high] += correction
    return tidy(adjusted)


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 4. Models run for one forecast period.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def run_models(data, fit_rows, first_day, last_day, settings, keep_models=False):
    """
    Fit on fit_rows, forecast every hour from first_day to last_day.

    Returns {model name: {"q": quantiles for the forecast period, "fit_s", "predict_s", "model"}}
    plus the row positions of the forecast period.
    """
    X, y, day, usable = data["X"], data["y"], data["day"], data["usable"]
    period = np.flatnonzero((day >= first_day) & (day <= last_day))
    assert len(period) % 24 == 0 and (np.diff(period) == 1).all(), "forecast period must be whole days"
    can_predict = usable[period]
    results = {}

    def empty():
        return np.full((len(period), len(QUANTILES)), np.nan)

    started = time.perf_counter()
    results["seasonal_naive"] = {"q": seasonal_naive(y, period), "fit_s": 0.0,
                                 "predict_s": time.perf_counter() - started}

    if RUN_SARIMA:
        started = time.perf_counter()
        q = sarima(y, data["covariates"], period[0], len(period) // 24)
        results["sarima"] = {"q": q, "fit_s": time.perf_counter() - started, "predict_s": 0.0}

    if data["flights"] is not None:
        started = time.perf_counter()
        flights = data["flights"]
        model = TreeCopula(settings).fit(X[fit_rows], y[fit_rows], flights[fit_rows])
        fitted = time.perf_counter()
        q = empty()
        q[can_predict] = model.predict(X[period][can_predict], flights[period][can_predict])
        results["tree_copula"] = {"q": q, "fit_s": fitted - started,
                                  "predict_s": time.perf_counter() - fitted, "model": model}

    for name, Model in FEATURE_MODELS.items():
        started = time.perf_counter()
        model = Model(settings).fit(X[fit_rows], y[fit_rows])
        fitted = time.perf_counter()
        q = empty()
        q[can_predict] = model.predict(X[period][can_predict])
        results[name] = {"q": q, "fit_s": fitted - started, "predict_s": time.perf_counter() - fitted}
        if keep_models:
            results[name]["model"] = model

    # Conformal version of LightGBM. It gives up the last weeks of the training
    # data: the model is fitted without them so that its errors on those weeks
    # are honest, and those errors start the calibration window.
    started = time.perf_counter()
    window_start = first_day - np.timedelta64(CONFORMAL_WINDOW_DAYS, "D")
    proper = fit_rows & (day < window_start)
    span = np.flatnonzero(usable & (day >= window_start) & (day <= last_day))
    model = LightGBMQuantile(settings).fit(X[proper], y[proper])
    fitted = time.perf_counter()
    adjusted = rolling_conformal(model.predict(X[span]), y[span], day[span], first_day)
    q = empty()
    in_period = day[span] >= first_day
    q[np.searchsorted(period, span[in_period])] = adjusted[in_period]
    results["lightgbm_conformal"] = {"q": q, "fit_s": fitted - started,
                                     "predict_s": time.perf_counter() - fitted}
    return results, period


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 5. Model scoring.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def pinball_loss(y, q):
    """
    Loss of every quantile forecast for every hour (rows = hours, columns = quantiles).
    Lower is better. Missing a quantile on its 'wrong' side is punished more.
    """
    gap = y[:, None] - q
    return np.maximum(QUANTILES * gap, (QUANTILES - 1) * gap)


def pit_values(y, q, rng):
    """
    Where did the outcome fall inside the forecast distribution, from 0 to 1?

    If the forecasts are honest these values are spread evenly between 0 and 1.
    When the outcome ties with several quantiles (common here: a quiet hour with
    0 passengers and several quantiles at 0) the value is drawn at random within
    the tied range, which is the standard treatment for count data.
    """
    levels = np.concatenate([[0.0], QUANTILES, [1.0]])
    below = (q < y[:, None]).sum(axis=1)
    at_or_below = (q <= y[:, None]).sum(axis=1)
    low, high = levels[below], levels[at_or_below + 1]
    return low + rng.uniform(size=len(y)) * (high - low)


def score(y, q):
    """
    All accuracy and calibration numbers for one model on one period.
    """
    loss = pinball_loss(y, q)
    median = q[:, list(QUANTILES).index(0.5)]
    pit = pit_values(y, q, np.random.default_rng(SEED))
    # CRPS is twice the pinball loss averaged over ALL quantile levels. We have 19
    # levels, so this is an approximation (within a few percent in our checks).
    # It is exactly 2 x pinball_mean, so both columns rank the models identically.
    numbers = {"crps_approx": 2 * loss.mean(),
               "pinball_mean": loss.mean(),
               "rmse_median": float(np.sqrt(np.mean((y - median) ** 2))),
               "mae_median": float(np.mean(np.abs(y - median)))}
    for level in REPORT_QUANTILES:
        numbers[f"pinball_{level:.2f}"] = loss[:, list(QUANTILES).index(level)].mean()
    numbers["coverage_50"] = float(np.mean((pit >= 0.25) & (pit <= 0.75)))
    numbers["coverage_90"] = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    numbers["width_90"] = float(np.mean(q[:, -1] - q[:, 0]))
    numbers["pit_ks"] = float(stats.kstest(pit, "uniform").statistic)
    return numbers, loss.mean(axis=1), pit


def compare_with_benchmark(hourly_loss, days, benchmark):
    """
    Is a model's loss different from the benchmark's by more than chance?

    We average the loss per day and test whether the daily difference is zero:
    a paired t-test, and a Diebold-Mariano test (the same idea, but allowing
    neighbouring days to be correlated, up to 7 days).
    """
    daily = pd.DataFrame(hourly_loss).groupby(days).mean()
    rows = []
    for name in daily.columns:
        if name == benchmark:
            continue
        difference = (daily[name] - daily[benchmark]).to_numpy()
        hac = sm.OLS(difference, np.ones(len(difference))).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
        rows.append({"model": name, "loss_minus_benchmark": difference.mean(),
                     "percent_vs_benchmark": 100 * difference.mean() / daily[benchmark].mean(),
                     "dm_statistic": float(hac.tvalues[0]), "dm_p_value": float(hac.pvalues[0]),
                     "t_test_p_value": float(stats.ttest_1samp(difference, 0).pvalue),
                     "days": len(difference)})
    return pd.DataFrame(rows)


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 6. Staffing calculations.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def estimate_service_rate(y, booths):
    """
    Passengers one booth handles per hour, from the busiest quarter of hours.

    In quiet hours booths sit partly idle, so passengers-per-booth there says
    little about capacity. This is an estimate, not an observed number.
    """
    known = (booths > 0) & ~np.isnan(booths) & ~np.isnan(y)
    busy = known & (y >= np.quantile(y[known], 0.75))
    return float(np.median(y[busy] / booths[busy]))


def staffing_costs(y, forecasts, booths_open, service_rate):
    """
    Average hourly cost of staffing by each model's quantile, and of the
    booths CBP actually opened.

    One open booth-hour costs 1. One booth-hour that was needed but not open
    costs 1 / (1 - fractile). Booths needed = passengers / service rate.
    """
    needed = y / service_rate
    rows = []
    for fractile in STAFFING_FRACTILES:
        shortage_cost = 1 / (1 - fractile)
        column = list(QUANTILES).index(fractile)
        plans = {name: np.ceil(q[:, column] / service_rate) for name, q in forecasts.items()}
        plans["booths_opened_actual"] = booths_open
        for name, booths in plans.items():
            short = np.maximum(needed - booths, 0)
            rows.append({"model": name, "fractile": fractile,
                         "cost_per_hour": float(np.mean(booths + shortage_cost * short)),
                         "booths_per_hour": float(np.mean(booths)),
                         "share_of_hours_short": float(np.mean(short > 0))})
    return pd.DataFrame(rows)


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 7. Feature importance.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def permutation_importance(model, X, y, features, repeats=5, max_rows=3000):
    """
    Shuffle one feature at a time and see how much the forecast loss grows.
    """
    rng = np.random.default_rng(SEED)
    if len(y) > max_rows:
        keep = np.sort(rng.choice(len(y), max_rows, replace=False))
        X, y = X[keep], y[keep]
    base = pinball_loss(y, model.predict(X)).mean()
    rows = []
    for j, feature in enumerate(features):
        increases = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            increases.append(pinball_loss(y, model.predict(shuffled)).mean() - base)
        rows.append({"feature": feature[2:], "loss_increase": np.mean(increases),
                     "percent_increase": 100 * np.mean(increases) / base})
    return pd.DataFrame(rows).sort_values("loss_increase", ascending=False)


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 8. Figures creation.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def plot_pit(pits, folder):
    names = list(pits)
    fig, axes = plt.subplots(2, int(np.ceil(len(names) / 2)), figsize=(11, 4.8), sharey=True)
    for ax, name in zip(axes.ravel(), names):
        ax.hist(pits[name], bins=10, range=(0, 1), color=COLOURS[name], edgecolor="white",
                weights=np.full(len(pits[name]), 1 / len(pits[name])))
        ax.axhline(0.1, color=TEXT, linewidth=1)
        ax.set_title(name); ax.set_xticks([0, 0.5, 1]); ax.grid(axis="x", visible=False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.supxlabel("Where the outcome fell in the forecast distribution (0 = far below, 1 = far above)",
                  color=MUTED, fontsize=10)
    fig.supylabel("Share of hours", color=MUTED, fontsize=10)
    fig.suptitle("PIT histograms, test period. Honest forecasts are flat at the black line.",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(folder / "pit_histograms.png"); plt.close(fig)


def plot_week(when, y, forecasts, names, folder):
    # The last 7 days of the test period: what happened against the median and the 90% interval.
    last = slice(len(y) - 168, len(y))
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.9 * len(names)), sharex=True, sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        q = forecasts[name][last]
        ax.fill_between(when[last], q[:, 0], q[:, -1], color=COLOURS[name], alpha=0.22, linewidth=0,
                        label="90% interval")
        ax.plot(when[last], q[:, list(QUANTILES).index(0.5)], color=COLOURS[name], linewidth=2, label="Median forecast")
        ax.plot(when[last], y[last], color=TEXT, linewidth=1.2, label="Actual")
        ax.set_title(name)
        ax.set_ylabel("Passengers per hour")
        ax.legend(loc="upper left", ncols=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "forecast_last_week.png"); plt.close(fig)


def plot_copula_strength(model, folder):
    best = int(np.argmin(model.rho_curve))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(COPULA_STRENGTHS, model.rho_curve, color=COLOURS["tree_copula"], linewidth=2)
    ax.plot(COPULA_STRENGTHS[best], model.rho_curve[best], "o", color=COLOURS["tree_copula"], markersize=8)
    ax.annotate(f"Chosen: {COPULA_STRENGTHS[best]:.2f}", (COPULA_STRENGTHS[best], model.rho_curve[best]),
                textcoords="offset points", xytext=(0, 10), ha="center", color=TEXT, fontweight="bold")
    ax.set_title("Forecast loss for each copula strength (training period only)")
    ax.set_xlabel("Copula strength rho (0 = flights independent, 1 = flights move together)")
    ax.set_ylabel("Validation pinball loss")
    fig.savefig(folder / "copula_strength.png"); plt.close(fig)


def plot_importance(importance, name, folder):
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(top["feature"], top["percent_increase"], color=COLOURS[name], height=0.65)
    ax.set_title(f"Feature importance for {name} (training period only)")
    ax.set_xlabel("Increase in forecast loss when the feature is shuffled (%)")
    ax.grid(axis="y", visible=False)
    fig.savefig(folder / "feature_importance.png"); plt.close(fig)


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 9. General functions for preparing the data for the model and evaluation.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def load_table(path):
    """
    Load the table from eda_features.py and return a dict of arrays for the model.
    """
    table = pd.read_csv(path, parse_dates=["datetime", "date"]).sort_values("datetime").reset_index(drop=True)
    features = [c for c in table.columns if c.startswith("f_")]
    covariates = pd.get_dummies(table["f_dow"], prefix="dow", drop_first=True).astype(float)
    covariates["holiday"] = table["f_is_holiday"]
    if "f_flights" in table:
        covariates["flights"] = table["f_flights"].fillna(0)
    data = {"X": table[features].to_numpy(float), "y": table["y"].to_numpy(float),
            "day": table["date"].to_numpy("datetime64[D]"), "usable": table["usable"].to_numpy(bool),
            "covariates": covariates.to_numpy(float), "booths": table["booths"].to_numpy(float),
            "when": table["datetime"].to_numpy(), "is_train": (table["split"] == "train").to_numpy(),
            "reported": table["reported_by_cbp"].to_numpy(bool),
            "flights": table["f_flights"].fillna(0).to_numpy(float) if "f_flights" in table else None}
    return data, features


def evaluate(data, results, period):
    """
    Score every model on the hours of the period that all models could forecast.
    """
    y = data["y"][period]
    common = data["usable"][period] & np.all([np.isfinite(r["q"]).all(axis=1) for r in results.values()], axis=0)
    if SCORE_ONLY_HOURS_WITH_ARRIVALS:
        common &= data["reported"][period]
    rows, losses, pits = [], {}, {}
    for name, result in results.items():
        numbers, losses[name], pits[name] = score(y[common], result["q"][common])
        rows.append({"model": name, **numbers, "fit_seconds": result["fit_s"],
                     "predict_seconds": result["predict_s"], "hours_scored": int(common.sum())})
    return pd.DataFrame(rows), losses, pits, common


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 10. Script's "main" definition: running the script with params.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def main():
    parser = argparse.ArgumentParser(description="Probabilistic forecasting tournament.")
    parser.add_argument("--table", required=True, help="model_table_<TAG>.csv from eda_features.py")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--quick", action="store_true", help="small models, 2 folds: a test run")
    parser.add_argument("--skip-cv", action="store_true", help="only the final train/test run")
    args = parser.parse_args()

    settings = QUICK if args.quick else FULL
    folds = 2 if args.quick else CV_FOLDS
    tag = Path(args.table).stem.replace("model_table_", "")
    folder = Path(args.outputs) / tag / ("tournament_quick" if args.quick else "tournament")
    folder.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    data, features = load_table(args.table)
    day, usable, is_train = data["day"], data["usable"], data["is_train"]
    train_days, test_days = np.unique(day[is_train]), np.unique(day[~is_train])
    print(f"{tag}: train {train_days[0]} to {train_days[-1]}, test {test_days[0]} to {test_days[-1]}, "
          f"{len(features)} features")

    # Rolling-origin validation inside the training period
    if not args.skip_cv:
        fold_tables = []
        for fold in range(folds):
            stop = len(train_days) - (folds - 1 - fold) * CV_BLOCK_DAYS
            start = stop - CV_BLOCK_DAYS
            if start < MIN_TRAIN_DAYS:
                print(f"  WARNING: Fold {fold + 1}: skipped, fewer than {MIN_TRAIN_DAYS} days of history.")
                continue
            first, last = train_days[start], train_days[stop - 1]
            results, period = run_models(data, usable & (day < first), first, last, settings)
            table, _, _, _ = evaluate(data, results, period)
            fold_tables.append(table.assign(fold=fold + 1, first_day=str(first), last_day=str(last)))
            print(f"  INFO: Fold {fold + 1}: validated on {first} to {last}")
        if fold_tables:
            all_folds = pd.concat(fold_tables, ignore_index=True)
            all_folds.to_csv(folder / "cv_folds.csv", index=False)
            cv = (all_folds.drop(columns=["fold", "first_day", "last_day"]).groupby("model").mean()
                  .sort_values("crps_approx").reset_index())
            cv.to_csv(folder / "cv_leaderboard.csv", index=False)
            print("\nROLLING-ORIGIN VALIDATION (average over folds)")
            print(cv[["model", "crps_approx", "rmse_median", "coverage_50", "coverage_90"]].round(3).to_string(index=False))

    # Final run: fit on the training period, forecast the test period once
    results, period = run_models(data, usable & is_train, test_days[0], test_days[-1], settings, keep_models=True)
    leaderboard, losses, pits, common = evaluate(data, results, period)
    leaderboard = leaderboard.sort_values("crps_approx").reset_index(drop=True)
    leaderboard.to_csv(folder / "leaderboard_test.csv", index=False)

    scored = period[common]
    benchmark = BENCHMARK if BENCHMARK in results else "regression_tree"
    if benchmark != BENCHMARK:
        print(f"  {BENCHMARK} needs the flight count (USE_FLIGHT_COUNT in eda_features.py). "
              f"Using {benchmark} as the benchmark instead.")
    significance = compare_with_benchmark(losses, day[scored], benchmark)
    significance.to_csv(folder / "significance_vs_benchmark.csv", index=False)

    # Staffing: only hours where we know how many booths CBP opened
    train_rows = usable & is_train
    service_rate = SERVICE_RATE or estimate_service_rate(data["y"][train_rows], data["booths"][train_rows])
    with_booths = common & ~np.isnan(data["booths"][period])
    staffing = staffing_costs(data["y"][period][with_booths],
                              {name: r["q"][with_booths] for name, r in results.items()},
                              data["booths"][period][with_booths], service_rate)
    staffing.to_csv(folder / "staffing_costs.csv", index=False)
    staffing_wide = staffing.pivot(index="model", columns="fractile", values="cost_per_hour")

    # All test forecasts, so every table and figure can be rebuilt
    forecasts = []
    for name, result in results.items():
        frame = pd.DataFrame(result["q"][common], columns=[f"q{int(round(q * 100)):02d}" for q in QUANTILES])
        frame.insert(0, "actual", data["y"][scored]); frame.insert(0, "datetime", data["when"][scored])
        frame.insert(0, "model", name)
        forecasts.append(frame)
    pd.concat(forecasts, ignore_index=True).to_csv(folder / "test_forecasts.csv", index=False)

    # Interpretation: best model that uses the features, and the benchmark tree's segments
    feature_based = leaderboard[leaderboard["model"].isin(FEATURE_MODELS)]["model"].tolist()
    best = feature_based[0]
    importance = permutation_importance(results[best]["model"], data["X"][scored], data["y"][scored], features)
    importance.to_csv(folder / "feature_importance.csv", index=False)
    tree = results["regression_tree"]["model"].tree
    (folder / "tree_segments.txt").write_text(
        f"Benchmark regression tree: {tree.get_n_leaves()} leaves, depth {tree.get_depth()}.\n"
        f"Top of the tree (first 3 splits):\n\n"
        + export_text(tree, feature_names=[f[2:] for f in features], max_depth=3), encoding="utf-8")

    plot_pit(pits, folder)
    plot_week(data["when"][scored], data["y"][scored],
              {name: r["q"][common] for name, r in results.items()},
              [benchmark] + [m for m in [leaderboard["model"].iloc[0]] if m != benchmark], folder)
    plot_importance(importance, best, folder)
    copula = results["tree_copula"]["model"] if "tree_copula" in results else None
    if copula is not None:
        pd.DataFrame({"rho": COPULA_STRENGTHS, "validation_pinball_loss": copula.rho_curve}).to_csv(
            folder / "copula_strength.csv", index=False)
        plot_copula_strength(copula, folder)

    (folder / "run_info.json").write_text(json.dumps({
        "table": str(args.table), "quick_run": args.quick, "seed": SEED, "settings": settings,
        "quantiles": [float(q) for q in QUANTILES], "benchmark": benchmark,
        "copula_strength_rho": copula.rho if copula is not None else None,
        "copula_tree_leaves": int(copula.tree.get_n_leaves()) if copula is not None else None,
        "scored_only_hours_with_arrivals": SCORE_ONLY_HOURS_WITH_ARRIVALS,
        "service_rate_passengers_per_booth_hour": service_rate,
        "test_period": [str(test_days[0]), str(test_days[-1])], "hours_scored": int(common.sum()),
        "features": [f[2:] for f in features],
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__,
                     "statsmodels": sm.__version__}}, indent=2), encoding="utf-8")

    print("\nTEST PERIOD LEADERBOARD (lower is better, except coverage: 0.50 and 0.90 are the targets)")
    print(leaderboard[["model", "crps_approx", "rmse_median", "pinball_0.05", "pinball_0.50", "pinball_0.95",
                       "coverage_50", "coverage_90", "width_90", "fit_seconds"]].round(3).to_string(index=False))
    if copula is not None:
        print(f"\nBENCHMARK tree_copula: copula strength rho = {copula.rho:.2f}, "
              f"{copula.tree.get_n_leaves()} tree segments")
    print(f"\nCOMPARED WITH {benchmark} (negative = lower loss than the benchmark)")
    print(significance.round(4).to_string(index=False))
    print(f"\nSTAFFING COST PER HOUR (service rate {service_rate:.1f} passengers per booth-hour)")
    print(staffing_wide.round(2).to_string())
    print(f"\nMOST IMPORTANT FEATURES FOR {best}")
    print(importance.head(8).round(3).to_string(index=False))
    if args.quick:
        print("\nThis was a --quick run for checking the code, not actual results.")
    print(f"\nWrote everything to {folder}")


if __name__ == "__main__":
    main()

"""
----------------------------------- Code End ------------------------------------
---------------------------------- Script End -----------------------------------
---------------------------------------------------------------------------------
"""
