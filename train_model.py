"""Train, compare and evaluate the consumption models, then save the best one.

Evaluation design
* Select the algorithm on a validation period (Jul-Dec 2025).
* Report on 2026, which no model saw during selection.
* "Forecast" scores replace 2026 weather and load shedding with typical values
  from 2024-25, i.e. what would actually be known in advance.
* Also test on households the model never saw ("new household").
* Anomaly thresholds are tuned on validation, scored on 2026.

Run:  python train_model.py
"""
import json
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis import (BREAKDOWN, anomaly_scores, climatology, flag_anomalies,
                          household_calibration, typical_load_shedding)
from src.features import MONOTONIC, WEATHER_COLUMNS, build_features

ROOT = Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data", ROOT / "models"
VAL_START, TEST_START = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-01-01")
SEED = 42


def boosting(loss="squared_error", **kw):
    params = dict(loss=loss, learning_rate=0.06, max_iter=500, max_leaf_nodes=63,
                  min_samples_leaf=80, l2_regularization=1.0, monotonic_cst=MONOTONIC,
                  early_stopping=False, random_state=SEED)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


CANDIDATES = {
    "Ridge regression": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random forest": lambda: RandomForestRegressor(
        n_estimators=80, min_samples_leaf=5, max_features=0.5, max_samples=0.35,
        n_jobs=-1, random_state=SEED),
    "Gradient boosting (squared error)": lambda: boosting("squared_error"),
    "Gradient boosting (Poisson)": lambda: boosting("poisson"),
}


def metrics(df: pd.DataFrame, pred: np.ndarray) -> dict:
    y = df["units_kwh"].to_numpy()
    month = df["date"].dt.to_period("M")
    mm = pd.DataFrame({"h": df["household_id"], "m": month, "y": y, "p": pred}).groupby(["h", "m"]).sum()
    ape = (mm.y - mm.p).abs() / mm.y
    return {
        "MAE (kWh/day)": round(float(mean_absolute_error(y, pred)), 3),
        "RMSE (kWh/day)": round(float(np.sqrt(mean_squared_error(y, pred))), 3),
        "R2": round(float(r2_score(y, pred)), 3),
        "WAPE %": round(float(np.abs(y - pred).sum() / y.sum() * 100), 2),
        "Monthly MAE (units)": round(float((mm.y - mm.p).abs().mean()), 1),
        "Monthly median error %": round(float(ape.median() * 100), 1),
    }


def month_ratio_range(df, pred) -> list:
    """10th-90th percentile of actual/predicted monthly units (for forecast ranges)."""
    mm = pd.DataFrame({"h": df["household_id"], "m": df["date"].dt.to_period("M"),
                       "y": df["units_kwh"], "p": pred}).groupby(["h", "m"]).sum()
    q = (mm.y / mm.p).quantile([0.1, 0.9])
    return [round(float(q.iloc[0]), 3), round(float(q.iloc[1]), 3)]


def with_typical_conditions(rows: pd.DataFrame, clim: pd.DataFrame, shed: dict) -> pd.DataFrame:
    """Swap actual weather and outages for the typical values known in advance."""
    out = rows.copy()
    out[WEATHER_COLUMNS] = clim.loc[out["date"].dt.dayofyear, WEATHER_COLUMNS].to_numpy()
    out["load_shedding_hours"] = [shed.get((f, m), 0.0)
                                  for f, m in zip(out["feeder_category"], out["date"].dt.month)]
    return out


def anomaly_report(df, expected, sigma, thresholds) -> dict:
    flags = flag_anomalies(anomaly_scores(df, expected, sigma), thresholds)
    pred, truth = flags != "", df["is_anomaly"].to_numpy() == 1
    tp = int((pred & truth).sum())
    precision = tp / max(pred.sum(), 1)
    recall = tp / max(truth.sum(), 1)
    # episode level: was each injected fault noticed at least once?
    starts = truth & ~(df.groupby("household_id")["is_anomaly"].shift(fill_value=0).to_numpy() == 1)
    episode_id = pd.Series(np.where(truth, np.cumsum(starts), 0), index=df.index)
    caught = pd.Series(pred, index=df.index)[truth].groupby(episode_id[truth]).any()
    by_type = pd.Series(pred, index=df.index)[truth].groupby(df.loc[truth, "anomaly_type"]).mean()
    return {
        "precision": round(float(precision), 3), "recall": round(float(recall), 3),
        "f1": round(float(2 * precision * recall / max(precision + recall, 1e-9)), 3),
        "episodes": int(len(caught)), "episodes_detected": int(caught.sum()),
        "recall_by_type": {k: round(float(v), 3) for k, v in by_type.items()},
    }


def tune_thresholds(df, expected, sigma) -> dict:
    z = anomaly_scores(df, expected, sigma)
    truth = df["is_anomaly"].to_numpy() == 1
    best, best_f1 = {"high": 3.0, "low": 3.0}, -1.0
    grid = np.arange(2.0, 6.01, 0.25)
    for high in grid:
        for low in grid:
            pred = flag_anomalies(z, {"high": high, "low": low}) != ""
            tp = (pred & truth).sum()
            f1 = 2 * tp / max(pred.sum() + truth.sum(), 1)
            if f1 > best_f1:
                best, best_f1 = {"high": float(high), "low": float(low)}, f1
    return best


def main() -> dict:
    t0 = time.time()
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA / "electricity_consumption.csv", parse_dates=["date"])
    df = df.sort_values(["household_id", "date"]).reset_index(drop=True)
    X = build_features(df)
    y = df["units_kwh"]
    features = list(X.columns)

    train = df["date"] < VAL_START
    val = (df["date"] >= VAL_START) & (df["date"] < TEST_START)
    past = df["date"] < TEST_START
    test = ~past
    print(f"Rows: train {train.sum():,} | validation {val.sum():,} | test {test.sum():,}")

    # ---- 1. model selection on validation
    month_avg = df[train].groupby(df["date"].dt.month)["units_kwh"].mean()
    validation = {"Baseline (month average)": metrics(df[val], df.loc[val, "date"].dt.month.map(month_avg).to_numpy())}
    for name, make in CANDIDATES.items():
        start = time.time()
        model = make().fit(X[train], y[train])
        validation[name] = metrics(df[val], np.clip(model.predict(X[val]), 0.2, None))
        print(f"  [val] {name:36s} MAE {validation[name]['MAE (kWh/day)']:.3f}  ({time.time() - start:.0f}s)")
    best_name = min(CANDIDATES, key=lambda n: validation[n]["MAE (kWh/day)"])
    print(f"Selected on validation: {best_name}")

    # ---- anomaly thresholds (validation)
    model = CANDIDATES[best_name]().fit(X[train], y[train])
    pred_train = model.predict(X[train])
    factor, sigma = household_calibration(df[train], pred_train)
    expected_val = model.predict(X[val]) * df.loc[val, "household_id"].map(factor)
    thresholds = tune_thresholds(df[val], expected_val.to_numpy(), sigma)
    print(f"Anomaly thresholds (z): {thresholds}")

    # ---- 2. test on 2026 (all candidates, for the comparison table)
    month_avg = df[past].groupby(df["date"].dt.month)["units_kwh"].mean()
    testing = {"Baseline (month average)": metrics(df[test], df.loc[test, "date"].dt.month.map(month_avg).to_numpy())}
    last_year = df.assign(m=df["date"].dt.month)[df["date"].dt.year == 2025].groupby(
        ["household_id", "m"])["units_kwh"].mean()
    naive = df[test].assign(m=df["date"].dt.month).join(last_year.rename("p"), on=["household_id", "m"])["p"]
    testing["Naive (same month last year)"] = metrics(df[test], naive.to_numpy())

    fitted = None
    for name, make in CANDIDATES.items():
        m = make().fit(X[past], y[past])
        testing[name] = metrics(df[test], np.clip(m.predict(X[test]), 0.2, None))
        print(f"  [test] {name:35s} MAE {testing[name]['MAE (kWh/day)']:.3f}")
        if name == best_name:
            fitted = m

    pred_past = fitted.predict(X[past])
    pred_test = np.clip(fitted.predict(X[test]), 0.2, None)
    factor, sigma = household_calibration(df[past], pred_past)
    personal_test = pred_test * df.loc[test, "household_id"].map(factor).to_numpy()
    testing[f"{best_name} + household history"] = metrics(df[test], personal_test)
    clim, shed = climatology(df[past]), typical_load_shedding(df[past])
    ahead = build_features(with_typical_conditions(df[test], clim, shed))
    forecast_test = np.clip(fitted.predict(ahead), 0.2, None) * df.loc[test, "household_id"].map(factor).to_numpy()
    testing["Forecast: typical weather + history"] = metrics(df[test], forecast_test)
    anomaly = anomaly_report(df[test], personal_test, sigma, thresholds)
    print(f"Anomaly detection 2026: precision {anomaly['precision']:.2f}, recall {anomaly['recall']:.2f}, "
          f"episodes {anomaly['episodes_detected']}/{anomaly['episodes']}")

    # ---- 3. brand-new households
    rng = np.random.default_rng(SEED)
    ids = np.sort(df["household_id"].unique())
    held = set(rng.choice(ids, size=len(ids) // 5, replace=False))
    seen = ~df["household_id"].isin(held)
    m_new = CANDIDATES[best_name]().fit(X[past & seen], y[past & seen])
    hist = past & ~seen & (df["date"] >= "2025-01-01")
    fut = test & ~seen
    pred_new = np.clip(m_new.predict(X[fut]), 0.2, None)
    new_factor, _ = household_calibration(df[hist], m_new.predict(X[hist]))
    new_personal = pred_new * df.loc[fut, "household_id"].map(new_factor).to_numpy()
    forecast_new = np.clip(m_new.predict(build_features(with_typical_conditions(df[fut], clim, shed))), 0.2, None)
    new_households = {
        "Profile only (never seen)": metrics(df[fut], pred_new),
        "Profile + 12 months of history": metrics(df[fut], new_personal),
        "Forecast: typical weather, profile only": metrics(df[fut], forecast_new),
    }
    for k, v in new_households.items():
        print(f"  [new household] {k:32s} monthly median error {v['Monthly median error %']}%")

    ranges = {"profile": month_ratio_range(df[fut], forecast_new),
              "history": month_ratio_range(df[test], forecast_test)}

    # ---- explainability
    sample = df[test].sample(4000, random_state=SEED).index
    imp = permutation_importance(fitted, X.loc[sample], y.loc[sample], n_repeats=4,
                                 random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=1)
    pd.DataFrame({"feature": features, "importance_kwh": imp.importances_mean.round(4)}).sort_values(
        "importance_kwh", ascending=False).to_csv(MODELS / "feature_importance.csv", index=False)

    test_out = df.loc[test, ["date", "household_id", "units_kwh", "is_anomaly", "anomaly_type"]].copy()
    test_out["predicted"] = pred_test.round(3)
    test_out["predicted_with_history"] = personal_test.round(3)
    test_out.to_csv(MODELS / "test_predictions.csv", index=False, date_format="%Y-%m-%d")

    # ---- 4. final models on all data
    print("Fitting final models on all data ...")
    final = CANDIDATES[best_name]().fit(X, y)
    breakdown = {}
    for col in BREAKDOWN:
        breakdown[col] = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=80,
            monotonic_cst=MONOTONIC, early_stopping=False, random_state=SEED).fit(X, df[col])
    recent = df["date"] > df["date"].max() - pd.DateOffset(months=12)
    factor, _ = household_calibration(df[recent], final.predict(X[recent]))
    _, sigma = household_calibration(df, final.predict(X))

    report = {
        "trained_on": str(date.today()), "model": best_name, "rows": int(len(df)),
        "households": int(df["household_id"].nunique()),
        "data_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "validation_2025H2": validation, "test_2026": testing,
        "new_households_2026": new_households, "anomaly_2026": anomaly,
        "anomaly_thresholds": thresholds, "monthly_range": ranges,
    }
    bundle = {
        "model": final, "model_name": best_name, "features": features,
        "breakdown_models": breakdown, "factors": factor, "sigmas": sigma,
        "thresholds": thresholds, "monthly_range": ranges,
        "climatology": climatology(df), "load_shedding": typical_load_shedding(df),
        "sklearn_version": sklearn.__version__, "data_end": df["date"].max(),
    }
    joblib.dump(bundle, MODELS / "model_bundle.joblib", compress=3)
    (MODELS / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Done in {time.time() - t0:.0f}s. Saved models/model_bundle.joblib and models/metrics.json")
    return bundle


if __name__ == "__main__":
    main()
