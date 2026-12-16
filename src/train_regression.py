"""Step 4a - Regression: predict the rating a user will give an attraction.

Split by USER (no user in both sets). Target statistics are fitted on the training fold only.
Outputs: models/regressor.joblib, reports/regression_results.csv, figures 10-11
"""
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from config import MODELS, REPORTS, FIGS, RANDOM_STATE
from ml_utils import load_master, group_split, FeatureBuilder

sns.set_theme(style="whitegrid")


def evaluate(pipe, Xtr, ytr, Xte, yte):
    t = time.time(); pipe.fit(Xtr, ytr); fit_s = time.time() - t
    p = np.clip(pipe.predict(Xte), 1, 5)
    mse = mean_squared_error(yte, p)
    return dict(R2=r2_score(yte, p), MSE=mse, RMSE=np.sqrt(mse), MAE=mean_absolute_error(yte, p),
                within_half_pt=float((np.abs(p - yte) <= 0.5).mean()), fit_seconds=fit_s), p


def main():
    df = load_master()
    train, test = group_split(df)
    ytr, yte = train.Rating.values, test.Rating.values
    print(f"train {len(train):,} rows / {train.UserId.nunique():,} users | test {len(test):,} rows / {test.UserId.nunique():,} users")

    models = {
        "Baseline (global mean)": (DummyRegressor(strategy="mean"), True),
        "Ridge Regression": (Ridge(alpha=10), True),
        "Random Forest": (RandomForestRegressor(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RANDOM_STATE), False),
        "HistGradientBoosting": (HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=RANDOM_STATE), False),
        "XGBoost": (XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, reg_lambda=5, n_jobs=-1, random_state=RANDOM_STATE), False),
        "LightGBM": (LGBMRegressor(n_estimators=400, num_leaves=15, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=50, reg_lambda=5, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1), False),
    }
    rows, preds, fitted = [], {}, {}
    for name, (est, onehot) in models.items():
        pipe = Pipeline([("fe", FeatureBuilder("Rating", scale=onehot, onehot=onehot)), ("model", est)])
        res, p = evaluate(pipe, train, ytr, test, yte)
        rows.append({"Model": name, **res}); preds[name] = p; fitted[name] = pipe
        print(f"{name:26s} R2={res['R2']:.4f} RMSE={res['RMSE']:.4f} MAE={res['MAE']:.4f}")
    res = pd.DataFrame(rows).round(4)
    res.to_csv(REPORTS / "regression_results.csv", index=False)

    best = res.iloc[1:].sort_values("RMSE").iloc[0].Model
    print("best:", best)
    # refit best on ALL data for deployment (evaluation numbers above come from the held-out users)
    final = Pipeline([("fe", FeatureBuilder("Rating", scale=models[best][1], onehot=models[best][1])),
                      ("model", models[best][0].__class__(**models[best][0].get_params()))]).fit(df, df.Rating.values)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(final, MODELS / "regressor.joblib")

    # ---- diagnostic figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    r = res.set_index("Model")
    ax[0].barh(r.index, r.RMSE, color=["#999"] + ["#440154"] * (len(r) - 1)); ax[0].invert_yaxis()
    ax[0].set(title="Test RMSE (lower is better)", xlabel="RMSE"); ax[0].set_xlim(r.RMSE.min() * 0.95, r.RMSE.max() * 1.02)
    ax[1].barh(r.index, r.R2, color=["#999"] + ["#21908d"] * (len(r) - 1)); ax[1].invert_yaxis()
    ax[1].set(title="Test R-squared (higher is better)", xlabel="R2")
    p = preds[best]
    ax[2].hist2d(yte + np.random.RandomState(0).uniform(-.15, .15, len(yte)), p, bins=[20, 30], cmap="viridis")
    ax[2].set(title=f"{best}: actual vs predicted", xlabel="Actual rating (jittered)", ylabel="Predicted")
    plt.tight_layout(); plt.savefig(FIGS / "10_regression_comparison.png", bbox_inches="tight"); plt.close()

    # permutation importance on held-out users, grouped by original column
    pipe = fitted[best]
    base = mean_squared_error(yte, np.clip(pipe.predict(test), 1, 5))
    cols = ["Continent", "Region", "CountryGrp", "AttractionType", "Destination", "Season",
            "VisitModeName", "VisitYear", "VisitMonth", "AttractionId"]
    rng = np.random.RandomState(0); imp = {}
    for c in cols:
        d = []
        for _ in range(3):
            t2 = test.copy(); t2[c] = rng.permutation(t2[c].values)
            d.append(mean_squared_error(yte, np.clip(pipe.predict(t2), 1, 5)) - base)
        imp[c] = np.mean(d)
    imp = pd.Series(imp).sort_values()
    plt.figure(figsize=(7, 4.5)); imp.plot.barh(color="#440154"); plt.title(f"{best}: permutation importance (MSE increase)")
    plt.xlabel("Increase in test MSE when feature is shuffled"); plt.tight_layout()
    plt.savefig(FIGS / "11_regression_importance.png", bbox_inches="tight"); plt.close()
    json.dump({"best_model": best, "importance": imp.round(5).to_dict(),
               "n_train": len(train), "n_test": len(test)}, open(REPORTS / "regression_meta.json", "w"), indent=1)
    print(res.to_string(index=False)); print(imp.round(5).to_dict())


if __name__ == "__main__":
    main()
