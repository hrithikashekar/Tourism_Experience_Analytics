"""Step 4b - Classification: predict the VisitMode (Business / Couples / Family / Friends / Solo).

Split by USER. Class imbalance (Business = 1.2%) handled with balanced class weights.
Outputs: models/classifier.joblib, reports/classification_results.csv, figures 12-14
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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix,
                             classification_report, log_loss)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from config import MODELS, REPORTS, FIGS, RANDOM_STATE
from ml_utils import load_master, group_split, FeatureBuilder

sns.set_theme(style="whitegrid")


class Encoded:
    """Pipeline wrapper so tree models that need integer labels still return string class names."""
    pass


def main():
    df = load_master()
    train, test = group_split(df)
    le = LabelEncoder().fit(df.VisitModeName)
    ytr, yte = le.transform(train.VisitModeName), le.transform(test.VisitModeName)
    classes = list(le.classes_)
    sw = compute_sample_weight("balanced", ytr)

    cands = {
        "Baseline (majority class)": (DummyClassifier(strategy="most_frequent"), True, False),
        "Logistic Regression (balanced)": (LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"), True, False),
        "Random Forest (balanced)": (RandomForestClassifier(n_estimators=300, min_samples_leaf=15, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE), False, False),
        "XGBoost (weighted)": (XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=10, reg_lambda=5, n_jobs=-1, random_state=RANDOM_STATE, eval_metric="mlogloss"), False, True),
        "LightGBM (weighted)": (LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=30, reg_lambda=5, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1), False, True),
        "LightGBM (unweighted)": (LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=30, reg_lambda=5, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1), False, False),
    }
    rows, fitted, preds = [], {}, {}
    for name, (est, onehot, weighted) in cands.items():
        fe = FeatureBuilder("VisitMode", scale=onehot, onehot=onehot)
        t = time.time()
        Xtr = fe.fit(train, train.VisitModeName.values).transform(train)
        Xte = fe.transform(test)
        kw = {"sample_weight": sw} if weighted else {}
        est.fit(Xtr, ytr, **kw)
        fit_s = time.time() - t
        p = est.predict(Xte); proba = est.predict_proba(Xte) if hasattr(est, "predict_proba") else None
        pr, rc, f1, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
        rows.append(dict(Model=name, Accuracy=accuracy_score(yte, p), Precision_macro=pr, Recall_macro=rc, F1_macro=f1,
                         F1_weighted=f1_score(yte, p, average="weighted"),
                         LogLoss=log_loss(yte, proba, labels=range(5)) if proba is not None else np.nan, fit_seconds=fit_s))
        fitted[name] = (fe, est); preds[name] = p
        print(f"{name:32s} acc={rows[-1]['Accuracy']:.3f} macroF1={f1:.3f} wF1={rows[-1]['F1_weighted']:.3f}")
    res = pd.DataFrame(rows).round(4)
    res.to_csv(REPORTS / "classification_results.csv", index=False)

    # ---- model choice: best weighted-F1 (overall targeting quality; also best log-loss / accuracy).
    # The class-balanced variants win on macro-F1 (minority recall) - trade-off is discussed in the report.
    best = res.iloc[1:].sort_values("F1_weighted", ascending=False).iloc[0].Model
    print("best by weighted-F1:", best)
    fe, est = fitted[best]; p = preds[best]
    rep = classification_report(yte, p, target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(3).to_csv(REPORTS / "classification_report_best.csv")
    print(classification_report(yte, p, target_names=classes, zero_division=0))

    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    r = res.set_index("Model")[["Accuracy", "F1_macro", "F1_weighted"]]
    r.plot.barh(ax=ax[0], color=["#440154", "#21908d", "#fde725"]); ax[0].invert_yaxis()
    ax[0].set(title="Classifier comparison (held-out users)", xlabel="Score")
    cm = confusion_matrix(yte, p, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".0%", cmap="viridis", xticklabels=classes, yticklabels=classes, ax=ax[1], cbar=False)
    ax[1].set(title=f"{best}: confusion matrix (row-normalised = recall)", xlabel="Predicted", ylabel="Actual")
    plt.tight_layout(); plt.savefig(FIGS / "12_classification_comparison.png", bbox_inches="tight"); plt.close()

    # permutation importance (macro-F1 drop) by original column
    base = f1_score(yte, p, average="macro"); rng = np.random.RandomState(0); imp = {}
    for c in ["Continent", "Region", "CountryGrp", "AttractionType", "Destination", "Season", "VisitYear", "VisitMonth", "AttractionId"]:
        d = []
        for _ in range(3):
            t2 = test.copy(); t2[c] = rng.permutation(t2[c].values)
            d.append(base - f1_score(yte, est.predict(fe.transform(t2)), average="macro"))
        imp[c] = float(np.mean(d))
    imp = pd.Series(imp).sort_values()
    plt.figure(figsize=(7, 4.5)); imp.plot.barh(color="#21908d"); plt.title(f"{best}: permutation importance")
    plt.xlabel("Drop in macro-F1 when feature is shuffled"); plt.tight_layout()
    plt.savefig(FIGS / "13_classification_importance.png", bbox_inches="tight"); plt.close()

    # per-class precision/recall figure
    pc = pd.DataFrame(rep).T.loc[classes, ["precision", "recall", "f1-score"]]
    pc.plot.bar(figsize=(7, 4), color=["#440154", "#21908d", "#fde725"]); plt.title("Per-class metrics (best model)")
    plt.ylim(0, 1); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(FIGS / "14_classification_per_class.png", bbox_inches="tight"); plt.close()

    # ---- refit on all data for deployment
    onehot = cands[best][1]
    fe_f = FeatureBuilder("VisitMode", scale=onehot, onehot=onehot)
    yall = le.transform(df.VisitModeName)
    Xall = fe_f.fit(df, df.VisitModeName.values).transform(df)
    est_f = cands[best][0].__class__(**cands[best][0].get_params())
    est_f.fit(Xall, yall, **({"sample_weight": compute_sample_weight("balanced", yall)} if cands[best][2] else {}))
    joblib.dump({"fe": fe_f, "model": est_f, "label_encoder": le}, MODELS / "classifier.joblib")
    json.dump({"best_model": best, "importance": imp.round(5).to_dict(), "classes": classes,
               "top_countries": df.attrs.get("top_countries", [])}, open(REPORTS / "classification_meta.json", "w"), indent=1)
    print(res.to_string(index=False)); print(imp.round(4).to_dict())


if __name__ == "__main__":
    main()
