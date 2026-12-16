"""Reusable ML building blocks shared by training scripts and the Streamlit app."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import CLEAN, RANDOM_STATE

CAT_COLS = ["Continent", "Region", "CountryGrp", "AttractionType", "Destination", "Season"]
BASE_NUM = ["VisitYear", "VisitMonth"]


def load_master():
    m = pd.read_csv(CLEAN / "transactions_master.csv", parse_dates=["VisitDate"])
    return add_country_group(m)


def add_country_group(m, top_n=30, ref=None):
    """Group rare countries into 'Other' (high-cardinality control)."""
    top = ref if ref is not None else m.Country.value_counts().head(top_n).index.tolist()
    m = m.copy()
    m["CountryGrp"] = np.where(m.Country.isin(top), m.Country, "Other")
    m.attrs["top_countries"] = top
    return m


def group_split(df, test_size=0.2):
    """Split by USER so that no user appears in both train and test (no leakage)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    tr, te = next(gss.split(df, groups=df.UserId))
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


class SmoothedTargetStats(BaseEstimator, TransformerMixin):
    """Leak-free aggregate features learned ONLY on the training fold.

    Rating task  : attraction mean rating, attraction log-popularity, type mean rating,
                   country mean rating, attraction x visit-mode mean rating (all Bayesian-smoothed).
    Mode task    : the same keys but encoded as class-probability of every VisitMode.
    """

    def __init__(self, target="Rating", m=20):
        self.target, self.m = target, m

    def fit(self, X, y):
        X = X.copy(); X["_y"] = np.asarray(y)
        self.keys_ = {"attr": ["AttractionId"], "type": ["AttractionType"], "ctry": ["CountryGrp"],
                      "cont_type": ["Continent", "AttractionType"]}
        if self.target == "Rating":
            self.keys_["attr_mode"] = ["AttractionId", "VisitModeName"]
        self.gmean_ = X["_y"].mean() if self.target == "Rating" else None
        self.n_ = {}
        self.tab_ = {}
        if self.target == "Rating":
            for k, cols in self.keys_.items():
                g = X.groupby(cols)["_y"].agg(["sum", "count"])
                self.tab_[k] = g
        else:
            self.classes_ = sorted(X["_y"].unique())
            self.prior_ = X["_y"].value_counts(normalize=True).reindex(self.classes_).values
            for k, cols in self.keys_.items():
                ct = pd.crosstab([X[c] for c in cols], X["_y"]).reindex(columns=self.classes_, fill_value=0)
                self.tab_[k] = ct
        self.attr_count_ = X.groupby("AttractionId").size()
        return self

    def _lookup(self, X, k):
        cols = self.keys_[k]
        idx = pd.MultiIndex.from_frame(X[cols]) if len(cols) > 1 else pd.Index(X[cols[0]])
        return self.tab_[k].reindex(idx)

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for k in self.keys_:
            t = self._lookup(X, k)
            if self.target == "Rating":
                s, n = t["sum"].fillna(0).values, t["count"].fillna(0).values
                out[f"te_{k}"] = (s + self.m * self.gmean_) / (n + self.m)
            else:
                n = t.fillna(0).values
                tot = n.sum(1, keepdims=True)
                p = (n + self.m * self.prior_) / (tot + self.m)
                for j, c in enumerate(self.classes_):
                    out[f"te_{k}_{c}"] = p[:, j]
        out["log_attr_pop"] = np.log1p(X["AttractionId"].map(self.attr_count_).fillna(0).values)
        return out.reset_index(drop=True)

    def get_feature_names_out(self, *a):
        return None


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Encoded categoricals + scaled numerics + leak-free smoothed target statistics.

    target='Rating'     -> adds the visit mode as a feature (known when predicting a rating)
    target='VisitMode'  -> visit mode is the label, so it is excluded
    onehot=True for linear models, False (ordinal codes) for tree ensembles.
    """

    def __init__(self, target="Rating", scale=True, onehot=True, m=20):
        self.target, self.scale, self.onehot, self.m = target, scale, onehot, m

    def fit(self, X, y):
        from sklearn.preprocessing import OrdinalEncoder
        cat = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if self.onehot else
               OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        self.cat_cols_ = CAT_COLS + (["VisitModeName"] if self.target == "Rating" else [])
        self.ct_ = ColumnTransformer(
            [("cat", cat, self.cat_cols_),
             ("num", StandardScaler() if self.scale else "passthrough", BASE_NUM)],
            verbose_feature_names_out=False).set_output(transform="pandas")
        self.ct_.fit(X, y)
        self.stats_ = SmoothedTargetStats(self.target, self.m).fit(X, y)
        self.sc_ = StandardScaler().fit(self.stats_.transform(X)) if self.scale else None
        return self

    def transform(self, X):
        a = self.ct_.transform(X).reset_index(drop=True)
        b = self.stats_.transform(X)
        if self.sc_ is not None:
            b = pd.DataFrame(self.sc_.transform(b), columns=b.columns)
        return pd.concat([a, b], axis=1)
