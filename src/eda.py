"""Step 2/3 - Exploratory data analysis, statistical tests and visualisations.

Saves PNG figures to reports/figures and key numbers to reports/eda_stats.json
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from config import CLEAN, FIGS, REPORTS

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams.update({"figure.dpi": 130, "axes.titleweight": "bold", "axes.titlesize": 12})
MODE_ORDER = ["Business", "Couples", "Family", "Friends", "Solo"]


def save(name):
    plt.tight_layout()
    plt.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    plt.close()


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(CLEAN / "transactions_master.csv", parse_dates=["VisitDate"])
    users = pd.read_csv(CLEAN / "users.csv")
    S = {}  # stats to report

    S["n_transactions"], S["n_users"], S["n_attractions"] = len(m), m.UserId.nunique(), m.AttractionId.nunique()
    S["avg_rating"] = round(m.Rating.mean(), 3)
    S["date_range"] = [str(m.VisitDate.min().date()), str(m.VisitDate.max().date())]
    per_user = m.groupby("UserId").size()
    S["pct_users_single_visit"] = round((per_user == 1).mean() * 100, 1)
    S["matrix_density_pct"] = round(m.groupby(["UserId", "AttractionId"]).ngroups / (S["n_users"] * S["n_attractions"]) * 100, 2)

    # 1. users by continent / top countries ------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    uc = users.Continent.value_counts()
    sns.barplot(x=uc.values, y=uc.index, ax=ax[0], hue=uc.index, legend=False)
    ax[0].set(title="Users by continent", xlabel="Users", ylabel="")
    tc = users.Country.value_counts().head(12)
    sns.barplot(x=tc.values, y=tc.index, ax=ax[1], hue=tc.index, legend=False)
    ax[1].set(title="Top 12 user countries", xlabel="Users", ylabel="")
    save("01_user_geography")
    S["top_countries"] = tc.head(5).to_dict()
    S["users_by_continent"] = uc.to_dict()

    # 2. rating distribution ----------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    rc = m.Rating.value_counts().sort_index()
    sns.barplot(x=rc.index, y=rc.values, ax=ax[0], hue=rc.index, legend=False, palette="viridis")
    ax[0].set(title="Rating distribution (left-skewed)", xlabel="Rating", ylabel="Transactions")
    for i, v in enumerate(rc.values):
        ax[0].text(i, v, f"{v/len(m):.0%}", ha="center", va="bottom", fontsize=9)
    sns.histplot(m.groupby("AttractionId").Rating.mean(), bins=12, ax=ax[1], color="#2a788e")
    ax[1].set(title="Average rating per attraction", xlabel="Mean rating", ylabel="Attractions")
    save("02_rating_distribution")
    S["rating_pct"] = (rc / len(m) * 100).round(1).to_dict()

    # 3. attraction popularity & quality ------------------------------------------------------
    att = m.groupby(["Attraction", "AttractionType", "Destination"]).Rating.agg(["count", "mean"]).reset_index()
    top = att.sort_values("count", ascending=False).head(12)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=top, y="Attraction", x="count", ax=ax[0], hue="Destination")
    ax[0].set(title="Top 12 most visited attractions", xlabel="Visits", ylabel="")
    best = att[att["count"] >= 50].sort_values("mean", ascending=False)
    sel = pd.concat([best.head(6), best.tail(6)])
    sns.barplot(data=sel, y="Attraction", x="mean", ax=ax[1], hue="Destination")
    ax[1].set(title="Highest / lowest rated (>=50 reviews)", xlabel="Mean rating", ylabel="", xlim=(3, 5))
    save("03_attraction_popularity_quality")
    S["top_attractions"] = top.head(5)[["Attraction", "count", "mean"]].round(2).to_dict("records")
    S["best_rated"] = best.head(3)[["Attraction", "count", "mean"]].round(2).to_dict("records")
    S["worst_rated"] = best.tail(3)[["Attraction", "count", "mean"]].round(2).to_dict("records")

    # 4. attraction type: popularity vs rating --------------------------------------------------
    ty = m.groupby("AttractionType").Rating.agg(["count", "mean"]).sort_values("count", ascending=False).reset_index()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sc = ax.scatter(ty["count"], ty["mean"], s=120, c=ty["mean"], cmap="viridis")
    for _, r in ty.iterrows():
        ax.annotate(r.AttractionType, (r["count"], r["mean"]), fontsize=8, xytext=(5, 4), textcoords="offset points")
    ax.set(xscale="log", xlabel="Number of visits (log)", ylabel="Mean rating", title="Attraction types: popularity vs satisfaction")
    save("04_attraction_type_bubble")
    S["type_rating"] = ty.set_index("AttractionType")["mean"].round(2).to_dict()
    S["type_count"] = ty.set_index("AttractionType")["count"].to_dict()

    # 5. trends over time ---------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    y = m.groupby("VisitYear").agg(n=("Rating", "size"), r=("Rating", "mean"))
    ax[0].bar(y.index, y.n, color="#440154"); ax[0].set(title="Visits per year (COVID drop after 2019)", xlabel="Year", ylabel="Visits")
    ax2 = ax[0].twinx(); ax2.plot(y.index, y.r, "o-", color="#fde725", mec="k"); ax2.set_ylim(3.8, 4.5); ax2.set_ylabel("Mean rating"); ax2.grid(False)
    mo = m.groupby("VisitMonth").size()
    sns.barplot(x=mo.index, y=mo.values, ax=ax[1], hue=mo.index, legend=False, palette="viridis")
    ax[1].set(title="Seasonality: visits by month", xlabel="Month", ylabel="Visits")
    hm = m.pivot_table(index="Destination", columns="VisitMonth", values="Rating", aggfunc="size")
    sns.heatmap(hm, annot=True, fmt="d", cmap="viridis", ax=ax[2], cbar=False)
    ax[2].set(title="Visits: destination x month")
    save("05_time_trends")
    S["visits_by_year"] = y.n.to_dict(); S["rating_by_year"] = y.r.round(3).to_dict()
    S["peak_months"] = mo.sort_values(ascending=False).head(3).to_dict()
    S["visits_by_destination"] = m.Destination.value_counts().to_dict()

    # 6. visit mode patterns ---------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    vm = m.VisitModeName.value_counts().reindex(MODE_ORDER)
    sns.barplot(x=vm.index, y=vm.values, ax=ax[0], hue=vm.index, legend=False)
    ax[0].set(title="Visit mode share", xlabel="", ylabel="Transactions")
    for i, v in enumerate(vm.values):
        ax[0].text(i, v, f"{v/len(m):.0%}", ha="center", va="bottom")
    ct = pd.crosstab(m.Continent, m.VisitModeName, normalize="index")[MODE_ORDER]
    sns.heatmap(ct, annot=True, fmt=".0%", cmap="viridis", ax=ax[1], cbar=False)
    ax[1].set(title="Visit mode by user continent", xlabel="", ylabel="")
    ct2 = pd.crosstab(m.AttractionType, m.VisitModeName, normalize="index")[MODE_ORDER]
    sns.heatmap(ct2, annot=True, fmt=".0%", cmap="viridis", ax=ax[2], cbar=False)
    ax[2].set(title="Visit mode by attraction type", xlabel="", ylabel="")
    save("06_visit_mode_patterns")
    S["visit_mode_share"] = (vm / len(m) * 100).round(1).to_dict()
    S["mode_by_continent"] = (ct * 100).round(1).to_dict("index")
    S["mode_by_type"] = (ct2 * 100).round(1).to_dict("index")

    # 7. ratings across regions & visit modes -------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    order = m.groupby("Continent").Rating.mean().sort_values().index
    sns.boxplot(data=m, x="Rating", y="Continent", order=order, ax=ax[0], hue="Continent", legend=False, showmeans=True,
                meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "k"})
    ax[0].set(title="Rating by user continent (diamond = mean)")
    rm = m.groupby(["Destination", "VisitModeName"]).Rating.mean().unstack()[MODE_ORDER]
    sns.heatmap(rm, annot=True, fmt=".2f", cmap="viridis", ax=ax[1], vmin=3.9, vmax=4.5)
    ax[1].set(title="Mean rating: destination x visit mode", xlabel="", ylabel="")
    save("07_rating_by_segment")
    S["rating_by_visit_mode"] = m.groupby("VisitModeName").Rating.mean().round(3).to_dict()
    S["rating_by_continent"] = m.groupby("Continent").Rating.mean().round(3).to_dict()

    # 8. correlation matrix of numeric / ordinal-encoded features ------------------------------------------
    num = m[["Rating", "VisitYear", "VisitMonth", "VisitModeId", "ContinentId", "RegionId", "CountryId", "AttractionTypeId"]].copy()
    num["AttrAvgRating"] = m.groupby("AttractionId").Rating.transform("mean")
    num["AttrPopularity"] = m.groupby("AttractionId").Rating.transform("size")
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(num.corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Spearman correlation matrix")
    save("08_correlation")
    S["corr_rating"] = num.corr(method="spearman")["Rating"].drop("Rating").round(3).to_dict()

    # 9. outlier view: user activity (power users) ----------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(per_user, bins=30, ax=ax[0], log_scale=(False, True), color="#2a788e")
    ax[0].set(title="Visits per user (long tail)", xlabel="Visits", ylabel="Users (log)")
    sns.boxplot(x=per_user, ax=ax[1], color="#7ad151"); ax[1].set(title="Boxplot: visits per user", xlabel="Visits")
    save("09_user_activity_outliers")
    q1, q3 = per_user.quantile([.25, .75]); iqr_hi = q3 + 1.5 * (q3 - q1)
    S["power_users_gt_iqr"] = int((per_user > iqr_hi).sum()); S["max_visits_user"] = int(per_user.max())

    # ---- statistical tests ------------------------------------------------------------------------------------
    T = {}
    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(m.Continent, m.VisitModeName))
    n = len(m); k = min(pd.crosstab(m.Continent, m.VisitModeName).shape) - 1
    T["chi2_continent_vs_visitmode"] = dict(chi2=round(chi2, 1), p=float(p), dof=int(dof), cramers_v=round(np.sqrt(chi2 / (n * k)), 3))
    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(m.AttractionType, m.VisitModeName))
    k = min(pd.crosstab(m.AttractionType, m.VisitModeName).shape) - 1
    T["chi2_attrtype_vs_visitmode"] = dict(chi2=round(chi2, 1), p=float(p), dof=int(dof), cramers_v=round(np.sqrt(chi2 / (n * k)), 3))
    h, p = stats.kruskal(*[g.Rating.values for _, g in m.groupby("VisitModeName")])
    T["kruskal_rating_by_visitmode"] = dict(H=round(h, 1), p=float(p))
    h, p = stats.kruskal(*[g.Rating.values for _, g in m.groupby("AttractionType")])
    T["kruskal_rating_by_attrtype"] = dict(H=round(h, 1), p=float(p))
    h, p = stats.kruskal(*[g.Rating.values for _, g in m.groupby("Continent")])
    T["kruskal_rating_by_continent"] = dict(H=round(h, 1), p=float(p))
    S["tests"] = T
    json.dump(S, open(REPORTS / "eda_stats.json", "w"), indent=2, default=str)
    print(json.dumps(S, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
