"""Step 4d - Customer segmentation (K-Means on user-level behaviour features).

Output: data/cleaned/user_segments.csv, models/segmenter.joblib, reports/segment_profile.csv, figure 16
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from config import CLEAN, MODELS, REPORTS, FIGS, RANDOM_STATE


def user_features(m):
    g = m.groupby("UserId")
    f = pd.DataFrame({
        "n_visits": g.size(), "avg_rating": g.Rating.mean(),
        "n_types": g.AttractionType.nunique(), "n_destinations": g.Destination.nunique(),
    })
    for md in ["Couples", "Family", "Friends", "Solo", "Business"]:
        f[f"share_{md}"] = g.VisitModeName.apply(lambda s, md=md: (s == md).mean())
    for t, col in {"Beaches": "share_beach", "Nature & Wildlife Areas": "share_nature", "Religious Sites": "share_religious",
                   "Water Parks": "share_waterpark"}.items():
        f[col] = g.AttractionType.apply(lambda s, t=t: (s == t).mean())
    f["share_culture"] = g.AttractionType.apply(lambda s: s.isin(["History Museums", "Historic Sites", "Ancient Ruins", "Speciality Museums", "Ballets", "Religious Sites"]).mean())
    return f


def main():
    m = pd.read_csv(CLEAN / "transactions_master.csv")
    f = user_features(m)
    X = np.log1p(f[["n_visits"]]).join(f.drop(columns="n_visits"))
    sc = StandardScaler().fit(X); Z = sc.transform(X)
    sil = {}
    for k in range(3, 8):
        km = KMeans(k, n_init=5, random_state=RANDOM_STATE).fit(Z)
        sil[k] = silhouette_score(Z, km.labels_, sample_size=8000, random_state=RANDOM_STATE)
    print("silhouette", {k: round(v, 3) for k, v in sil.items()})
    K = 5
    km = KMeans(K, n_init=10, random_state=RANDOM_STATE).fit(Z)
    f["cluster"] = km.labels_
    prof = f.groupby("cluster").mean().round(3); prof["users"] = f.groupby("cluster").size()
    print(prof.T)
    # name segments from their dominant interest / behaviour (clusters are interest-driven)
    names = {}
    for c, r in prof.iterrows():
        if r.n_types >= 2: n = "Multi-Activity Repeat Explorers"
        elif r.share_waterpark > 0.5: n = "Water-Park Families"
        elif r.share_beach > 0.5: n = "Beach Seekers"
        elif r.share_culture > 0.5: n = "Culture & Heritage Seekers"
        elif r.share_nature > 0.5: n = "Nature & Wildlife Lovers"
        else: n = f"Other #{c}"
        names[c] = n
    f["Segment"] = f.cluster.map(names)
    prof["Segment"] = prof.index.map(names)
    prof.to_csv(REPORTS / "segment_profile.csv")
    f.reset_index().to_csv(CLEAN / "user_segments.csv", index=False)
    joblib.dump({"scaler": sc, "kmeans": km, "names": names, "features": list(X.columns)}, MODELS / "segmenter.joblib")

    pca = PCA(2, random_state=RANDOM_STATE).fit(Z); P = pca.transform(Z)
    idx = np.random.RandomState(0).choice(len(P), 6000, replace=False)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(x=P[idx, 0], y=P[idx, 1], hue=f.Segment.values[idx], ax=ax[0], s=12, palette="viridis", linewidth=0)
    ax[0].set(title="User segments (PCA projection)", xlabel="PC1", ylabel="PC2")
    h = prof.set_index("Segment")[["share_Couples", "share_Family", "share_Friends", "share_Solo", "share_Business"]]
    h.columns = [c.replace("share_", "") for c in h.columns]
    sns.heatmap(h, annot=True, fmt=".0%", cmap="viridis", ax=ax[1], cbar=False); ax[1].set(title="Visit-mode mix by segment", ylabel="")
    plt.tight_layout(); plt.savefig(FIGS / "16_user_segments.png", bbox_inches="tight"); plt.close()
    print(prof[["Segment", "users", "n_visits", "avg_rating"]])


if __name__ == "__main__":
    main()
