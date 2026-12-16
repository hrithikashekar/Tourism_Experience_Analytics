"""Step 4c - Recommendation engine: collaborative, content-based, matrix-factorisation and hybrid.

Everything works on one primitive: a user's *centred* rating vector over the 30 attractions
(rating - attraction mean).  That makes the same code usable for
  * evaluation (held-out users),
  * existing users of the dataset, and
  * brand-new users who enter a few visited attractions in the app (cold start).
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import TruncatedSVD
from config import CLEAN, MODELS, REPORTS, FIGS, RANDOM_STATE

METHODS = ["Popularity", "Top-rated (Bayesian)", "Item-based CF (ratings)", "Item-based CF (co-visits)",
           "User-based CF", "SVD (matrix factorisation)", "Content-based", "Segment popularity", "Hybrid"]


def zs(x):
    """z-score along the last axis (per user) so different score scales can be blended."""
    s = x.std(axis=-1, keepdims=True)
    return (x - x.mean(axis=-1, keepdims=True)) / np.where(s == 0, 1, s)


class TourismRecommender:
    def __init__(self, k_svd=6, k_nn=40, shrink=5, m_bayes=30, weights=(0.5, 0.5, 0.5, 0.0)):
        self.k_svd, self.k_nn, self.shrink, self.m_bayes, self.weights = k_svd, k_nn, shrink, m_bayes, weights

    # ------------------------------------------------------------------ fitting
    def fit(self, txn, attractions, R=None):
        """txn: master transactions; attractions: item table. Repeat visits are averaged."""
        self.items = attractions.sort_values("AttractionId").reset_index(drop=True)
        self.item_ids = self.items.AttractionId.values
        self.idx = {a: i for i, a in enumerate(self.item_ids)}
        self.user_ids = np.sort(txn.UserId.unique()); self.uidx = {u: i for i, u in enumerate(self.user_ids)}
        g = txn.groupby(["UserId", "AttractionId"]).Rating.mean().reset_index()
        R = np.zeros((len(self.user_ids), len(self.item_ids)), dtype=np.float32)
        R[g.UserId.map(self.uidx).values, g.AttractionId.map(self.idx).values] = g.Rating.values
        self.R = R if R is not None else R
        self._prepare(txn)
        return self

    def _prepare(self, txn):
        R = self.R; M = (R > 0).astype(np.float32)
        self.gmean = R[M > 0].mean()
        cnt = M.sum(0); self.item_count = cnt
        self.item_mean = (R.sum(0) + self.m_bayes * self.gmean) / (cnt + self.m_bayes)   # Bayesian mean
        C = M * (R - self.item_mean)
        # item-item adjusted cosine with shrinkage
        num = C.T @ C; nrm = np.sqrt((C ** 2).sum(0)); den = np.outer(nrm, nrm)
        co = M.T @ M
        sim = np.where(den > 0, num / np.where(den == 0, 1, den), 0) * (co / (co + self.shrink))
        np.fill_diagonal(sim, 0); self.sim = sim
        # implicit (co-visit) item-item cosine similarity on the binary visited matrix
        inorm = np.sqrt(M.sum(0)); isim = (M.T @ M) / np.maximum(np.outer(inorm, inorm), 1e-9)
        np.fill_diagonal(isim, 0); self.isim = isim
        # SVD on centred matrix
        self.svd = TruncatedSVD(self.k_svd, random_state=RANDOM_STATE).fit(C)
        # content features
        it = self.items
        F = pd.concat([pd.get_dummies(it.AttractionType).astype(float), pd.get_dummies(it.Destination).astype(float) * 0.7], axis=1)
        F["rating_z"] = zs(self.item_mean)[0] * 0.3 if False else (self.item_mean - self.item_mean.mean()) / self.item_mean.std() * 0.3
        F["pop_z"] = (np.log1p(cnt) - np.log1p(cnt).mean()) / np.log1p(cnt).std() * 0.2
        self.F = F.values; self.F_cols = list(F.columns)
        Fn = self.F / np.linalg.norm(self.F, axis=1, keepdims=True); self.Fn = Fn
        # train users for user-based CF
        self.C_train = C; self.Cn_train = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
        self.M_train = M
        # segment tables (for cold start)
        t = txn
        self.seg_cache = {}
        self.txn_seg = t[["Continent", "Country", "VisitModeName", "AttractionId", "Rating"]].copy()

    # ------------------------------------------------------------------ scoring
    def vec_from_ratings(self, ratings):
        """{AttractionId: rating} -> (centred vector, mask)."""
        r = np.zeros(len(self.item_ids), dtype=np.float32)
        for a, v in ratings.items():
            if a in self.idx: r[self.idx[a]] = v
        m = (r > 0).astype(np.float32)
        return m * (r - self.item_mean), m

    def score_batch(self, C, M, exclude_self=None):
        """C, M: (B, I) centred ratings + mask.  Returns dict method -> (B, I) predicted ratings/scores."""
        B, I = C.shape
        out = {}
        out["Popularity"] = np.tile(np.log1p(self.item_count), (B, 1))
        out["Top-rated (Bayesian)"] = np.tile(self.item_mean, (B, 1))
        # item-based CF on explicit ratings -> predicted rating (damped so thin evidence stays near the item mean)
        num = C @ self.sim; den = M @ np.abs(self.sim)
        out["Item-based CF (ratings)"] = self.item_mean + num / (den + 1.0)
        # item-based CF on co-visits (implicit feedback) -> "people who visited X also visited Y"
        out["Item-based CF (co-visits)"] = M @ self.isim
        # user-based CF (explicit)
        Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
        pu = np.zeros((B, I), dtype=np.float32)
        for s0 in range(0, B, 1000):
            sims = Cn[s0:s0 + 1000] @ self.Cn_train.T
            top = np.argpartition(-sims, self.k_nn, axis=1)[:, :self.k_nn]
            w = np.where(np.take_along_axis(sims, top, 1) > 0, np.take_along_axis(sims, top, 1), 0)
            numr = np.einsum("bk,bki->bi", w, self.C_train[top]); denr = np.einsum("bk,bki->bi", w, self.M_train[top])
            pu[s0:s0 + 1000] = numr / (denr + 1.0)
        out["User-based CF"] = self.item_mean + pu
        # SVD fold-in (damped)
        V = self.svd.components_
        out["SVD (matrix factorisation)"] = self.item_mean + 0.7 * (C @ V.T) @ V
        # content-based: profile = sum (rating-3) * item features
        W = M * (np.where(M > 0, C + self.item_mean, 0) - 3.0)
        prof = W @ self.Fn
        pn = np.linalg.norm(prof, axis=1, keepdims=True)
        out["Content-based"] = np.where(pn > 0, (prof / np.where(pn == 0, 1, pn)) @ self.Fn.T, 0)
        out["Hybrid"] = self.hybrid(out, M)
        return out

    def hybrid(self, sc, M, weights=None):
        """Blend of co-visit CF, popularity, content similarity and predicted rating (z-scored per user)."""
        w1, w2, w3, w4 = weights or self.weights
        rating_pred = (sc["User-based CF"] + sc["SVD (matrix factorisation)"]) / 2
        h = (w1 * zs(sc["Item-based CF (co-visits)"]) + w2 * zs(sc["Popularity"]) +
             w3 * zs(sc["Content-based"]) + w4 * zs(rating_pred))
        has = M.sum(1, keepdims=True) > 0
        return np.where(has, h, zs(sc["Popularity"]) * 0.5 + zs(sc["Top-rated (Bayesian)"]) * 0.5)

    # ------------------------------------------------------------------ cold-start / segment prior
    def segment_scores(self, continent=None, country=None, visit_mode=None):
        key = (continent, country, visit_mode)
        if key in self.seg_cache: return self.seg_cache[key]
        t = self.txn_seg
        for col, v in (("Continent", continent), ("Country", country), ("VisitModeName", visit_mode)):
            if v and v != "Any":
                sub = t[t[col] == v]
                if len(sub) >= 50: t = sub
        g = t.groupby("AttractionId").Rating.agg(["sum", "count"]).reindex(self.item_ids).fillna(0)
        mean = (g["sum"] + 15 * self.item_mean) / (g["count"] + 15)
        share = (g["count"] + 1) / (g["count"].sum() + len(g))
        base = (self.item_count + 1) / (self.item_count.sum() + len(self.item_count))
        lift = np.log(share.values / base)
        score = 0.4 * zs(mean.values[None])[0] + 0.6 * zs(np.log(share.values)[None])[0]
        self.seg_cache[key] = (score, mean.values, share.values)
        return self.seg_cache[key]

    def recommend(self, ratings=None, continent=None, country=None, visit_mode=None, liked_types=None,
                  top_n=10, exclude_seen=True, return_df=True, w_seg=0.35, w_type=0.25):
        """Hybrid recommendation for any user: with history (CF + content) and/or just a profile (cold start)."""
        ratings = ratings or {}
        C, M = self.vec_from_ratings(ratings)
        sc = self.score_batch(C[None], M[None])
        base = sc["Hybrid"][0]
        seg, seg_mean, seg_share = self.segment_scores(continent, country, visit_mode)
        pref = np.zeros(len(self.item_ids))
        if liked_types:
            pref = self.items.AttractionType.isin(liked_types).values.astype(float)
            pref = (pref - pref.mean()) / (pref.std() + 1e-9)
        has_hist = M.sum() > 0
        score = (1 - w_seg - (w_type if liked_types else 0)) * base + w_seg * seg + (w_type if liked_types else 0) * pref \
            if has_hist else (1 - (w_type if liked_types else 0)) * seg + (w_type if liked_types else 0) * pref * 1.0 + 0.0 * base
        if exclude_seen:
            score = np.where(M > 0, -1e9, score)
        order = np.argsort(-score)[:top_n]
        if not return_df: return order, score
        it = self.items
        df = pd.DataFrame({"AttractionId": self.item_ids[order], "Attraction": it.Attraction.values[order],
                           "AttractionType": it.AttractionType.values[order], "Destination": it.Destination.values[order],
                           "AvgRating": self.item_mean[order].round(2), "Visitors": self.item_count[order].astype(int),
                           "SegmentRating": seg_mean[order].round(2), "Score": score[order].round(3)})
        df.insert(0, "Rank", range(1, len(df) + 1))
        return df


# ====================================================================== evaluation
def _rank_metrics(scores, seen, targets, ks=(3, 5, 10)):
    s = np.where(seen > 0, -1e9, scores)
    tgt = s[np.arange(len(s)), targets]
    rank = (s > tgt[:, None]).sum(1) + 1
    res = {}
    for k in ks:
        hit = rank <= k
        res[f"HR@{k}"] = hit.mean(); res[f"NDCG@{k}"] = (hit / np.log2(rank + 1)).mean(); res[f"MAP@{k}"] = (hit / rank).mean()
    res["MRR"] = (1 / rank).mean()
    return res


def evaluate_ranking(txn, attractions, seed=RANDOM_STATE):
    """Leave-one-out ranking: for every user with >=2 distinct attractions hide their most recent LIKED (>=4)
    attraction (all its visits) and ask each method to rank it among the unseen attractions."""
    rng = np.random.RandomState(seed)
    g = txn.groupby(["UserId", "AttractionId"]).agg(r=("Rating", "mean"), d=("VisitDate", "max")).reset_index()
    nd = g.groupby("UserId").size()
    held = g[g.UserId.isin(nd[nd >= 2].index) & (g.r >= 4)].sort_values("d").groupby("UserId").tail(1)
    key = set(zip(held.UserId, held.AttractionId))
    tr = txn[[(u, a) not in key for u, a in zip(txn.UserId, txn.AttractionId)]]
    rec = TourismRecommender().fit(tr, attractions)
    # context of the held-out visit (what the app would receive as input)
    ctx = txn.merge(held[["UserId", "AttractionId"]], on=["UserId", "AttractionId"]).sort_values("VisitDate").groupby("UserId").tail(1).set_index("UserId").loc[held.UserId]
    ui = held.UserId.map(rec.uidx).values; ii = held.AttractionId.map(rec.idx).values
    R = rec.R[ui]; M = (R > 0).astype(np.float32); C = M * (R - rec.item_mean)
    print(f"eligible evaluation users: {len(held):,}")
    sc = rec.score_batch(C, M)
    # segment popularity (cold-start prior): continent + visit mode of the held-out visit
    sc["Segment popularity"] = np.stack([rec.segment_scores(c, None, v)[0] for c, v in zip(ctx.Continent, ctx.VisitModeName)])
    sc["Random"] = rng.rand(*sc["Popularity"].shape)
    perm = rng.permutation(len(ui)); val, tst = perm[: len(perm) // 2], perm[len(perm) // 2:]
    best_w, best_v = None, -1
    grid = [0.0, 0.5, 1.0]
    for w in __import__("itertools").product(grid, grid, grid, grid):
        if sum(w) == 0: continue
        h = rec.hybrid({k: v[val] for k, v in sc.items() if k != "Segment popularity"}, M[val], w)
        v = _rank_metrics(h, M[val], ii[val])["NDCG@5"]
        if v > best_v: best_v, best_w = v, w
    print("hybrid weights (co-visit CF, popularity, content, rating-pred):", best_w)
    sc["Hybrid"] = rec.hybrid(sc, M, best_w)
    # production blend used by the app for users WITH history: hybrid + segment prior
    sc["Hybrid + segment prior"] = 0.65 * zs(sc["Hybrid"]) + 0.35 * zs(sc["Segment popularity"])
    out = []
    for name in ["Random"] + METHODS + ["Hybrid + segment prior"]:
        met = _rank_metrics(sc[name][tst], M[tst], ii[tst]); out.append({"Method": name, **met})
        print(f"{name:28s} HR@5={met['HR@5']:.3f} NDCG@5={met['NDCG@5']:.3f} MAP@5={met['MAP@5']:.3f}")
    return pd.DataFrame(out), best_w


def evaluate_rating_prediction(txn, attractions, seed=RANDOM_STATE):
    """Hide one random (user, attraction) rating for users with >=2 distinct attractions; predict it."""
    rng = np.random.RandomState(seed)
    g = txn.groupby(["UserId", "AttractionId"]).Rating.mean().reset_index()
    nd = g.groupby("UserId").size()
    e = g[g.UserId.isin(nd[nd >= 2].index)]
    held = e.groupby("UserId").sample(1, random_state=seed)
    key = set(zip(held.UserId, held.AttractionId))
    tr = txn[[(u, a) not in key for u, a in zip(txn.UserId, txn.AttractionId)]]
    rec = TourismRecommender().fit(tr, attractions)
    ui = held.UserId.map(rec.uidx).values; ii = held.AttractionId.map(rec.idx).values; y = held.Rating.values
    R = rec.R[ui]; M = (R > 0).astype(np.float32); C = M * (R - rec.item_mean)
    sc = rec.score_batch(C, M)
    rows = [{"Method": "Global mean", "RMSE": np.sqrt(np.mean((y - rec.gmean) ** 2)), "MAE": np.mean(np.abs(y - rec.gmean))}]
    for name in ["Top-rated (Bayesian)", "Item-based CF (ratings)", "User-based CF", "SVD (matrix factorisation)"]:
        p = np.clip(sc[name][np.arange(len(ui)), ii], 1, 5)
        rows.append({"Method": name.replace("Top-rated (Bayesian)", "Attraction mean (Bayesian)"),
                     "RMSE": np.sqrt(np.mean((y - p) ** 2)), "MAE": np.mean(np.abs(y - p))})
    return pd.DataFrame(rows), len(held)


def main():
    txn = pd.read_csv(CLEAN / "transactions_master.csv", parse_dates=["VisitDate"])
    att = pd.read_csv(CLEAN / "attractions.csv")
    res, w = evaluate_ranking(txn, att)
    res = res.round(4); res.to_csv(REPORTS / "recommender_results.csv", index=False)
    rt, n = evaluate_rating_prediction(txn, att)
    rt = rt.round(4); rt.to_csv(REPORTS / "recommender_rating_rmse.csv", index=False)
    print(rt.to_string(index=False))
    d = res.set_index("Method")[["HR@5", "NDCG@5", "MAP@5"]]
    ax = d.plot.barh(figsize=(10, 5.5), color=["#440154", "#21908d", "#fde725"]); ax.invert_yaxis()
    ax.set(title="Recommenders: leave-one-out ranking of a held-out liked attraction", xlabel="Score (higher is better)")
    plt.tight_layout(); plt.savefig(FIGS / "15_recommender_comparison.png", bbox_inches="tight"); plt.close()
    final = TourismRecommender(weights=w).fit(txn, att)
    joblib.dump(final, MODELS / "recommender.joblib")
    json.dump({"weights": w, "n_rating_eval_users": n}, open(REPORTS / "recommender_meta.json", "w"))
    print(res.to_string(index=False))
    print(final.recommend({369: 5, 749: 4}, continent="Europe", visit_mode="Couples", top_n=5).to_string())


if __name__ == "__main__":
    main()
