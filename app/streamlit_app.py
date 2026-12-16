"""Tourism Experience Analytics - Streamlit application.

Run:  streamlit run app/streamlit_app.py
Pages: Trip Planner (visit-mode prediction + recommendations) | Rating Predictor | Insights Dashboard |
       User Segments | Model Performance
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ml_utils import FeatureBuilder, SmoothedTargetStats  # noqa: E402,F401  (needed to unpickle models)
from recommender import TourismRecommender  # noqa: E402,F401

st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🌴", layout="wide")
MODE_COLORS = px.colors.sequential.Viridis


# ----------------------------------------------------------------------------- cached loaders
@st.cache_data
def load_data():
    m = pd.read_csv(ROOT / "data/cleaned/transactions_master.csv", parse_dates=["VisitDate"])
    seg = pd.read_csv(ROOT / "data/cleaned/user_segments.csv")
    return m, seg


@st.cache_resource
def load_models():
    cls = joblib.load(ROOT / "models/classifier.joblib")
    return dict(reg=joblib.load(ROOT / "models/regressor.joblib"), cls=cls, rec=joblib.load(ROOT / "models/recommender.joblib"))


master, segments = load_data()
M = load_models()
TOP_COUNTRIES = master.Country.value_counts().head(30).index.tolist()
geo = (master.groupby(["Continent", "Region", "Country"]).size().reset_index(name="n")
       .sort_values("n", ascending=False).drop_duplicates("Country"))
items = M["rec"].items
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer",
          9: "Autumn", 10: "Autumn", 11: "Autumn"}


def candidate_rows(continent, country, month, year=2019, visit_mode=None, only=None):
    """One feature row per attraction for the given traveller profile."""
    reg = geo.loc[geo.Country == country, "Region"]
    region = reg.iloc[0] if len(reg) else master.loc[master.Continent == continent, "Region"].mode().iloc[0]
    it = items if only is None else items[items.AttractionId.isin(only)]
    df = pd.DataFrame({"AttractionId": it.AttractionId.values, "AttractionType": it.AttractionType.values,
                       "Destination": it.Destination.values})
    df["Continent"], df["Region"], df["Country"] = continent, region, country
    df["CountryGrp"] = country if country in TOP_COUNTRIES else "Other"
    df["VisitMonth"], df["VisitYear"], df["Season"] = month, year, SEASON[month]
    df["VisitModeName"] = visit_mode or "Couples"
    return df


def predict_visit_mode(continent, country, month, liked_types=None, visited_ids=None):
    only = None
    if visited_ids: only = visited_ids
    elif liked_types: only = items[items.AttractionType.isin(liked_types)].AttractionId.tolist()
    df = candidate_rows(continent, country, month, only=only)
    c = M["cls"]
    proba = c["model"].predict_proba(c["fe"].transform(df))
    w = M["rec"].item_count[[M["rec"].idx[a] for a in df.AttractionId]]
    p = (proba * (w / w.sum())[:, None]).sum(0)
    return pd.Series(p, index=c["label_encoder"].classes_).sort_values(ascending=False)


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🌴 Tourism Experience Analytics")
page = st.sidebar.radio("Navigate", ["Trip Planner", "Rating Predictor", "Insights Dashboard", "User Segments", "Model Performance"])
st.sidebar.caption(f"{len(master):,} visits · {master.UserId.nunique():,} travellers · {items.shape[0]} attractions (Bali, Malang, Yogyakarta)")

# ============================================================================= TRIP PLANNER
if page == "Trip Planner":
    st.title("🧭 Trip Planner")
    st.write("Tell us about yourself - we predict **how you are likely to travel** and recommend **attractions** you will enjoy.")
    c1, c2, c3 = st.columns(3)
    continent = c1.selectbox("Your continent", sorted(master.Continent.unique()), index=sorted(master.Continent.unique()).index("Europe"))
    countries = geo[geo.Continent == continent].sort_values("n", ascending=False).Country.tolist()
    country = c2.selectbox("Your country", countries)
    month = c3.selectbox("Planned travel month", range(1, 13), format_func=lambda i: MONTHS[i - 1], index=7)
    c4, c5 = st.columns(2)
    pref_mode = c4.selectbox("Preferred visit mode (optional)", ["Not sure - predict it", "Business", "Couples", "Family", "Friends", "Solo"])
    liked_types = c5.multiselect("Attraction types you like (optional)", sorted(items.AttractionType.unique()))
    with st.expander("Already visited some attractions? Rate them for sharper recommendations"):
        visited = st.multiselect("Attractions you have visited", items.Attraction.tolist())
        ratings = {}
        for a in visited:
            aid = int(items.loc[items.Attraction == a, "AttractionId"].iloc[0])
            ratings[aid] = st.slider(f"Your rating - {a}", 1, 5, 4, key=f"r{aid}")

    if st.button("Get my predictions & recommendations", type="primary"):
        left, right = st.columns([1, 1.4])
        with left:
            st.subheader("Predicted visit mode")
            probs = predict_visit_mode(continent, country, month, liked_types, list(ratings) or None)
            mode = pref_mode if pref_mode in probs.index else probs.index[0]
            if pref_mode in probs.index:
                st.info(f"You chose **{pref_mode}** (model's top guess: **{probs.index[0]}**, {probs.iloc[0]:.0%}).")
            else:
                st.success(f"Most likely: **{probs.index[0]}** ({probs.iloc[0]:.0%})")
            fig = px.bar(probs.reset_index(), x=0, y="index", orientation="h", labels={"0": "Probability", "index": ""},
                         color=0, color_continuous_scale="Viridis", text=probs.map("{:.0%}".format).values)
            fig.update_layout(coloraxis_showscale=False, height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, width="stretch")
            tips = {"Family": "Promote family bundles, kids' activities and water parks.",
                    "Couples": "Promote romantic packages: sunset temples, spas, scenic spots.",
                    "Friends": "Promote group deals, adventure and nature (volcanos, national parks, caves).",
                    "Solo": "Promote flexible, social experiences: markets, neighbourhoods, spas.",
                    "Business": "Promote short-stay, flexible and leisure-add-on packages."}
            st.caption("Marketing hint: " + tips[mode])
        with right:
            st.subheader("Recommended attractions")
            rec = M["rec"].recommend(ratings, continent=continent, country=country, visit_mode=mode if pref_mode != "Not sure - predict it" else probs.index[0],
                                     liked_types=liked_types or None, top_n=8)
            st.dataframe(rec.drop(columns=["AttractionId", "Score"]).rename(columns={"AvgRating": "Avg rating", "SegmentRating": "Rating among similar travellers"}),
                         hide_index=True, width="stretch")
            st.caption("Hybrid engine: co-visit collaborative filtering + content similarity + popularity + similar-traveller (continent / visit-mode) prior.")
        top = rec.head(3)
        st.markdown("#### Why these?")
        for _, r in top.iterrows():
            st.markdown(f"- **{r.Attraction}** ({r.AttractionType}, {r.Destination}) - rated **{r.AvgRating}** on average by {int(r.Visitors):,} visitors.")

# ============================================================================= RATING PREDICTOR
elif page == "Rating Predictor":
    st.title("⭐ Rating Predictor")
    st.write("Estimate the rating a traveller is likely to give an attraction (useful to flag experiences that may disappoint).")
    c1, c2, c3 = st.columns(3)
    continent = c1.selectbox("Traveller continent", sorted(master.Continent.unique()), index=sorted(master.Continent.unique()).index("Asia"))
    country = c2.selectbox("Traveller country", geo[geo.Continent == continent].sort_values("n", ascending=False).Country.tolist())
    mode = c3.selectbox("Visit mode", ["Couples", "Family", "Friends", "Solo", "Business"])
    c4, c5 = st.columns(2)
    month = c4.selectbox("Month", range(1, 13), format_func=lambda i: MONTHS[i - 1], index=5)
    attr = c5.selectbox("Attraction", items.Attraction.tolist())
    aid = int(items.loc[items.Attraction == attr, "AttractionId"].iloc[0])
    df = candidate_rows(continent, country, month, visit_mode=mode, only=[aid])
    pred = float(np.clip(M["reg"].predict(df)[0], 1, 5))
    hist = master[master.AttractionId == aid]
    a, b, c = st.columns(3)
    a.metric("Predicted rating", f"{pred:.2f} / 5")
    b.metric("Attraction average", f"{hist.Rating.mean():.2f}", f"{pred - hist.Rating.mean():+.2f} vs average")
    c.metric("Reviews in data", f"{len(hist):,}")
    dist = hist.Rating.value_counts(normalize=True).sort_index().reset_index()
    fig = px.bar(dist, x="Rating", y="proportion", title=f"How travellers rated {attr}", color="proportion", color_continuous_scale="Viridis")
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("The model explains ~11% of rating variance on unseen travellers - ratings are driven mostly by the attraction itself; treat this as a guide, not a guarantee.")

# ============================================================================= DASHBOARD
elif page == "Insights Dashboard":
    st.title("📊 Insights Dashboard")
    f1, f2, f3 = st.columns(3)
    yrs = f1.slider("Visit years", int(master.VisitYear.min()), int(master.VisitYear.max()), (2013, 2019))
    dest = f2.multiselect("Destination", sorted(master.Destination.unique()), default=sorted(master.Destination.unique()))
    cont = f3.multiselect("User continent", sorted(master.Continent.unique()), default=sorted(master.Continent.unique()))
    d = master[master.VisitYear.between(*yrs) & master.Destination.isin(dest) & master.Continent.isin(cont)]
    if d.empty:
        st.warning("No data for the selected filters."); st.stop()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Visits", f"{len(d):,}"); k2.metric("Travellers", f"{d.UserId.nunique():,}")
    k3.metric("Avg rating", f"{d.Rating.mean():.2f}"); k4.metric("Attractions", d.AttractionId.nunique())
    t1, t2, t3, t4 = st.tabs(["Attractions", "Source markets", "Visit modes", "Trends"])
    with t1:
        a = d.groupby(["Attraction", "AttractionType", "Destination"]).Rating.agg(visits="size", avg="mean").reset_index()
        st.plotly_chart(px.scatter(a, x="visits", y="avg", size="visits", color="AttractionType", hover_name="Attraction", log_x=True,
                                   title="Popularity vs satisfaction (bubble = visits)", labels={"avg": "Average rating"}), width="stretch")
        top = a.sort_values("visits", ascending=False).head(10)
        st.plotly_chart(px.bar(top, x="visits", y="Attraction", color="avg", orientation="h", color_continuous_scale="Viridis",
                               title="Top 10 attractions (colour = avg rating)").update_layout(yaxis=dict(autorange="reversed")), width="stretch")
        st.plotly_chart(px.sunburst(d, path=["Destination", "AttractionType", "Attraction"], title="Destination > type > attraction"), width="stretch")
    with t2:
        c = d.groupby("Country").agg(travellers=("UserId", "nunique"), visits=("Rating", "size"), rating=("Rating", "mean")).reset_index()
        st.plotly_chart(px.choropleth(c, locations="Country", locationmode="country names", color="travellers",
                                      color_continuous_scale="Viridis", title="Travellers by country of origin"), width="stretch")
        st.plotly_chart(px.bar(c.sort_values("visits", ascending=False).head(15), x="Country", y="visits", color="rating",
                               color_continuous_scale="Viridis", title="Top 15 source markets"), width="stretch")
    with t3:
        ct = pd.crosstab(d.Continent, d.VisitModeName, normalize="index").round(3)
        st.plotly_chart(px.imshow(ct, text_auto=".0%", color_continuous_scale="Viridis", aspect="auto", title="Visit mode by continent"), width="stretch")
        ct2 = pd.crosstab(d.AttractionType, d.VisitModeName, normalize="index").round(3)
        st.plotly_chart(px.imshow(ct2, text_auto=".0%", color_continuous_scale="Viridis", aspect="auto", title="Visit mode by attraction type", height=550), width="stretch")
    with t4:
        ts = d.groupby("VisitDate").agg(visits=("Rating", "size"), rating=("Rating", "mean")).reset_index()
        st.plotly_chart(px.line(ts, x="VisitDate", y="visits", title="Monthly visits"), width="stretch")
        mo = d.groupby(["VisitMonth", "Destination"]).size().reset_index(name="visits")
        st.plotly_chart(px.bar(mo, x="VisitMonth", y="visits", color="Destination", title="Seasonality"), width="stretch")

# ============================================================================= SEGMENTS
elif page == "User Segments":
    st.title("👥 User Segments")
    prof = segments.groupby("Segment").agg(users=("UserId", "size"), visits=("n_visits", "mean"), rating=("avg_rating", "mean"),
                                           couples=("share_Couples", "mean"), family=("share_Family", "mean"),
                                           friends=("share_Friends", "mean"), solo=("share_Solo", "mean")).round(3).reset_index()
    st.plotly_chart(px.pie(prof, names="Segment", values="users", hole=.45, title="Share of travellers by segment"), width="stretch")
    st.dataframe(prof.rename(columns={"visits": "avg visits", "rating": "avg rating"}), hide_index=True, width="stretch")
    actions = {
        "Nature & Wildlife Lovers": "Largest segment, solid ratings - cross-sell eco-tours, rice-terrace + forest bundles.",
        "Multi-Activity Repeat Explorers": "Most loyal (3+ visits, several attraction types) - loyalty rewards and itinerary bundles.",
        "Culture & Heritage Seekers": "Temples / museums / ruins - heritage passes, guided cultural tours.",
        "Water-Park Families": "Happiest segment (4.66 avg) - family packages, referral incentives.",
        "Beach Seekers": "Lowest satisfaction (3.86) - at-risk: fix crowding / cleanliness, offer alternative beaches.",
    }
    st.subheader("Recommended actions")
    for s, t in actions.items():
        st.markdown(f"- **{s}** - {t}")
    uid = st.number_input("Look up a UserId", min_value=int(segments.UserId.min()), max_value=int(segments.UserId.max()), value=int(segments.UserId.iloc[0]))
    row = segments[segments.UserId == uid]
    if len(row):
        st.write(f"User **{uid}** belongs to **{row.Segment.iloc[0]}** ({int(row.n_visits.iloc[0])} visits, avg rating {row.avg_rating.iloc[0]:.2f}).")
        ratings = master[master.UserId == uid].groupby("AttractionId").Rating.mean().to_dict()
        u = master[master.UserId == uid].iloc[0]
        rec = M["rec"].recommend(ratings, continent=u.Continent, country=u.Country, top_n=5)
        st.dataframe(rec.drop(columns=["AttractionId", "Score"]), hide_index=True, width="stretch")
    else:
        st.info("UserId not found.")

# ============================================================================= MODEL PERFORMANCE
else:
    st.title("🧪 Model Performance")
    rep = ROOT / "reports"
    tabs = st.tabs(["Regression", "Classification", "Recommendation"])
    for tab, (title, csv, img) in zip(tabs, [("Rating prediction", "regression_results.csv", "10_regression_comparison.png"),
                                             ("Visit-mode classification", "classification_results.csv", "12_classification_comparison.png"),
                                             ("Recommenders (leave-one-out)", "recommender_results.csv", "15_recommender_comparison.png")]):
        with tab:
            st.subheader(title)
            st.dataframe(pd.read_csv(rep / csv), hide_index=True, width="stretch")
            st.image(str(rep / "figures" / img))
    st.caption("All metrics are measured on travellers never seen during training (user-level split).")
