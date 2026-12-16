"""Builds the project report (Word) from the metrics/figures produced by the pipeline."""
import json
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from config import CLEAN, FIGS, REPORTS

E = json.load(open(REPORTS / "eda_stats.json"))
reg = pd.read_csv(REPORTS / "regression_results.csv")
cls = pd.read_csv(REPORTS / "classification_results.csv")
rec = pd.read_csv(REPORTS / "recommender_results.csv")
rmse = pd.read_csv(REPORTS / "recommender_rating_rmse.csv")
clog = pd.read_csv(CLEAN / "cleaning_log.csv")
seg = pd.read_csv(REPORTS / "segment_profile.csv")
cr = pd.read_csv(REPORTS / "classification_report_best.csv", index_col=0)
rmeta = json.load(open(REPORTS / "recommender_meta.json"))
PURPLE = RGBColor(0x44, 0x01, 0x54)

doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(0.9); sec.top_margin = sec.bottom_margin = Inches(0.8)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
st.paragraph_format.space_after = Pt(6)
for name, size in (("Heading 1", 17), ("Heading 2", 13), ("Heading 3", 11.5)):
    h = doc.styles[name]; h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = PURPLE
    h.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10); h.paragraph_format.space_after = Pt(4)
    h.paragraph_format.keep_with_next = True


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color); tcPr.append(s)


def P(text, bold=False, italic=False, size=None, align=None, after=None):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold, r.italic = bold, italic
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def B(text, lead=None):
    p = doc.add_paragraph(style="List Bullet")
    if lead:
        r = p.add_run(lead + " "); r.bold = True
    p.add_run(text); p.paragraph_format.space_after = Pt(2)


def table(df, widths=None, font=9, hl_row=None):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ""; r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(font)
        r.font.color.rgb = RGBColor(255, 255, 255); shade(cell, "440154")
    for ri, row in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(f"{v:.3f}" if isinstance(v, float) else str(v)); r.font.size = Pt(font)
            if hl_row is not None and ri == hl_row: r.bold = True; shade(cells[i], "E8F5E9")
    if widths:
        t.autofit = False
        for i, w in enumerate(widths): t.columns[i].width = Inches(w)
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    for row in t.rows:
        for c in row.cells: c.paragraphs[0].paragraph_format.space_after = Pt(1)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def fig(name, caption, width=6.5):
    doc.add_picture(str(FIGS / name), width=Inches(width)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = P(caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)


# ------------------------------------------------------------------------- title
P("Tourism Experience Analytics", bold=True, size=26, after=0).runs[0].font.color.rgb = PURPLE
P("Classification, Prediction and Recommendation System", size=15, after=2)
P("Project report  |  Domain: Tourism  |  Python, SQL, scikit-learn, LightGBM, XGBoost, Streamlit", italic=True, size=9.5, after=10)

doc.add_heading("1. Executive summary", 1)
P(f"We analysed {E['n_transactions']:,} attraction visits by {E['n_users']:,} travellers to {E['n_attractions']} attractions in three Indonesian "
  f"destinations (Bali, Yogyakarta, Malang), recorded between {E['date_range'][0][:4]} and {E['date_range'][1][:4]}. We cleaned and integrated nine source tables, "
  "explored behaviour with statistics and visualisations, trained three predictive systems and shipped them in a Streamlit application.")
b = reg.iloc[1:].sort_values("RMSE").iloc[0]; bc = cls[cls.Model == "LightGBM (unweighted)"].iloc[0]; base_c = cls.iloc[0]
rh = rec[rec.Method == "Hybrid + segment prior"].iloc[0]; rp = rec[rec.Method == "Popularity"].iloc[0]; rr = rec[rec.Method == "Random"].iloc[0]
B(f"RMSE {b.RMSE:.3f} vs {reg.iloc[0].RMSE:.3f} for a mean-only baseline (R-squared {b.R2:.3f}). Ratings are dominated by the attraction itself; traveller attributes add a modest signal.", "Rating regression (LightGBM):")
B(f"accuracy {bc.Accuracy:.1%} vs {base_c.Accuracy:.1%} baseline; weighted F1 {bc.F1_weighted:.3f} vs {base_c.F1_weighted:.3f}. Couples and Family are predicted reliably; Business, Solo and Friends are hard to separate.", "Visit-mode classification (LightGBM):")
B(f"hit-rate@5 {rh['HR@5']:.1%} and NDCG@5 {rh['NDCG@5']:.3f} (popularity {rp['HR@5']:.1%} / {rp['NDCG@5']:.3f}; random {rr['HR@5']:.1%} / {rr['NDCG@5']:.3f}).", "Hybrid recommender:")
B("Kuta Beach and Yogyakarta Palace combine high traffic with the lowest satisfaction; Water Parks, Spas, Caves and National Parks delight; Family travellers dominate water parks; Europeans skew to Couples.", "Business findings:")
B("a five-page Streamlit app (trip planner, rating predictor, dashboard, segments, model performance).", "Deliverable:")

# ------------------------------------------------------------------------- data
doc.add_heading("2. Data and cleaning", 1)
P("Source: github.com/hrithikashekar/Tourism-Dataset - ten Excel files (Transaction, User, City, Country, Region, Continent, Mode, Type, Item, Updated_Item). "
  "Transactions are the fact table (user, attraction, year, month, visit mode, rating 1-5); the others are dimension tables joined through ids.")
doc.add_heading("2.1 Data-quality issues found and how they were handled", 2)
show = clog[clog.rows_affected > 0][["table", "issue", "action", "rows_affected"]].copy()
show.columns = ["Table", "Issue", "Action", "Rows"]
table(show, widths=[0.9, 2.6, 2.7, 0.6], font=8)
P("Two findings deserve emphasis because they change how the data should be used:")
B("Updated_Item.xlsx adds 1,668 generic 'Main Street' attractions with text types ('Temple', 'Beach'...) that have no transactions or ratings. They cannot support any model, so the "
  "30 real attractions in Item.xlsx were used.", "Synthetic attractions.")
B("Item.AttractionCityId points to Cameroon/Chad cities, although the addresses are in Indonesia. We re-derived the destination (Bali, Malang, Yogyakarta). "
  "Likewise, User.CityId belongs to the user's country for only about 82% of users, so city was kept for description but excluded from models.", "Inconsistent keys.")
doc.add_heading("2.2 Pre-processing and feature engineering", 2)
B("Joined Transaction + User + (City/Country/Region/Continent) + Item + Type + Mode into one consolidated table (52,930 rows x 25 columns).")
B("Dates: year + month combined into VisitDate; added Quarter and Season.")
B("Encoding: one-hot for linear models; ordinal codes for tree ensembles; rare countries grouped into 'Other' (top 30 kept).")
B("Leak-free aggregates: smoothed (Bayesian) attraction mean rating, attraction x visit-mode mean, type mean, country mean, popularity, and class-probability encodings for the "
  "visit-mode task. They are fitted on the training fold only.")
B("Normalisation: numeric features and aggregates standardised for linear models. Rating is an ordinal 1-5 target, so it is kept on its natural scale (all values valid, no outliers removed).")
B("Evaluation design: train/test split is by user, so no traveller appears in both sets (68% of users have a single visit, a random row split would leak).")

# ------------------------------------------------------------------------- EDA
doc.add_heading("3. Exploratory data analysis", 1)
doc.add_heading("3.1 Who travels and where", 2)
fig("01_user_geography.png", "Figure 1 - Travellers by continent and top source countries.", 6.2)
P(f"Australia & Oceania and Asia each supply about 29% of travellers, Europe 25%, America 15%, Africa under 2%. Australia alone provides {E['top_countries']['Australia']:,} users, "
  f"followed by the UK ({E['top_countries']['United Kingdom']:,}), the US ({E['top_countries']['United States']:,}), Indonesia and Singapore. Bali receives 85% of visits, Yogyakarta 13% and Malang 1.6%.")
doc.add_heading("3.2 Ratings and attraction quality", 2)
fig("02_rating_distribution.png", "Figure 2 - Ratings are strongly left-skewed (mean 4.16).", 6.0)
fig("03_attraction_popularity_quality.png", "Figure 3 - Busiest attractions (left) and best / worst rated attractions with at least 50 reviews (right).", 6.5)
P("Sacred Monkey Forest Sanctuary is by far the most visited attraction (13,198 visits, 4.27 average), followed by Waterbom Bali (6,429; 4.65 - the best-rated big attraction). "
  "Among well-reviewed attractions, Kuta Beach (3.42), Yogyakarta Palace (3.54) and Malang City Square (3.58) rate lowest.")
fig("04_attraction_type_bubble.png", "Figure 4 - Attraction types: popularity (log scale) vs satisfaction.", 5.2)
doc.add_heading("3.3 Trends and seasonality", 2)
fig("05_time_trends.png", "Figure 5 - Yearly visits and rating, monthly seasonality, destination x month heat-map.", 6.5)
P("Visits grew until a 2016 peak (12,823), declined through 2019 and collapsed in 2020-2021 (529 and 35 records) because of COVID-19. July-September is the high season. "
  "Ratings did not collapse with volume. Note: data thin out after 2019, so any model should be read as describing pre-pandemic behaviour.")
doc.add_heading("3.4 Visit mode patterns", 2)
fig("06_visit_mode_patterns.png", "Figure 6 - Visit-mode share, and its relationship to user continent and attraction type.", 6.5)
P("Couples (40.8%) and Family (28.7%) dominate; Friends 20.7%, Solo 8.5%, Business 1.2%. Europeans are the most couple-oriented (51% Couples), Australia & Oceania the most family-oriented (39% Family). "
  "Water Parks are 61% Family; Spas 43% Solo; National Parks, Volcanos and Speciality Museums skew to Friends (35-42%).")
fig("07_rating_by_segment.png", "Figure 7 - Rating by continent, and mean rating by destination x visit mode.", 6.3)
doc.add_heading("3.5 Correlations, outliers and statistical tests", 2)
T = E["tests"]
P("Spearman correlations of Rating with each feature are all small, apart from the attraction's own average rating (0.28), its type (0.16) and its popularity (0.16): "
  "individual traveller attributes (year, month, geography, visit mode) are near zero. This explains the modest regression R-squared reported below.")
fig("08_correlation.png", "Figure 8 - Spearman correlation matrix.", 4.6)
t = pd.DataFrame([
    ["Continent vs VisitMode", "Chi-square", f"{T['chi2_continent_vs_visitmode']['chi2']:.0f}", "<0.001", f"Cramer's V = {T['chi2_continent_vs_visitmode']['cramers_v']}"],
    ["AttractionType vs VisitMode", "Chi-square", f"{T['chi2_attrtype_vs_visitmode']['chi2']:.0f}", "<0.001", f"Cramer's V = {T['chi2_attrtype_vs_visitmode']['cramers_v']}"],
    ["Rating by VisitMode", "Kruskal-Wallis", f"{T['kruskal_rating_by_visitmode']['H']:.0f}", "<0.001", "Business highest (4.31), Solo lowest (4.09)"],
    ["Rating by AttractionType", "Kruskal-Wallis", f"{T['kruskal_rating_by_attrtype']['H']:.0f}", "<0.001", "Largest effect on rating"],
    ["Rating by Continent", "Kruskal-Wallis", f"{T['kruskal_rating_by_continent']['H']:.0f}", "<0.001", "Statistically significant but tiny gaps (4.09-4.21)"]],
    columns=["Relationship", "Test", "Statistic", "p-value", "Reading"])
table(t, widths=[1.9, 1.1, 0.7, 0.6, 2.5], font=8.5)
P(f"Activity is heavy-tailed: {E['pct_users_single_visit']}% of users visited once and a few power users logged up to {E['max_visits_user']} visits ({E['power_users_gt_iqr']:,} users above the IQR fence). "
  f"These are valid behaviour, not errors, so they were retained. The user x attraction matrix is {E['matrix_density_pct']}% dense.")
fig("09_user_activity_outliers.png", "Figure 9 - Visits per user (long tail).", 5.2)

# ------------------------------------------------------------------------- models
doc.add_heading("4. Modelling", 1)
doc.add_heading("4.1 Regression - predicting the rating", 2)
P("Features: traveller continent/region/country, visit year/month/season, visit mode, attraction type/destination and leak-free target statistics. "
  "Six models were compared on 10,520 visits by 6,706 held-out travellers.")
r = reg.copy(); r = r[["Model", "R2", "MSE", "RMSE", "MAE", "within_half_pt"]]; r.columns = ["Model", "R2", "MSE", "RMSE", "MAE", "Within +/-0.5"]
table(r, widths=[2.1, 0.7, 0.7, 0.7, 0.7, 1.0], hl_row=int(reg.iloc[1:].RMSE.values.argmin()) + 1)
fig("10_regression_comparison.png", "Figure 10 - Regression comparison (held-out users) and actual vs predicted for the winner.", 6.5)
P("Gradient-boosting models cluster together (R-squared about 0.115; RMSE 0.897, a 6% error reduction over the baseline; MAE 0.708 vs 0.754). LightGBM was selected. "
  "R-squared is low because satisfaction is mostly about the attraction (permutation importance below) and individual taste, which the dataset does not capture.")
fig("11_regression_importance.png", "Figure 11 - Permutation importance: the attraction identity dominates.", 4.3)

doc.add_heading("4.2 Classification - predicting the visit mode", 2)
P("Target: Business / Couples / Family / Friends / Solo (Business is only 1.2% of visits). Class-balanced variants were compared against unweighted ones.")
c = cls[["Model", "Accuracy", "Precision_macro", "Recall_macro", "F1_macro", "F1_weighted", "LogLoss"]].copy()
c.columns = ["Model", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "F1 (weighted)", "Log-loss"]
table(c, widths=[2.0, 0.7, 0.8, 0.7, 0.7, 0.8, 0.6], font=8.5, hl_row=int(cls[cls.Model == "LightGBM (unweighted)"].index[0]))
fig("12_classification_comparison.png", "Figure 12 - Classifier comparison and confusion matrix of the balanced Random Forest.", 6.5)
P("The unweighted LightGBM was selected for the app because it has the best accuracy, weighted F1 and log-loss (best-calibrated probabilities, which the app displays). "
  "The trade-off: it never predicts the rare Business class and finds few Solo travellers (below). The class-balanced models recover minority classes (about 35% Business recall) at the cost of "
  "accuracy (35%), so they suit campaigns where missing a rare segment matters more than precision.")
pc = cr.loc[["Business", "Couples", "Family", "Friends", "Solo"], ["precision", "recall", "f1-score", "support"]].round(3).reset_index()
pc.columns = ["Class", "Precision", "Recall", "F1", "Support"]; pc["Support"] = pc["Support"].astype(int)
P("Per-class results of the selected model on held-out travellers:", bold=True, after=2)
table(pc, widths=[1.2, 1, 1, 1, 1])
fig("13_classification_importance.png", "Figure 13 - Importance: country of origin and attraction type carry most signal.", 4.3)

doc.add_heading("4.3 Recommendation system", 2)
P("Three families of methods were built on the user x attraction rating matrix (repeat visits averaged): collaborative filtering (explicit item-based, user-based k-NN, SVD, and implicit co-visit item-based), "
  "content-based filtering (attraction type, destination, popularity, quality) and a hybrid. For new travellers a segment prior (continent + visit mode) fills in the cold start.")
P(f"Evaluation: leave-one-out on {7556:,} users with at least two distinct attractions. Each user's most recent liked (rating 4+) attraction is hidden and ranked among the attractions they have not visited. "
  "Hybrid weights were tuned on one half of the users and results reported on the other half.")
rr_ = rec[["Method", "HR@5", "NDCG@5", "MAP@5", "HR@10", "MRR"]]
table(rr_, widths=[2.4, 0.8, 0.8, 0.8, 0.8, 0.8], font=8.5, hl_row=int(rec.index[rec.Method == "Hybrid + segment prior"][0]))
fig("15_recommender_comparison.png", "Figure 14 - Ranking quality of every recommender.", 5.8)
P("Takeaways: (1) with only 30 attractions, popularity is a very strong baseline (hit-rate@5 76.6% vs 17.2% random); (2) explicit-rating CF is weak for ranking because it models how much someone likes "
  "an attraction rather than where they go next; co-visit CF is far better; (3) the hybrid beats every single method and the segment prior improves NDCG and MAP further. "
  f"Hybrid weights (co-visit, popularity, content, rating): {tuple(rmeta['weights'])}.")
P("Rating-prediction accuracy of the explicit methods (one random rating hidden per user):", bold=True, after=2)
rm = rmse.copy(); table(rm, widths=[2.6, 1, 1])
P("SVD matrix factorisation reaches RMSE 0.889 against 0.933 for the global mean - a modest gain consistent with the regression result.")

doc.add_heading("4.4 Customer segmentation", 2)
P("K-Means (k = 5, silhouette 0.25) on user-level behaviour (visits, rating, attraction-type mix, visit-mode mix) gives interest-driven segments:")
sg = seg[["Segment", "users", "n_visits", "avg_rating", "share_Couples", "share_Family", "share_Friends"]].copy()
sg.columns = ["Segment", "Users", "Avg visits", "Avg rating", "Couples", "Family", "Friends"]
table(sg.sort_values("Users", ascending=False), widths=[2.2, 0.7, 0.8, 0.8, 0.7, 0.7, 0.7], font=8.5)
fig("16_user_segments.png", "Figure 15 - User segments.", 6.3)

# ------------------------------------------------------------------------- insights
doc.add_heading("5. Business insights and recommendations", 1)
for lead, txt in [
    ("Fix the beach experience.", "Kuta Beach (2,765 visits, 3.42, 23% poor ratings), Seminyak (3.80) and Sanur (3.98) pull down Bali's average, and the 'Beach Seekers' segment (6,212 users) is the least satisfied (3.86). Crowd and cleanliness management, "
     "and steering visitors to higher-rated alternatives such as Nusa Dua Beach, would raise satisfaction where volume is largest."),
    ("Re-position Yogyakarta Palace and Couples visits.", "Yogyakarta Palace (3.54) and Couples at Yogyakarta Palace (3.33) and Kuta (3.36) are the weakest segments. Better interpretation (guides, timed entries) and honest expectation-setting could help."),
    ("Promote the delighters.", "Waterbom Bali (4.65), Spas (4.57), Caves (4.50), National Parks (4.42). Water Parks are 61% Family: bundle with family hotels; Spas are 43% Solo: target solo wellness travel."),
    ("Target by market.", "Europeans: couples packages (51% Couples). Australia & Oceania and Asia: family offers. National Parks / Volcanos: group deals for friends."),
    ("Lengthen the season and diversify.", "July-September is peak. Shoulder-season offers can fill the rest of the year. Malang and Yogyakarta hold only 15% of visits yet include highly rated attractions (Bromo-Tengger-Semeru 4.61, Mount Semeru 4.70) - cross-sell from Bali."),
    ("Drive loyalty.", "68% of travellers visited once; the 4,085 users with 3+ visits are the loyalty core. Use the recommender in follow-up emails and itineraries."),
    ("Use the models responsibly.", "The visit-mode model is a targeting aid (47% accuracy, probabilities shown), not a certainty; the rating model flags risk at attraction level, not individual satisfaction."),
]:
    B(txt, lead)

doc.add_heading("6. Streamlit application", 1)
P("Run: streamlit run app/streamlit_app.py. Pages:")
B("traveller enters continent, country, month, optional preferred visit mode, liked attraction types and optionally attractions already visited with ratings. Output: predicted visit-mode probabilities with a marketing hint, and the top hybrid recommendations.", "Trip Planner -")
B("predicts the rating for a traveller x attraction and compares it to the attraction's historical distribution.", "Rating Predictor -")
B("filters by year, destination and continent: popularity vs satisfaction bubble chart, top attractions, sunburst, world choropleth of source markets, visit-mode heat-maps, monthly trend and seasonality.", "Insights Dashboard -")
B("segment sizes, recommended actions and a per-user lookup with recommendations.", "User Segments -")
B("all model comparison tables and figures.", "Model Performance -")

doc.add_heading("7. Limitations and next steps", 1)
B("Only 30 attractions (85% of visits in Bali) - recommendations are within this set; the 1,668 'Updated_Item' attractions lack ratings. Collect real ratings for them to unlock a much richer catalogue.")
B("Rating and visit mode are only weakly predictable from the available fields. Richer features (trip length, party size, price, season-specific weather, review text) would raise performance.")
B("Data after 2019 is sparse (COVID); results describe pre-pandemic behaviour.")
B("Hyper-parameters were set to sensible regularised values rather than exhaustively tuned; a systematic search and calibration of the visit-mode probabilities are natural next steps.")
B("Online A/B tests would measure the real uplift of recommendations in engagement and retention.")

doc.add_heading("8. Project structure and reproduction", 1)
P("data/raw (original Excel) | data/cleaned (cleaned CSVs, master table, segments, cleaning log) | data/tourism.db (SQLite) | sql/queries.sql (9 business queries) | "
  "src/ (data_cleaning, eda, sql_analysis, train_regression, train_classification, recommender, segmentation, build_report, run_pipeline) | models/ (joblib) | app/streamlit_app.py | reports/ (figures, metrics, this report).", size=9.5)
P("Reproduce: pip install -r requirements.txt; python src/run_pipeline.py; python src/build_report.py; streamlit run app/streamlit_app.py", size=9.5)

doc.save(REPORTS / "Tourism_Experience_Analytics_Report.docx")
print("saved")
