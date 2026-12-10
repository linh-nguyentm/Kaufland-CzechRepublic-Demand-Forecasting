"""Kaufland CZ fruit and vegetables dashboard: article and store types (Week 2), forecasts (Week 3), store forecasts (Week 4) and live forecasts (Week 5).

Start it in this folder with:  streamlit run app.py --server.address localhost

View "Article and store types" reads the three tables 01_weeks_1_to_3.ipynb saves in Week 2, Part 4 (outputs/week2/dashboard_*.parquet).
View "Forecasts" reads the file 01_weeks_1_to_3.ipynb saves in Week 3, Part 5.1 and B.6 (outputs/week3/week3_forecasts.parquet).
View "Store forecasts" reads the files that 02_week4_store_forecasts.ipynb saves in 2.12, 3.7 and B.3 (outputs/week4/week4_forecasts.parquet,
week4_importance.parquet and, for the comparison, week4_per_article_forecasts.parquet).
View "Live forecasts" loads the two global models that 03_week5_deployment_monitoring.ipynb saves in 1.1 (outputs/week5/models/
week4_global_models.joblib) and forecasts on demand with forecast_pipeline.py.
Re-run the notebooks when the data changes. Confidential data: run the app on your own computer only. Never deploy it
to Streamlit Community Cloud or another public server, and never push the data files to GitHub.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parent / "outputs" / "week2"
COLORS = {1: "#2A78D6", 2: "#EDA100", 3: "#E87BA4", 4: "#008300"}      # the colours and shapes of the notebook (2.4)
SYMBOLS = {1: "circle", 2: "square", 3: "diamond", 4: "triangle-up"}
METHODS = {"K-Means": "kmeans", "Hierarchical (Ward)": "ward"}
PROFILE = {
    "Articles": ["season strength", "on the shelf (%)", "best / worst weekday (x)", "days on promotion (%)",
                 "promotion boost (x)", "days without a sale (%)", "sales per store-day (CZK)"],
    "Stores": ["sales of the articles per open day (CZK)", "weekend vs weekday sales (x)",
               "summer vs an average month (x)", "promotion boost (x)", "exotic articles, share of sales (%)",
               "residents in the area"],
}
AXES = {
    "Articles": "Left: many promotion days and a strong weekly rhythm. Right: many days without a sale. "
                "Up: on the shelf all year, winter season. Down: strong promotion boost, summer season.",
    "Stores": "Right: more residents, higher sales, busier weekends, more exotic articles. Left: stronger summer peak. "
              "Up: stronger promotion boost.",
}
NAME = {"Articles": "article", "Stores": "store"}
FORECASTS = Path(__file__).resolve().parent / "outputs" / "week3" / "week3_forecasts.parquet"
MODEL_NAMES = {"gradient_boosting": "Gradient boosting (Part 4, main model)",
               "gradient_boosting_tuned": "Gradient boosting, tuned (Bonus)",
               "linear_regression": "Linear regression (Part 3)", "best_baseline": "Best baseline (Part 2)"}
LINES = {"actual": "#2A78D6", "T+2": "#EDA100", "T+7": "#E87BA4", "tuned": "#008300"}     # readable in light and dark theme
HORIZON_TEXT = {"T+2": "forecast made 2 days before the day", "T+7": "forecast made 7 days before the day"}


@st.cache_data
def load_tables():
    # The three tables of the notebook (Part 4.2); nothing is recomputed here
    articles = pd.read_parquet(DATA / "dashboard_articles.parquet")
    stores = pd.read_parquet(DATA / "dashboard_stores.parquet")
    stores.index = stores.index.astype(str)
    store_articles = pd.read_parquet(DATA / "dashboard_store_articles.parquet")
    store_articles["STORE_ID"] = store_articles["STORE_ID"].astype(str)
    return articles, stores, store_articles


def fmt(value):
    # Numbers for people: thousands separators for big values, two decimals for small ones
    if isinstance(value, str):
        return value
    return f"{value:,.0f}" if abs(value) >= 100 or float(value).is_integer() else f"{value:,.2f}"


def cluster_map(data, method, labels, shown, focus, ring, find, names_on, level):
    # The PCA map: one trace per cluster; the focused cluster stays bright, the others fade
    fig = go.Figure()
    hover_columns = PROFILE[level][:4]
    for c in shown:
        part = data[data[method] == c]
        custom = part[[f"{method}_silhouette"] + hover_columns].to_numpy()
        hover = (f"<b>%{{text}}</b><br>{labels[c]}<br>silhouette %{{customdata[0]:.2f}}<br>"
                 + "<br>".join(f"{col}: %{{customdata[{i + 1}]:,.2f}}" for i, col in enumerate(hover_columns))
                 + "<extra></extra>")
        fig.add_trace(go.Scatter(
            x=part.pc1, y=part.pc2, mode="markers+text" if names_on else "markers", text=list(part.index),
            textposition="top center", textfont={"size": 11}, name=labels[c],
            marker={"color": COLORS[c], "symbol": SYMBOLS[c], "size": 14, "line": {"color": "white", "width": 1}},
            opacity=1.0 if focus in (0, c) else 0.2, customdata=custom, hovertemplate=hover))
    visible = data[data[method].isin(shown)]
    if ring:
        unsure = visible[~visible.same_type]
        fig.add_trace(go.Scatter(x=unsure.pc1, y=unsure.pc2, mode="markers", name="changes type between the methods",
                                 marker={"symbol": "circle-open", "size": 26, "color": "#8A8A8A", "line": {"width": 1.5}},
                                 hoverinfo="skip"))
    if find in visible.index:
        fig.add_annotation(x=visible.pc1[find], y=visible.pc2[find], text=f"<b>{find}</b>", showarrow=True, arrowhead=2,
                           ax=40, ay=-40, font={"size": 13, "color": "#111111"}, bgcolor="white")
    fig.update_layout(height=560, margin={"l": 10, "r": 10, "t": 10, "b": 10},       # colours follow the light or dark theme
                      legend={"orientation": "h", "y": -0.12, "x": 0},
                      xaxis={"title": "PCA axis 1"}, yaxis={"title": "PCA axis 2"})
    return fig


def bar_chart(values, color, title, unit_text=None, reference=None):
    # Horizontal bars, biggest at the top; optional markers for all members as a reference
    values = values.sort_values()
    fig = go.Figure(go.Bar(x=values.to_numpy(), y=list(values.index), orientation="h", marker_color=color,
                           name="this type", text=[fmt(v) for v in values], textposition="outside",
                           customdata=unit_text.reindex(values.index).to_numpy() if unit_text is not None else None,
                           hovertemplate="%{y}: %{x:,.0f} CZK" + ("<br>%{customdata}" if unit_text is not None else "")
                           + "<extra></extra>"))
    if reference is not None:
        fig.add_trace(go.Scatter(x=reference.reindex(values.index).to_numpy(), y=list(values.index), mode="markers",
                                 marker={"symbol": "line-ns", "size": 18, "line": {"width": 3, "color": "#8A8A8A"}},
                                 name="all stores", hovertemplate="all stores: %{x:,.0f} CZK<extra></extra>"))
    fig.update_layout(title={"text": title, "font": {"size": 14}}, height=max(260, 34 * len(values) + 90),
                      margin={"l": 10, "r": 40, "t": 40, "b": 10}, showlegend=reference is not None,
                      legend={"orientation": "h", "y": -0.15}, xaxis={"title": "CZK per day"})
    longest = max(values.max(), reference.reindex(values.index).max() if reference is not None else 0)
    fig.update_xaxes(range=[0, longest * 1.22])                                     # room for the value labels
    return fig


def types_view():
    # Week 2 view: the article and store types (unchanged)
    if not (DATA / "dashboard_articles.parquet").exists():
        st.error("The dashboard tables are missing. Run 01_weeks_1_to_3.ipynb first: Week 2, Part 4 saves them in outputs/week2.")
        st.stop()
    articles, stores, store_articles = load_tables()

    # ---- sidebar: every choice in one place
    st.sidebar.header("Choose")
    level = st.sidebar.radio("Level", ["Articles", "Stores"], key="level",
                             help="Articles: the fruit and vegetable articles. Stores: the stores with a full training year.")
    method_label = st.sidebar.radio("Method", list(METHODS), key="method",
                                    help="K-Means is the main clustering; hierarchical (Ward) is the check (notebook Part 3).")
    method = METHODS[method_label]
    data = articles if level == "Articles" else stores
    names = data.drop_duplicates(method).set_index(method)[f"{method}_name"].sort_index()
    labels = {c: f"{c}. {name}" for c, name in names.items()}
    focus = st.sidebar.selectbox("Focus on a cluster", [0] + list(labels), key=f"focus_{level}",
                                 format_func=lambda c: "All clusters" if c == 0 else labels[c],
                                 help="Highlights one type on the map and shows its profile and members.")
    shown = st.sidebar.multiselect("Show clusters", list(labels), default=list(labels), key=f"show_{level}",
                                   format_func=labels.get, help="Remove a type to hide it everywhere on the page.")
    find = st.sidebar.selectbox(f"Find {'an article' if level == 'Articles' else 'a store'}",
                                ["(none)"] + sorted(data.index), key=f"find_{level}")
    ring = st.sidebar.checkbox("Ring members that change type between the methods", value=True, key="ring")
    names_on = st.sidebar.checkbox("Show names on the map", value=level == "Articles", key=f"names_{level}")
    st.sidebar.caption("Training period June 2021 to February 2025. Internal Kaufland data: local use only.")

    # ---- headline
    st.title("Kaufland CZ: article and store types")
    st.caption(f"{level} grouped by {method_label} on how they sell (season, weekly rhythm, promotions, empty days; "
               f"for stores also size and catchment). The types are segments with soft borders, not hard categories.")
    selection = data[data[method].isin(shown)]
    if focus not in (0,) and focus not in shown:
        st.warning("The focused cluster is hidden. Add it under *Show clusters* or choose another focus.")
    members = selection if focus == 0 else selection[selection[method] == focus]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{level.lower()} shown", f"{len(selection)} of {len(data)}")
    c2.metric("clusters", len(labels))
    c3.metric("silhouette (average)", f"{data[f'{method}_silhouette'].mean():.2f}",
              help="How clearly the members belong to their type: 1 = clearly, 0 = at a border. About 0.2: soft borders.")
    c4.metric("same type, both methods", f"{int(data.same_type.sum())} of {len(data)}")

    # ---- map
    st.subheader("Where every member sits")
    st.plotly_chart(cluster_map(data, method, labels, shown, focus, ring, find, names_on, level), width="stretch",
                    key="map")
    st.caption(f"How to read the map: {AXES[level]} Hover over a point for its profile.")

    # ---- profile of the focused cluster (or of all clusters)
    st.subheader("Profile" if focus == 0 else f"Profile of {labels[focus]}")
    columns = PROFILE[level]
    if focus == 0 or focus not in shown:
        profile = selection.groupby(method)[columns].median()
        profile.insert(0, level.lower(), selection[method].value_counts())
        profile.index = [labels[c] for c in profile.index]
        profile.loc[f"all {level.lower()} (median)"] = [len(data)] + data[columns].median().tolist()
        st.dataframe(profile.map(fmt), width="stretch")
        st.caption("Median member of every type. Choose *Focus on a cluster* for its sales and top "
                   f"{'articles' if level == 'Articles' else 'articles of its stores'}.")
    else:
        left, right = st.columns([1.15, 1])
        with left:
            compare = pd.DataFrame({"this type (median)": members[columns].median(), f"all {level.lower()} (median)": data[columns].median()})
            st.dataframe(compare.map(fmt), width="stretch")
            if level == "Articles":
                st.metric("average daily sales of the median article", f"{members['sales per store-day (CZK)'].median():,.0f} CZK",
                          help="Per store and buyable day; CZK makes kg and pieces comparable.")
            else:
                st.metric("average daily sales of the median store",
                          f"{members['sales of the articles per open day (CZK)'].median():,.0f} CZK",
                          help="Sales of the articles per open day.")
        with right:
            if level == "Articles":
                sales = members["sales per store-day (CZK)"]
                unit_text = members.apply(lambda r: f"{r['average per store-day']:,.1f} {'kg' if r['unit'] == 'KG' else 'pieces'} per store-day", axis=1)
                st.plotly_chart(bar_chart(sales, COLORS[focus], "Top articles of this type: sales per store-day", unit_text),
                                width="stretch", key="top")
            else:
                in_type = store_articles[store_articles.STORE_ID.isin(members.index)]
                sales = in_type.groupby("article")["sales per open day (CZK)"].mean().nlargest(10)
                reference = store_articles.groupby("article")["sales per open day (CZK)"].mean()
                st.plotly_chart(bar_chart(sales, COLORS[focus], "Top 10 articles in these stores: sales per open day",
                                          reference=reference), width="stretch", key="top")

    # ---- members and download
    st.subheader("Members")
    table = members.reset_index().rename(columns={members.index.name or "index": NAME[level]})
    table = table[[NAME[level], "kmeans_name", "ward_name", "same_type", f"{method}_silhouette"] + columns]
    table = table.sort_values(f"{method}_silhouette", ascending=False).rename(
        columns={"kmeans_name": "K-Means type", "ward_name": "hierarchical type", "same_type": "same type in both",
                 f"{method}_silhouette": "silhouette"})
    table = table.round({c: 0 if "CZK" in c or "residents" in c else 2 for c in ["silhouette"] + columns})   # as on the screen
    st.dataframe(table, hide_index=True, width="stretch", key="members")
    file_name = f"{level.lower()}_{method}_{'all' if focus == 0 else f'cluster_{focus}'}.csv"
    st.download_button("Download this table as CSV", table.to_csv(index=False).encode("utf-8"), file_name=file_name,
                       mime="text/csv", key="download")

    # ---- comparison of the two methods
    with st.expander("Compare K-Means and hierarchical clustering"):
        k_labels = {c: f"{c}. {n}" for c, n in data.drop_duplicates("kmeans").set_index("kmeans")["kmeans_name"].items()}
        w_labels = {c: f"{c}. {n}" for c, n in data.drop_duplicates("ward").set_index("ward")["ward_name"].items()}
        st.dataframe(pd.crosstab(data.kmeans.map(k_labels), data.ward.map(w_labels), rownames=["K-Means"],
                                 colnames=["hierarchical"]), width="stretch")
        moved = data[~data.same_type]
        st.write(f"{len(moved)} {level.lower()} change type between the methods: "
                 + ", ".join(f"{i} ({r.kmeans_name} to {r.ward_name})" for i, r in moved.iterrows()) + ".")


@st.cache_data
def load_forecasts(modified):
    # Test-year actuals and forecasts of every model, saved by the notebook (Week 3, Part 5.1, tuned model in B.6);
    # `modified` is the file's time stamp, so the cache reloads the file after the notebook saved a new version
    return pd.read_parquet(FORECASTS)


def wmape(actual, forecast):
    # Total absolute error / total actual sales (the same formula as in the notebook, 2.1)
    return (actual - forecast).abs().sum() / actual.abs().sum()


def bias(actual, forecast):
    # Net error / (forecast + actual): above 0 too high on balance, below 0 too low
    return (forecast - actual).sum() / (forecast + actual).sum()


def forecast_chart(data, model, horizons, unit, tuned):
    # Actual sales against the T+2 and T+7 forecasts; optionally the tuned model as a second pair of lines
    fig = go.Figure(go.Scatter(x=data.DAY, y=data.actual, name="actual sales", mode="lines",
                               line={"color": LINES["actual"], "width": 2.6},
                               hovertemplate="%{x|%a %d %b %Y}<br>actual: %{y:,.0f} " + unit + "<extra></extra>"))
    for h in horizons:
        col = f"{model}_{h.replace('+', '')}"
        fig.add_trace(go.Scatter(x=data.DAY, y=data[col], name=f"forecast {h}", mode="lines",
                                 line={"color": LINES[h], "width": 1.8, "dash": "solid" if h == "T+2" else "dash"},
                                 hovertemplate=f"forecast {h}: %{{y:,.0f}} {unit}<extra></extra>"))
        if tuned:
            fig.add_trace(go.Scatter(x=data.DAY, y=data[f"gradient_boosting_tuned_{h.replace('+', '')}"],
                                     name=f"tuned {h}", mode="lines",
                                     line={"color": LINES["tuned"], "width": 1.5, "dash": "dot" if h == "T+2" else "dashdot"},
                                     hovertemplate=f"tuned {h}: %{{y:,.0f}} {unit}<extra></extra>"))
    fig.update_layout(height=470, margin={"l": 10, "r": 10, "t": 10, "b": 10}, hovermode="x unified",
                      legend={"orientation": "h", "y": -0.12, "x": 0}, yaxis={"title": f"{unit} per day, all stores"})
    return fig


def forecast_view():
    # Week 3 view: actual sales vs the T+2 and T+7 forecasts of one article over the test year
    if not FORECASTS.exists():
        st.error("The forecast file is missing. Run 01_weeks_1_to_3.ipynb first: Week 3, Part 5.1 saves "
                 "outputs/week3/week3_forecasts.parquet.")
        st.stop()
    forecasts = load_forecasts(FORECASTS.stat().st_mtime)
    models = [m for m in MODEL_NAMES if f"{m}_T2" in forecasts.columns]
    articles = forecasts.drop_duplicates("article").set_index("article")

    # ---- sidebar
    st.sidebar.header("Choose")
    article = st.sidebar.selectbox("Article", list(articles.index), key="fc_article",
                                   format_func=lambda a: f"{articles.label[a]} · {articles.week2_type[a]}",
                                   help="The five forecast articles, with their German name and Week 2 type.")
    model = st.sidebar.selectbox("Model", models, format_func=MODEL_NAMES.get, key="fc_model",
                                 help="Gradient boosting is the main model; the others are there to compare.")
    horizons = st.sidebar.multiselect("Horizons", ["T+2", "T+7"], default=["T+2", "T+7"], key="fc_horizons",
                                      help="T+2: forecast made 2 days ahead. T+7: made 7 days ahead.")
    data = forecasts[forecasts.article == article].sort_values("DAY")
    first, last = data.DAY.min().date(), data.DAY.max().date()
    start, end = st.sidebar.slider("Period", min_value=first, max_value=last, value=(first, last), format="DD MMM YYYY",
                                   key=f"fc_period_{article}", help="Zoom into part of the test year; the metrics follow.")
    tuned = False
    if "gradient_boosting_tuned" in models and model == "gradient_boosting":
        tuned = st.sidebar.checkbox("Compare with the tuned model (Bonus)", value=False, key="fc_tuned")
    st.sidebar.caption("Test year: business year 2025 (1 March 2025 to 28 February 2026). Days on which every store "
                       "was closed are left out. Internal Kaufland data: local use only.")

    shown = data[(data.DAY.dt.date >= start) & (data.DAY.dt.date <= end)]
    unit = articles.unit[article]

    # ---- headline and metrics
    st.title(f"Forecasts: {articles.label[article]}")
    st.caption(f"Total daily sales over all stores in {unit}, and the forecasts of {MODEL_NAMES[model].lower()}, made "
               f"from past sales only (univariate). Week 2 type: {articles.week2_type[article]}. "
               f"{len(shown)} days shown, {start:%d %b %Y} to {end:%d %b %Y}.")
    if not horizons:
        st.warning("Choose at least one horizon in the sidebar.")
        st.stop()
    cards = st.columns(2 * len(horizons))
    for i, h in enumerate(horizons):
        col, base = f"{model}_{h.replace('+', '')}", f"best_baseline_{h.replace('+', '')}"
        error, direction = wmape(shown.actual, shown[col]), bias(shown.actual, shown[col])
        delta = None if model == "best_baseline" else f"{(error - wmape(shown.actual, shown[base])) * 100:+.1f} pts vs best baseline"
        cards[2 * i].metric(f"WMAPE {h}", f"{error:.1%}", delta=delta, delta_color="inverse",
                            help=f"{HORIZON_TEXT[h]}. For every 100 {unit} sold, the forecast was off by "
                                 f"{error * 100:.0f} {unit} (too high and too low days added up). Lower is better.")
        cards[2 * i + 1].metric(f"BIAS {h}", f"{direction:+.1%}",
                                help="Above 0: too high on balance (ordering too much, risk of write-offs). Below 0: "
                                     "too low on balance (empty shelves). Near 0: the errors cancel out.")

    # ---- chart
    st.subheader("Actual sales and forecasts")
    st.plotly_chart(forecast_chart(shown, model, horizons, unit, tuned), width="stretch", key="fc_chart")
    st.caption("Hover over the chart to read every day. Peaks are mostly promotion days: a univariate model cannot "
               "know them in advance, so its forecasts miss the start of a peak and follow it with a delay "
               "(Week 4 adds the promotion calendar).")

    # ---- all models for this article, and the error by weekday
    left, right = st.columns([1.5, 1])
    with left:
        st.subheader("All models, same article and period")
        rows = []
        for m in models:
            row = {"model": MODEL_NAMES[m]}
            for h in horizons:
                c = f"{m}_{h.replace('+', '')}"
                row[f"WMAPE {h}"], row[f"BIAS {h}"] = wmape(shown.actual, shown[c]), bias(shown.actual, shown[c])
            rows.append(row)
        table = pd.DataFrame(rows).set_index("model")
        st.dataframe(table.style.format({c: "{:.1%}" if c.startswith("WMAPE") else "{:+.1%}" for c in table.columns}),
                     width="stretch")
    with right:
        st.subheader("Error by weekday")
        weekday = shown.assign(weekday=shown.DAY.dt.day_name().str[:3])
        order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        fig = go.Figure()
        for h in horizons:
            c = f"{model}_{h.replace('+', '')}"
            per_day = ((weekday[c] - weekday.actual).abs().groupby(weekday.weekday).sum()
                       / weekday.actual.abs().groupby(weekday.weekday).sum())       # WMAPE per weekday
            fig.add_trace(go.Bar(x=order, y=per_day.reindex(order).to_numpy(), name=h, marker_color=LINES[h],
                                 hovertemplate=f"{h} %{{x}}: WMAPE %{{y:.1%}}<extra></extra>"))
        fig.update_layout(height=300, margin={"l": 10, "r": 10, "t": 10, "b": 10}, barmode="group",
                          yaxis={"tickformat": ".0%", "title": "WMAPE"}, legend={"orientation": "h", "y": -0.2})
        st.plotly_chart(fig, width="stretch", key="fc_weekday")

    with st.expander("How to read WMAPE and BIAS"):
        st.markdown("- **WMAPE**: how far off the forecast is, compared with what was sold. 20% means: for every 100 kg "
                    "sold, the forecast was off by 20 kg, adding up the days it was too high and too low.\n"
                    "- **BIAS**: the direction. +10%: too high on balance (write-offs); -10%: too low on balance "
                    "(empty shelves). A small BIAS with a large WMAPE means big misses in both directions.\n"
                    "- Both are recalculated for the article, model and period chosen in the sidebar.")

    # ---- download
    export = shown[["DAY", "actual"] + [f"{model}_{h.replace('+', '')}" for h in horizons]].copy()
    export.columns = ["day", "actual"] + [f"forecast {h} ({model})" for h in horizons]
    if tuned:
        for h in horizons:
            export[f"forecast {h} (gradient_boosting_tuned)"] = shown[f"gradient_boosting_tuned_{h.replace('+', '')}"].to_numpy()
    export["day"] = export.day.dt.date
    st.download_button("Download the shown forecasts as CSV", export.round(1).to_csv(index=False).encode("utf-8"),
                       file_name=f"forecast_{article}_{model}_{start:%Y%m%d}_{end:%Y%m%d}.csv", mime="text/csv",
                       key="fc_download")


WEEK4 = Path(__file__).resolve().parent / "outputs" / "week4"
STORE_FILES = {"forecasts": WEEK4 / "week4_forecasts.parquet", "importance": WEEK4 / "week4_importance.parquet"}
ALT_FILE = WEEK4 / "week4_per_article_forecasts.parquet"            # comparison: the per-article pooled model (optional)
STORE_LINES = {"actual": "#2A78D6", "forecast": "#E8590C", "baseline": "#8A8F98", "global": "#008300"}  # light and dark
GROUP_TEXT = {"promotion": "promotion plan", "level": "store's recent level", "rolling": "rolling averages and spread",
              "chain": "sales of the whole chain", "weekday": "weekday", "price": "price", "closures": "closed days",
              "recent": "sales of the last days", "christmas_easter": "Christmas and Easter", "season": "time of year",
              "year_ago": "sales a year ago", "payday": "payday", "same_weekday": "same weekday in earlier weeks",
              "other_promotions": "other articles on promotion", "school_holidays": "school holidays"}


@st.cache_data
def load_store_files(modified):
    # Test-window actuals and T+3 forecasts of the 15 combinations, and the importance of each group of information;
    # `modified` is the newest time stamp of the two files, so the cache reloads after the notebook saved new ones
    forecasts = pd.read_parquet(STORE_FILES["forecasts"])
    if ALT_FILE.exists():                                     # the comparison file: per-article forecasts next to the main ones
        forecasts = forecasts.merge(pd.read_parquet(ALT_FILE), on=["article", "store", "DAY"], how="left")
    importance = pd.read_parquet(STORE_FILES["importance"])
    types = pd.read_parquet(DATA / "store_clusters.parquet")["kmeans_name"]
    return forecasts, importance, types


def promotion_runs(data):
    # First and last day of every run of promotion days, to shade them in the chart
    flag = data.is_promo.to_numpy()
    days = data.DAY.to_numpy()
    runs, start = [], None
    for i, f in enumerate(flag):
        if f and start is None:
            start = days[i]
        if start is not None and (not f or i == len(flag) - 1):
            runs.append((start, days[i] if f else days[i - 1]))
            start = None
    return runs


def store_chart(data, unit, show_baseline, show_promos, show_alt=False):
    # Actual sales against the T+3 forecast (and the best baseline) of one article in one store
    fig = go.Figure()
    if show_promos:
        for first, last in promotion_runs(data):
            fig.add_vrect(x0=pd.Timestamp(first) - pd.Timedelta(hours=12), x1=pd.Timestamp(last) + pd.Timedelta(hours=12),
                          fillcolor="#EDA100", opacity=0.18, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=data.DAY, y=data.actual, name="actual sales", mode="lines",
                             line={"color": STORE_LINES["actual"], "width": 2.4},
                             hovertemplate="%{x|%a %d %b %Y}<br>actual: %{y:,.0f} " + unit + "<extra></extra>"))
    fig.add_trace(go.Scatter(x=data.DAY, y=data.forecast, name="forecast T+3", mode="lines",
                             line={"color": STORE_LINES["forecast"], "width": 2},
                             hovertemplate="forecast T+3: %{y:,.0f} " + unit + "<extra></extra>"))
    if show_alt:
        fig.add_trace(go.Scatter(x=data.DAY, y=data.forecast_per_article, name="per-article model T+3", mode="lines",
                                 line={"color": STORE_LINES["global"], "width": 1.8, "dash": "dash"},
                                 hovertemplate="per-article model: %{y:,.0f} " + unit + "<extra></extra>"))
    if show_baseline:
        fig.add_trace(go.Scatter(x=data.DAY, y=data.baseline, name=f"best baseline ({data.baseline_name.iloc[0]})",
                                 mode="lines", line={"color": STORE_LINES["baseline"], "width": 1.4, "dash": "dot"},
                                 hovertemplate="baseline: %{y:,.0f} " + unit + "<extra></extra>"))
    if show_promos:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="promotion days (shaded)",
                                 marker={"color": "#EDA100", "size": 12, "symbol": "square", "opacity": 0.5}))
    fig.update_layout(height=450, margin={"l": 10, "r": 10, "t": 10, "b": 10}, hovermode="x unified",
                      legend={"orientation": "h", "y": -0.12, "x": 0}, yaxis={"title": f"{unit} per day, this store"})
    return fig


def importance_chart(values):
    # Horizontal bars: how much worse the test WMAPE gets when one group of information is shuffled
    values = values.sort_values()
    fig = go.Figure(go.Bar(x=values.to_numpy(), y=[GROUP_TEXT.get(g, g) for g in values.index], orientation="h",
                           marker_color=["#E8590C" if v >= values.max() / 4 else "#8A8F98" for v in values],
                           hovertemplate="%{y}: +%{x:.1f} points of WMAPE when shuffled<extra></extra>"))
    fig.update_layout(height=420, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      xaxis={"title": "WMAPE rise when shuffled (points)"})
    return fig


def store_forecast_view():
    # Week 4 view: one article in one store, actual sales against the T+3 forecast over the test window
    missing = [p.name for p in STORE_FILES.values() if not p.exists()]
    if missing:
        st.error(f"Missing: {', '.join(missing)}. Run 02_week4_store_forecasts.ipynb first (it saves them in 2.9 and 3.7).")
        st.stop()
    forecasts, importance, types = load_store_files(max(p.stat().st_mtime for p in STORE_FILES.values()))

    # ---- sidebar
    st.sidebar.header("Choose")
    articles = sorted(forecasts.article.unique())
    article = st.sidebar.selectbox("Article", articles, key="st_article", format_func=str.capitalize,
                                   help="Bananas and oranges are given by the task; pineapple is the third article.")
    stores = sorted(forecasts.store.unique())
    store = st.sidebar.selectbox("Store", stores, key="st_store",
                                 format_func=lambda s: f"{s} · {types.get(s, 'new store')}",
                                 help="The five stores of the task, with their Week 2 store type.")
    data = forecasts[(forecasts.article == article) & (forecasts.store == store)].sort_values("DAY")
    first, last = data.DAY.min().date(), data.DAY.max().date()
    start, end = st.sidebar.slider("Period", min_value=first, max_value=last, value=(first, last), format="DD MMM YYYY",
                                   key=f"st_period_{article}_{store}", help="Zoom into part of the test window; the "
                                                                            "metrics follow.")
    show_baseline = st.sidebar.checkbox("Show the best baseline", value=True, key="st_baseline")
    show_promos = st.sidebar.checkbox("Shade promotion days", value=True, key="st_promos")
    has_alt = "forecast_per_article" in data and data.forecast_per_article.notna().all()
    show_alt = has_alt and st.sidebar.checkbox(
        "Compare with the per-article model", value=False, key="st_global",
        help="The main forecasts come from one model per Week 2 article type (Bonus). The comparison: one pooled model "
             "per article over all stores.")
    st.sidebar.caption("Test window: 1 March 2025 to 28 February 2026 (the test year of Week 3), the same for all 15 "
                       "combinations. One store opened just before the test year and is forecast as a new store. Days on "
                       "which the store was closed are left out. Internal Kaufland data: local use only.")

    shown = data[(data.DAY.dt.date >= start) & (data.DAY.dt.date <= end)]
    unit = "kg" if data.unit.iloc[0].upper() == "KG" else "pieces"
    model = data.model.iloc[0] if "model" in data else "local"

    # ---- headline and metrics
    st.title(f"Store forecasts: {article.capitalize()} in store {store}")
    st.caption(f"Daily sales in this store in {unit}, and the forecast made 3 days before each day (T+3), which also "
               f"reads the promotion plan, prices and the calendar. Model: {model}. "
               f"Store type: {types.get(store, 'new store')}. {len(shown)} days shown, "
               f"{start:%d %b %Y} to {end:%d %b %Y}.")
    if shown.empty:
        st.warning("No days in the chosen period.")
        st.stop()
    error, direction = wmape(shown.actual, shown.forecast), bias(shown.actual, shown.forecast)
    base_error = wmape(shown.actual, shown.baseline)
    promo = shown[shown.is_promo == 1]
    cards = st.columns(4)
    cards[0].metric("WMAPE T+3", f"{error:.1%}", delta=f"{(error - base_error) * 100:+.1f} pts vs best baseline",
                    delta_color="inverse", help=f"For every 100 {unit} sold, the forecast was off by {error * 100:.0f} "
                                                f"{unit} (too high and too low days added up). Lower is better.")
    cards[1].metric("BIAS T+3", f"{direction:+.1%}",
                    help="Above 0: too high on balance (risk of write-offs). Below 0: too low on balance (risk of "
                         "empty shelves). Near 0: the errors cancel out.")
    cards[2].metric("WMAPE of the best baseline", f"{base_error:.1%}",
                    help=f"The best simple rule for this combination: {data.baseline_name.iloc[0]}.")
    cards[3].metric("WMAPE on promotion days", f"{wmape(promo.actual, promo.forecast):.1%}" if len(promo) else "none",
                    help=f"{len(promo)} promotion days in the chosen period.")

    # ---- chart
    st.subheader("Actual sales and the T+3 forecast")
    if show_alt:
        g_error, g_direction = wmape(shown.actual, shown.forecast_per_article), bias(shown.actual, shown.forecast_per_article)
        gcards = st.columns(4)
        gcards[0].metric("WMAPE, per-article model", f"{g_error:.1%}", delta=f"{(g_error - error) * 100:+.1f} pts vs main model",
                         delta_color="inverse", help="One pooled model per article over all stores.")
        gcards[1].metric("BIAS, per-article model", f"{g_direction:+.1%}")
    st.plotly_chart(store_chart(shown, unit, show_baseline, show_promos, show_alt), width="stretch", key="st_chart")
    st.caption("Hover over the chart to read every day. Shaded days are promotion days: the model knows them in "
               "advance, so it can follow the peaks that the baseline only copies a few days later.")

    # ---- feature importance and the other stores
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("What the model relies on")
        values = importance[(importance.article == article) & (importance.store == store)].set_index("group")
        st.plotly_chart(importance_chart(values.wmape_rise_points.dropna()), width="stretch", key="st_importance")
        st.caption("Each bar: how much worse the forecast gets on the test window when one group of information is "
                   "shuffled (its link to the sales is broken). A long bar means the model depends on that group. "
                   "This shows what the model uses, not what causes the sales.")
    with right:
        st.subheader(f"{article.capitalize()} in all five stores")
        rows = []
        for s, g in forecasts[forecasts.article == article].groupby("store"):
            g = g[(g.DAY.dt.date >= start) & (g.DAY.dt.date <= end)]
            rows.append({"store": f"{s}{' (shown)' if s == store else ''}", "WMAPE": wmape(g.actual, g.forecast),
                         "BIAS": bias(g.actual, g.forecast), "best baseline": wmape(g.actual, g.baseline)})
        st.dataframe(pd.DataFrame(rows).set_index("store").style.format(
            {"WMAPE": "{:.1%}", "BIAS": "{:+.1%}", "best baseline": "{:.1%}"}), width="stretch")
        st.caption("Same article and period in every store. A store that opened just before the test year is forecast "
                   "with a model of the other stores and its own sales as soon as they are known.")

    with st.expander("How to read WMAPE and BIAS"):
        st.markdown("- **WMAPE**: how far off the forecast is, compared with what was sold. 30% means: for every 100 "
                    "pieces sold, the forecast was off by 30, adding up the days it was too high and too low.\n"
                    "- **BIAS**: the direction. +10%: too high on balance (write-offs); -10%: too low on balance "
                    "(empty shelves).\n"
                    "- **T+3**: each forecast was made 3 days before the day, with what was known then.\n"
                    "- All numbers are recalculated for the article, store and period chosen in the sidebar.")

    # ---- download
    export = shown[["DAY", "actual", "forecast", "baseline", "is_promo"]].copy()
    export.columns = ["day", f"actual ({unit})", f"forecast T+3 ({unit})", f"best baseline ({unit})", "promotion day"]
    if show_alt:
        export[f"per-article model T+3 ({unit})"] = shown.forecast_per_article.to_numpy()
    export["day"] = export.day.dt.date
    st.download_button("Download the shown forecasts as CSV", export.round(1).to_csv(index=False).encode("utf-8"),
                       file_name=f"store_forecast_{article}_{store}_{start:%Y%m%d}_{end:%Y%m%d}.csv", mime="text/csv",
                       key="st_download")


REPO = Path(__file__).resolve().parent
WEEK5 = REPO / "outputs" / "week5"
MODEL_FILE = WEEK5 / "models" / "week4_global_models.joblib"      # saved by 03_week5_deployment_monitoring.ipynb, 1.1
LIVE_LINES = {"actual": "#2A78D6", "forecast": "#E8590C", "baseline": "#8A8F98", "next": "#C2255C"}


@st.cache_resource
def load_models(modified):
    # The two global models of Week 4 and the code tables of the pipeline; `modified` reloads after a new save
    import sys

    import joblib
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import forecast_pipeline                                   # noqa: F401  (the saved models are objects of this module)
    bundle = joblib.load(MODEL_FILE)
    bundle["context"].data_file = str(DATA / "kaufland_daily.parquet")   # read the data from this computer's folder
    return bundle


@st.cache_data(show_spinner=False)
def live_rows(article, store, modified):
    # Every day of one combination with the Week 4 features (computed now, from the daily data)
    import forecast_pipeline as fp
    return fp.series_rows(load_models(modified)["context"], article, store)


def live_chart(past, upcoming, today, unit, show_baseline, show_promos):
    # Past days: actual sales and the T+3 forecast made 3 days before each day. After "today": the next 3 days
    fig = go.Figure()
    if show_promos:
        for first, last in promotion_runs(pd.concat([past, upcoming])):
            fig.add_vrect(x0=pd.Timestamp(first) - pd.Timedelta(hours=12), x1=pd.Timestamp(last) + pd.Timedelta(hours=12),
                          fillcolor="#EDA100", opacity=0.18, line_width=0, layer="below")
    fig.add_vline(x=pd.Timestamp(today) + pd.Timedelta(hours=12), line={"color": "#8A8F98", "width": 1, "dash": "dot"})
    fig.add_trace(go.Scatter(x=past.DAY, y=past.actual, name="actual sales", mode="lines",
                             line={"color": LIVE_LINES["actual"], "width": 2.4},
                             hovertemplate="%{x|%a %d %b %Y}<br>actual: %{y:,.0f} " + unit + "<extra></extra>"))
    fig.add_trace(go.Scatter(x=past.DAY, y=past.forecast, name="forecast T+3", mode="lines",
                             line={"color": LIVE_LINES["forecast"], "width": 2},
                             hovertemplate="forecast T+3: %{y:,.0f} " + unit + "<extra></extra>"))
    if show_baseline:
        fig.add_trace(go.Scatter(x=past.DAY, y=past.baseline, name="same-weekday average (baseline)", mode="lines",
                                 line={"color": LIVE_LINES["baseline"], "width": 1.4, "dash": "dot"},
                                 hovertemplate="baseline: %{y:,.0f} " + unit + "<extra></extra>"))
    if len(upcoming):
        fig.add_trace(go.Scatter(x=upcoming.DAY, y=upcoming.forecast, name="next 3 days: forecast", mode="lines+markers",
                                 line={"color": LIVE_LINES["next"], "width": 2.4}, marker={"size": 9},
                                 hovertemplate="next days, forecast: %{y:,.0f} " + unit + "<extra></extra>"))
        fig.add_trace(go.Scatter(x=upcoming.DAY, y=upcoming.actual, name="next 3 days: actual (known later)",
                                 mode="markers", marker={"color": LIVE_LINES["actual"], "size": 9, "symbol": "circle-open",
                                                         "line": {"width": 2}},
                                 hovertemplate="actual (known later): %{y:,.0f} " + unit + "<extra></extra>"))
    if show_promos:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="promotion days (shaded)",
                                 marker={"color": "#EDA100", "size": 12, "symbol": "square", "opacity": 0.5}))
    fig.update_layout(height=450, margin={"l": 10, "r": 10, "t": 10, "b": 10}, hovermode="x unified",
                      legend={"orientation": "h", "y": -0.12, "x": 0}, yaxis={"title": f"{unit} per day, this store"})
    return fig


DRIFT_FILES = {"scores": WEEK5 / "week5_drift.parquet",
               "thresholds": WEEK5 / "week5_drift_thresholds.parquet"}   # 03_week5_deployment_monitoring.ipynb, 2.6
DRIFT_INPUTS = {   # input: (name for planners, check), as in drift.py
    "discount": ("Discount depth", "share of days outside the range of the last year"),
    "price_rel": ("Price vs its usual level", "share of days outside the range of the last year"),
    "n_other_promo": ("Other articles on promotion", "share of days outside the range of the last year"),
    "relative_sales": ("Daily ups and downs of sales", "PSI against the last year"),
    "log_level": ("Sales level vs a year ago", "level change, ln(now / a year ago)"),
}
DRIFT_COLORS = {"OK": "#2F9E44", "watch": "#EDA100", "alert": "#E03131", "no data": "#8A8F98"}
DRIFT_SYMBOLS = {"OK": "✓", "watch": "!", "alert": "✕", "no data": "–"}
DRIFT_ACTIONS = {   # what a planner can do when an input moves
    "discount": "check the promotion plan before ordering: the model has not learned discounts like these",
    "price_rel": "check the prices before ordering: the model has not learned prices like these",
    "n_other_promo": "check the leaflet: an unusual number of other articles on promotion can pull sales away",
    "relative_sales": "daily sales are harder to predict: compare the last days' forecasts with what was sold",
    "log_level": "the store sells at a new level: watch the forecast error of the last weeks (the monthly retraining "
                 "learns the new level)",
}
DRIFT_MAX_WEEKS = 16                     # the grid shows at most the last 16 weeks


@st.cache_data
def load_drift(modified):
    # Weekly drift scores and status of every article and store, and the thresholds per article, store and input
    return pd.read_parquet(DRIFT_FILES["scores"]), pd.read_parquet(DRIFT_FILES["thresholds"])


def drift_reason(column, latest, rows):
    # One plain sentence: what is unusual about this input in the latest window
    days = int(latest.current_days)
    unusual = int(round(latest[column] * days)) if pd.notna(latest[column]) else 0
    if column == "discount":
        return f"discounts outside the range of the last year on {unusual} of {days} days"
    if column == "price_rel":
        return f"prices outside their usual range on {unusual} of {days} days"
    if column == "n_other_promo":
        return f"an unusual number of other articles on promotion on {unusual} of {days} days"
    if column == "relative_sales":
        return "daily sales swing around their usual level differently than in the last year"
    end = latest.window_end                                      # sales level: direction from the series itself
    now = rows[rows.DAY.between(end - pd.Timedelta(days=27), end)].log_level.mean()
    before = rows[rows.DAY.between(end - pd.Timedelta(days=27 + 364), end - pd.Timedelta(days=364))].log_level.mean()
    if pd.isna(now) or pd.isna(before):
        return "the sales level is far from the same 4 weeks a year ago"
    change = np.expm1(now - before)
    return f"sales are {abs(change):.0%} {'higher' if change > 0 else 'lower'} than in the same 4 weeks a year ago"


def drift_grid(shown, ratios):
    # Input x week grid: colour and symbol per status, so it reads without colour too
    weeks = [f"{d:%d %b}" for d in shown.window_end]
    codes = {"no data": 0, "OK": 1, "watch": 2, "alert": 3}
    statuses = [[shown[f"{c}_status"].iloc[i] for i in range(len(shown))] for c in DRIFT_INPUTS]
    scale = [[0, DRIFT_COLORS["no data"]], [1 / 6, DRIFT_COLORS["no data"]], [1 / 6, DRIFT_COLORS["OK"]],
             [1 / 2, DRIFT_COLORS["OK"]], [1 / 2, DRIFT_COLORS["watch"]], [5 / 6, DRIFT_COLORS["watch"]],
             [5 / 6, DRIFT_COLORS["alert"]], [1, DRIFT_COLORS["alert"]]]
    first_days = [f"{d - pd.Timedelta(days=27):%d %b} to {d:%d %b %Y}" for d in shown.window_end]
    custom = [[[first_days[i], s, "-" if pd.isna(r) else f"{r:.0%}"] for i, (s, r) in enumerate(zip(row_s, row_r))]
              for row_s, row_r in zip(statuses, ratios)]
    fig = go.Figure(go.Heatmap(
        z=[[codes[s] for s in row] for row in statuses], x=weeks, y=[v[0] for v in DRIFT_INPUTS.values()],
        zmin=0, zmax=3, colorscale=scale, showscale=False, xgap=3, ygap=3,
        text=[[DRIFT_SYMBOLS[s] for s in row] for row in statuses], texttemplate="%{text}",
        textfont={"size": 15, "color": "#FFFFFF"}, customdata=custom,
        hovertemplate="%{y}<br>%{customdata[0]}<br>status: %{customdata[1]}<br>%{customdata[2]} of the way to the "
                      "alert line<extra></extra>"))
    fig.update_layout(height=230, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      yaxis={"autorange": "reversed"}, xaxis={"type": "category", "side": "bottom", "tickangle": 0})
    return fig


def drift_bars(latest, th):
    # How close each input is to its alarm: the score divided by its own alert threshold (100% = alert line)
    names, ratios, watch_marks, colors, labels = [], [], [], [], []
    for c, (name, _) in DRIFT_INPUTS.items():
        alert, watch, value = th.alert.get(c), th.watch.get(c), latest[c]
        ratio = value / alert if pd.notna(value) and alert else np.nan
        names.append(name)
        ratios.append(0 if pd.isna(ratio) else min(ratio, 2.0))            # longer bars are cut at 200%
        watch_marks.append(watch / alert if alert else np.nan)
        colors.append(DRIFT_COLORS[latest[f"{c}_status"]])
        labels.append("no data" if pd.isna(ratio) else f"{ratio:.0%}")
    fig = go.Figure(go.Bar(x=ratios, y=names, orientation="h", marker={"color": colors}, text=labels,
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text} of the alert line<extra></extra>"))
    fig.add_trace(go.Scatter(x=watch_marks, y=names, mode="markers", name="watch line",
                             marker={"symbol": "line-ns", "size": 22, "line": {"width": 2, "color": DRIFT_COLORS["watch"]}},
                             hovertemplate="%{y}: watch from %{x:.0%} of the alert line<extra></extra>"))
    fig.add_vline(x=1, line={"color": DRIFT_COLORS["alert"], "width": 2, "dash": "dash"})
    fig.add_annotation(x=1, y=1.0, yref="paper", text="alert line", showarrow=False, font={"size": 11},
                       xanchor="left", yanchor="bottom")
    fig.update_layout(height=230, margin={"l": 10, "r": 40, "t": 25, "b": 10}, showlegend=False,
                      xaxis={"range": [0, 2.3], "tickformat": ".0%", "tickvals": [0, 0.5, 1, 1.5, 2], "tickangle": 0},
                      yaxis={"autorange": "reversed"})
    return fig


def drift_section(article, store, today, past, rows):
    # Drift check (Part 2) for the latest 28-day window ending on or before today: a banner in plain words, then
    # which input moved and since when, how close each input is to its alarm, and whether other stores moved too
    if not all(p.exists() for p in DRIFT_FILES.values()):
        st.info("Drift check not available: run 03_week5_deployment_monitoring.ipynb, Part 2 (it saves week5_drift.parquet).")
        return
    scores, thresholds = load_drift(max(p.stat().st_mtime for p in DRIFT_FILES.values()))
    mine = scores[(scores.article == article) & (scores.store == store) & (scores.window_end <= today)]
    if mine.empty or mine.iloc[-1].status == "no data":
        st.info("Drift check: no result for this day (it needs 28 days and a year of history before them).")
        return
    latest = mine.iloc[-1]
    window = f"{latest.window_end - pd.Timedelta(days=27):%d %b} to {latest.window_end:%d %b %Y}"
    moved = [c for c in DRIFT_INPUTS if latest[f"{c}_status"] in ("watch", "alert")]
    moved.sort(key=lambda c: latest[f"{c}_status"] != "alert")                # alerts first

    article_scores = scores[(scores.article == article) & (scores.status != "no data")]
    weekly_share = article_scores.groupby("window_end").status.apply(lambda s: (s == "alert").mean())
    normal_share = weekly_share[weekly_share.index.to_series().between("2023-03-01", "2025-02-28")].mean()
    share_now = weekly_share.get(latest.window_end, np.nan)

    # ---- the banner: what, why, what to do
    if moved:
        reasons = "; ".join(f"{DRIFT_SYMBOLS[latest[f'{c}_status']]} {drift_reason(c, latest, rows)}" for c in moved)
        actions = " ".join(f"- {DRIFT_ACTIONS[c].capitalize()}.\n" for c in moved)
        text = (f"**Drift check, {window}: {latest.status.upper()}.** Unusual against the last year: {reasons}.\n\n"
                f"**What to do:**\n{actions}")
    else:
        text = (f"**Drift check, {window}: OK.** All watched inputs are within what this article and store showed in "
                "the last year. No action needed.")
    text += (f"\n\n**Other stores:** {share_now:.0%} of the stores selling {article} are in alert this week (usually "
             f"{normal_share:.0%}). " + ("Many stores at once: a chain-wide change, such as a campaign, rather than "
                                         "this store." if share_now >= max(2 * normal_share, 0.15) else ""))
    {"OK": st.success, "watch": st.warning, "alert": st.error}[latest.status](text)

    # ---- details
    th = thresholds[(thresholds.article == article) & (thresholds.store == store)].set_index("input")
    with st.expander("Drift details: which input moved, since when, and how close to the alarm",
                     expanded=latest.status != "OK"):
        overview, other_stores, technical = st.tabs(["Overview", "Other stores", "Technical details"])
        shown = mine[mine.window_end >= past.DAY.min()].tail(DRIFT_MAX_WEEKS)
        if shown.empty:
            shown = mine.tail(1)
        ratios = [[(r[c] / th.alert.get(c)) if pd.notna(r[c]) and th.alert.get(c) else np.nan
                   for _, r in shown.iterrows()] for c in DRIFT_INPUTS]
        with overview:
            st.markdown("**Which input moved, and since when**")
            st.caption("Each column: the 28 days up to that Sunday. ✓ OK · ! watch · ✕ alert · – no data. A row of ✕ "
                       "is a lasting change; a single ✕ can be a blip.")
            st.plotly_chart(drift_grid(shown, ratios), width="stretch", key="lv_drift_grid",
                            config={"displayModeBar": False})
            st.markdown("**How close to the alarm, latest 28 days**")
            st.caption("Each input's score divided by its own alert threshold, so every input is on the same scale: "
                       "the orange tick is the watch line, the dashed red line (100%) the alert line.")
            st.plotly_chart(drift_bars(latest, th), width="stretch", key="lv_drift_bars",
                            config={"displayModeBar": False})
        with other_stores:
            recent = weekly_share[(weekly_share.index >= shown.window_end.min()) & (weekly_share.index <= latest.window_end)]
            fig = go.Figure(go.Scatter(x=recent.index, y=recent.values, mode="lines+markers", name="this article",
                                       line={"color": DRIFT_COLORS["alert"], "width": 2},
                                       hovertemplate="28 days to %{x|%d %b %Y}: %{y:.0%} of the stores in alert"
                                                     "<extra></extra>"))
            fig.add_hline(y=normal_share, line={"color": "#8A8F98", "dash": "dot"},
                          annotation_text=f"usual: {normal_share:.0%}", annotation_position="top left")
            fig.update_layout(height=220, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                              yaxis={"tickformat": ".0%", "rangemode": "tozero"})
            st.markdown(f"**Share of the stores selling {article} in alert, per week**")
            st.plotly_chart(fig, width="stretch", key="lv_drift_stores",
                            config={"displayModeBar": False})
            st.caption("If many stores are in alert at the same time, the change is chain-wide (a campaign, a price "
                       "change); if only this store is, look at this store. Usual = the mean of two normal years "
                       "(March 2023 to February 2025).")
        with technical:
            table = pd.DataFrame([{"input": DRIFT_INPUTS[c][0], "check": DRIFT_INPUTS[c][1], "score": latest[c],
                                   "watch above": th.watch.get(c), "alert above": th.alert.get(c),
                                   "status": latest[f"{c}_status"]} for c in DRIFT_INPUTS])
            st.dataframe(table.style.format({"score": "{:.3f}", "watch above": "{:.3f}", "alert above": "{:.3f}"},
                                            na_rep="-")
                         .map(lambda v: f"color: {DRIFT_COLORS.get(v)}; font-weight: 600" if v in DRIFT_COLORS else "",
                              subset=["status"]), hide_index=True, width="stretch")
            st.caption("Each week, the last 28 days are compared with the 365 days before them (the sales level: with "
                       "the same 28 days a year earlier). Thresholds are set per article and store on two normal years "
                       "(March 2023 to February 2025): watch above what was seen in 5% of the weeks, alert above 1%, "
                       "never below a standard minimum; a store or article without those years (e.g. a new store) uses "
                       "the typical thresholds of its article type. A drift alert means the data is unusual, not that "
                       "the forecast is wrong.")


def live_forecast_view():
    # Week 5 view: load the saved Week 4 models and forecast one article in one store now, for the chosen days
    if not MODEL_FILE.exists():
        st.error("The saved models are missing. Run 03_week5_deployment_monitoring.ipynb first: Part 1.1 saves "
                 "outputs/week5/models/week4_global_models.joblib.")
        st.stop()
    modified = MODEL_FILE.stat().st_mtime
    bundle = load_models(modified)
    context, models, meta = bundle["context"], bundle["models"], bundle["meta"]
    types = pd.read_parquet(DATA / "store_clusters.parquet")["kmeans_name"]
    tested = set(map(tuple, meta["week4_combinations"]))

    # ---- sidebar
    st.sidebar.header("Choose")
    article = st.sidebar.selectbox(
        "Article", context.all_articles, index=context.all_articles.index("bananas"), key="lv_article",
        format_func=lambda a: f"{a.capitalize()} · {context.type_of[a]}",
        help="Every article the two global models were trained on. Bananas, oranges and pineapple are the Week 4 "
             "articles.")
    store = st.sidebar.selectbox(
        "Store", context.all_stores, index=0, key="lv_store",
        format_func=lambda s: f"{s} · {types.get(s, 'new store')}" + (" · Week 4" if (article, s) in tested else ""),
        help="All stores. 'Week 4' marks the 15 combinations tested in Week 4.")
    with st.spinner("Computing the features and the forecasts ..."):
        rows = live_rows(article, store, modified)
        rows = rows[rows.forecastable].copy()
        if rows.empty:
            st.warning("This article is not sold in this store (or has too little history to forecast).")
            st.stop()
        rows["forecast"] = models[context.type_of[article]].predict(rows)
    rows = rows.rename(columns={"target": "actual"})
    rows["baseline"] = rows.mean_same_wd                      # the same-weekday average of the last 4 weeks
    first, last = rows.DAY.min().date(), rows.DAY.max().date()
    default_today = min(max(pd.Timestamp("2025-06-30").date(), first), last)
    today = st.sidebar.date_input("Today (forecast date)", value=default_today, min_value=first, max_value=last,
                                  key="lv_today", format="DD.MM.YYYY",
                                  help="Pretend it is this day: the view forecasts the next 3 days with what is known "
                                       "today, and shows how the forecasts of the weeks before did.")
    weeks = st.sidebar.slider("Weeks before today", min_value=2, max_value=52, value=8, key="lv_weeks",
                              help="How much of the past to show next to the next 3 days; the metrics follow.")
    show_baseline = st.sidebar.checkbox("Show the same-weekday average", value=False, key="lv_baseline")
    show_promos = st.sidebar.checkbox("Shade promotion days", value=True, key="lv_promos")
    st.sidebar.caption(f"Models: {meta['model']}, trained on {meta['train_start']} to {meta['train_end']} (all "
                       "stores). Days after that are new to the models. Internal Kaufland data: local use only.")

    today = pd.Timestamp(today)
    past = rows[(rows.DAY > today - pd.Timedelta(weeks=weeks)) & (rows.DAY <= today)]
    upcoming = rows[(rows.DAY > today) & (rows.DAY <= today + pd.Timedelta(days=3))]
    scored = past[past.actual.notna()]
    unit = "kg" if context.units[article].upper() == "KG" else "pieces"

    # ---- headline and metrics
    st.title(f"Live forecasts: {article.capitalize()} in store {store}")
    st.caption(f"The saved Week 4 model computes these forecasts now: for every day it reads only what was known 3 days "
               f"before (sales, the promotion plan, prices, the calendar). Today = {today:%a %d %b %Y}; "
               f"{len(scored)} past days shown, {weeks} weeks.")
    if scored.empty:
        st.warning("No past days with sales in the chosen weeks.")
        st.stop()
    error, direction = wmape(scored.actual, scored.forecast), bias(scored.actual, scored.forecast)
    base_error = wmape(scored.actual, scored.baseline)
    cards = st.columns(4)
    cards[0].metric("WMAPE T+3, shown days", f"{error:.1%}", delta=f"{(error - base_error) * 100:+.1f} pts vs baseline",
                    delta_color="inverse", help=f"For every 100 {unit} sold, the forecast was off by {error * 100:.0f} "
                                                f"{unit} (too high and too low days added up). Lower is better.")
    cards[1].metric("BIAS T+3, shown days", f"{direction:+.1%}",
                    help="Above 0: too high on balance (risk of write-offs). Below 0: too low on balance (risk of empty "
                         "shelves). Near 0: the errors cancel out.")
    cards[2].metric("WMAPE of the same-weekday average", f"{base_error:.1%}",
                    help="The simple rule: the average of the same weekday in the last 4 weeks.")
    cards[3].metric(f"Next 3 days, forecast ({unit})", f"{upcoming.forecast.sum():,.0f}" if len(upcoming) else "none",
                    help="Sum of the forecasts for the 3 days after today (days the store is closed are left out).")

    # ---- drift check (Part 2): the latest 28-day window before today
    drift_section(article, store, today, past, rows)

    # ---- chart and the next 3 days
    st.subheader("Predicted and actual sales")
    st.plotly_chart(live_chart(past, upcoming, today, unit, show_baseline, show_promos), width="stretch",
                    key="lv_chart")
    st.caption("Left of the dotted line: the forecast made 3 days before each day, against what was sold. Right of it: "
               "the forecasts for the next 3 days, made today; the open circles show what was really sold (known "
               "later), for checking.")
    if len(upcoming):
        st.subheader("The next 3 days")
        nxt = upcoming[["DAY", "forecast", "actual", "is_promo", "discount"]].copy()
        nxt["DAY"] = nxt.DAY.dt.strftime("%a %d %b %Y")
        nxt["is_promo"] = nxt.is_promo.map({1: "yes", 0: "no"})
        nxt.columns = ["day", f"forecast ({unit})", f"actual, known later ({unit})", "promotion", "discount"]
        st.dataframe(nxt.style.format({f"forecast ({unit})": "{:,.1f}", f"actual, known later ({unit})": "{:,.1f}",
                                       "discount": "{:.0%}"}), hide_index=True, width="stretch")

    with st.expander("How to read WMAPE and BIAS"):
        st.markdown("- **WMAPE**: how far off the forecast is, compared with what was sold, for the days shown.\n"
                    "- **BIAS**: the direction. +10%: too high on balance (write-offs); -10%: too low on balance "
                    "(empty shelves).\n"
                    "- Both are recalculated whenever the article, store, today or the number of weeks change.")

    # ---- download
    export = pd.concat([past.assign(part="past"), upcoming.assign(part="next 3 days")])
    export = export[["DAY", "part", "actual", "forecast", "baseline", "is_promo", "discount"]]
    export.columns = ["day", "part", f"actual ({unit})", f"forecast T+3 ({unit})", f"same-weekday average ({unit})",
                      "promotion day", "discount"]
    export["day"] = export.day.dt.date
    st.download_button("Download the shown data as CSV", export.round(2).to_csv(index=False).encode("utf-8"),
                       file_name=f"live_forecast_{article}_{store}_{today:%Y%m%d}.csv", mime="text/csv",
                       key="lv_download")


st.set_page_config(page_title="Kaufland CZ fruit and vegetables", layout="wide")
VIEWS = {"Article and store types (Week 2)": types_view, "Forecasts (Week 3)": forecast_view,
         "Store forecasts (Week 4)": store_forecast_view, "Live forecasts (Week 5)": live_forecast_view}
view = st.sidebar.radio("View", list(VIEWS), key="view")
st.sidebar.divider()
VIEWS[view]()
