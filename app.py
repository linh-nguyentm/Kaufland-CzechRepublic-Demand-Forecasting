"""Kaufland CZ fruit and vegetables dashboard: article and store types (Week 2) and forecasts (Week 3).

Start it in this folder with:  streamlit run app.py --server.address localhost

View "Article and store types" reads the three tables the notebook saves in Week 2, Part 4 (outputs/week2/dashboard_*.parquet).
View "Forecasts" reads the file the notebook saves in Week 3, Part 5.1 and B.6 (outputs/week3/week3_forecasts.parquet).
Re-run the notebooks when the data changes. Internal company data: run the app on your own computer only. Never deploy it
to Streamlit Community Cloud or another public server, and never push the data files to GitHub.
"""
from pathlib import Path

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
        st.error("The dashboard tables are missing. Run the notebook first: Week 2, Part 4 saves them in outputs/week2.")
        st.stop()
    articles, stores, store_articles = load_tables()

    # ---- sidebar: every choice in one place
    st.sidebar.header("Choose")
    level = st.sidebar.radio("Level", ["Articles", "Stores"], key="level",
                             help="Articles: 25 fruit and vegetable articles. Stores: 48 stores with a full training year.")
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
        st.error("The forecast file is missing. Run the notebook first: Week 3, Part 5.1 saves "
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


st.set_page_config(page_title="Kaufland CZ fruit and vegetables", layout="wide")
VIEWS = {"Article and store types (Week 2)": types_view, "Forecasts (Week 3)": forecast_view}
view = st.sidebar.radio("View", list(VIEWS), key="view")
st.sidebar.divider()
VIEWS[view]()
