"""The Week 4 forecasting pipeline as one module, shared by 03_week5_deployment_monitoring.ipynb and the dashboard (app.py).

It reproduces the main model of Week 4 (02_week4_store_forecasts.ipynb, 1.4, 1.6, 2.7 and 2.8b):
- one row per store, article and calendar day; the target is the sales of a day on which the article could be bought;
- the 32 selected features, read only from what is known 3 days before the forecast day (T+3);
- seven identity inputs, so that one model can tell articles and stores apart;
- one global gradient boosting model per Week 2 article type (setting S2), which learns sales / (28-day level + 1).

Typical use:
    context = build_context(DATA_FILE, TYPE_FILES)
    pool = build_pool(context, article_type)                  # every article of the type in all stores
    model = GlobalModel().fit(pool[pool.DAY < cut_off])
    rows = series_rows(context, "bananas", store)             # one combination, ready to forecast
    forecast = model.predict(rows[rows.forecastable])
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from dateutil.easter import easter
from sklearn.ensemble import HistGradientBoostingRegressor

H = 3                                                     # forecast horizon: 3 days ahead (T+3)
ARTICLES = ["bananas", "oranges", "pineapple"]            # the three articles of Week 4
EASTER = {y: pd.Timestamp(easter(y)) for y in range(2021, 2031)}   # Easter Sunday of each year

GROUPS = {                                                # the candidate features of Week 4 (1.6), one group per pattern
    "recent": [f"last_{k}" for k in range(1, 8)],
    "same_weekday": ["same_wd_2w", "same_wd_3w", "same_wd_4w", "mean_same_wd"],
    "level": ["log_level"],
    "rolling": ["mean_7", "mean_91", "std_28"],
    "year_ago": ["year_ago", "year_ago_week"],
    "weekday": ["weekday", "wd_sin", "wd_cos"],
    "season": ["doy_sin", "doy_cos", "month"],
    "closures": ["is_holiday", "before_closed", "after_closed", "days_to_closed", "open_hours"],
    "promotion": ["is_promo", "promo_day", "promo_days_left", "days_since_promo", "promo_share_28", "discount"],
    "price": ["price_paid", "price_rel", "price_change_7"],
    "other_promotions": ["n_other_promo"],
    "christmas_easter": ["days_to_christmas", "between_holidays", "days_to_easter"],
    "payday": ["day_of_month", "payday_window", "month_end"],
    "school_holidays": ["school_holiday"],
}
SALES_FEATURES = GROUPS["recent"] + GROUPS["same_weekday"] + GROUPS["rolling"] + GROUPS["year_ago"]   # kg or pieces

# The 32 features of the Week 4 main model (logged in MLflow, week4-part2-models-T3) and the 7 identity inputs
FEATURES = ["last_1", "last_2", "last_5", "mean_same_wd", "log_level", "mean_91", "std_28", "year_ago", "year_ago_week",
            "weekday", "wd_cos", "doy_cos", "month", "is_holiday", "before_closed", "after_closed", "days_to_closed",
            "promo_day", "promo_days_left", "days_since_promo", "promo_share_28", "discount", "price_paid", "price_rel",
            "price_change_7", "n_other_promo", "days_to_christmas", "between_holidays", "days_to_easter", "day_of_month",
            "payday_window", "school_holiday"]
IDENTITY = ["article_id", "store_id", "sales_area", "residents", "store_type", "unit_kg", "days_open"]
CATEGORICAL = ["article_id", "store_id", "store_type"]
GLOBAL_FEATURES = FEATURES + IDENTITY
S2 = dict(learning_rate=0.03, max_iter=500, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0)
# Week 5 (3.2): with more than 10,000 rows scikit-learn's default early_stopping="auto" holds out a random 10% of the
# training rows, although the model always uses all 500 trees. Without the hold-out the model learns from every row
# and does not change by chance when a few days are added: the setting for retraining in production
S2_PRODUCTION = dict(S2, early_stopping=False)

COLUMNS = ["STORE_ID", "DAY", "ENGLISH", "UNIT", "QUANTITY", "IS_BUYABLE", "IS_OPEN", "OPEN_HOURS", "IS_HOLIDAY",
           "IS_PROMO", "DISCOUNT", "PRICE_PAID", "REGULAR_PRICE", "NUM_RESIDENTS", "SALES_AREA"]


@dataclass
class Context:
    # Everything the features need besides the sales of one series: types, store description and code tables
    data_file: str
    type_of: dict                       # article -> Week 2 article type
    global_types: list                  # the article types of the three Week 4 articles
    all_articles: list                  # every article of these types (sorted: its position is article_id)
    all_stores: list                    # every store (sorted: its position is store_id)
    store_table: pd.DataFrame           # first_day, residents, sales_area per store
    data_start: pd.Timestamp
    store_type: pd.Series               # store -> Week 2 store type (missing for stores too new for Week 2)
    type_codes: dict                    # Week 2 store type -> code
    units: pd.Series                    # article -> KG or PCS
    promos: pd.Series = field(repr=False, default=None)   # promotions of all 25 articles per store and day

    def articles_of(self, article_type):
        return [a for a in self.all_articles if self.type_of[a] == article_type]


def build_context(data_file, type_files, end=None):
    # Read the code tables once; `end` cuts the data (Week 4 used the days up to the end of the test year)
    article_types = pd.read_parquet(type_files["article"])["kmeans_name"]
    type_of = article_types.to_dict()
    global_types = sorted({type_of[a] for a in ARTICLES})
    all_articles = sorted(a for a, t in type_of.items() if t in global_types)
    three = pd.read_parquet(data_file, columns=COLUMNS, filters=[("ENGLISH", "in", ARTICLES)])
    if end is not None:
        three = three[three.DAY <= end]
    store_table = three.groupby("STORE_ID").agg(first_day=("DAY", "min"), residents=("NUM_RESIDENTS", "first"),
                                                sales_area=("SALES_AREA", "first"))
    store_type = pd.read_parquet(type_files["store"])["kmeans_name"]
    units = (pd.read_parquet(data_file, columns=["ENGLISH", "UNIT"]).drop_duplicates("ENGLISH")
             .assign(ENGLISH=lambda d: d.ENGLISH.astype(str)).set_index("ENGLISH").UNIT.astype(str))
    promos = (pd.read_parquet(data_file, columns=["STORE_ID", "DAY", "IS_PROMO"])
              .groupby(["STORE_ID", "DAY"]).IS_PROMO.sum().rename("promos_in_store"))
    return Context(str(data_file), type_of, global_types, all_articles, sorted(store_table.index), store_table,
                   three.DAY.min(), store_type, {t: i for i, t in enumerate(sorted(store_type.unique()))}, units, promos)


def fill_history(quantity, is_target):
    # History for the features: days that are not targets take the same weekday one week earlier (repeated for runs)
    history = quantity.where(is_target)
    for _ in range(8):
        history = history.fillna(history.shift(7))
    return history


def build_series(daily, promos, article, store):
    # One article in one store, one row per calendar day: target, filled history and the planned inputs (Week 4, 1.4)
    g = (daily[(daily.ENGLISH == article) & (daily.STORE_ID == store)].set_index("DAY").sort_index()
         .join(promos.xs(store, level="STORE_ID"))).asfreq("D")
    is_target = g.IS_BUYABLE.fillna(False).astype(bool)
    return pd.DataFrame({
        "article": article, "store": store, "unit": g.UNIT.dropna().iloc[0],
        "target": g.QUANTITY.where(is_target).astype(float),
        "history": fill_history(g.QUANTITY.astype(float), is_target),
        "is_open": g.IS_OPEN, "open_hours": g.OPEN_HOURS, "is_holiday": g.IS_HOLIDAY.fillna(False).astype(int),
        "is_promo": g.IS_PROMO.fillna(False).astype(int), "discount": g.DISCOUNT.fillna(0.0),
        "price_paid": g.PRICE_PAID, "regular_price": g.REGULAR_PRICE, "promos_in_store": g.promos_in_store,
        "is_target": is_target,
    }).rename_axis("DAY").reset_index()


def make_candidates(g):
    # g: one series from build_series. The candidate features of every day D: sales read up to D - 3 (Week 4, 1.6)
    g = g.set_index("DAY")
    history, day = g.history, g.index.to_series()
    known = history.shift(H)                                    # on row D: the sales of D - 3 (newest known day)
    f = pd.DataFrame(index=g.index)
    # sales history (read up to D - 3)
    for k in range(1, 8):
        f[f"last_{k}"] = known.shift(k - 1)                     # D - 3 ... D - 9
    for w in range(2, 5):
        f[f"same_wd_{w}w"] = history.shift(7 * w)               # same weekday as D, w weeks before
    f["mean_same_wd"] = pd.concat([history.shift(7 * w) for w in range(1, 5)], axis=1).mean(axis=1)
    level = known.rolling(28).mean()                            # the store's 28-day level (also the scale)
    f["log_level"] = np.log1p(level)
    f["mean_7"], f["mean_91"] = known.rolling(7).mean(), known.rolling(91).mean()
    f["std_28"] = known.rolling(28).std()
    f["year_ago"] = history.shift(364)                          # same weekday, 52 weeks before
    f["year_ago_week"] = history.shift(361).rolling(7).mean()   # D - 367 ... D - 361
    # date of D
    f["weekday"] = day.dt.day_of_week
    f["wd_sin"], f["wd_cos"] = np.sin(2 * np.pi * f.weekday / 7), np.cos(2 * np.pi * f.weekday / 7)
    doy = day.dt.day_of_year
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["month"] = day.dt.month
    # closure plan (legal closure days are fixed by law, opening hours by the store)
    closed = (g.is_open == 0).astype(int)
    position = pd.Series(np.arange(len(g)), index=g.index, dtype=float)
    next_closed = position.where(closed == 1).bfill()
    f["is_holiday"] = g.is_holiday
    f["before_closed"] = closed.shift(-1, fill_value=0)
    f["after_closed"] = closed.shift(1, fill_value=0)
    f["days_to_closed"] = (next_closed - position).clip(upper=14).fillna(14)
    f["open_hours"] = g.open_hours
    # promotion plan
    promo = g.is_promo
    run = (promo.diff().fillna(promo) != 0).cumsum()            # numbers the runs of promotion / no promotion
    f["is_promo"] = promo
    f["promo_day"] = promo.groupby(run).cumsum() * promo        # 1, 2, ... inside a promotion, 0 outside
    f["promo_days_left"] = (promo.groupby(run).transform("size") - f.promo_day) * promo
    last_promo_day = position.where(promo == 1).ffill().shift(1)
    f["days_since_promo"] = ((position - last_promo_day).clip(upper=56).fillna(56) * (1 - promo))
    f["promo_share_28"] = promo.shift(1).rolling(28).mean()      # share of promotion days in D - 28 ... D - 1
    f["discount"] = g.discount
    # price plan
    f["price_paid"] = g.price_paid
    f["price_rel"] = g.price_paid / g.regular_price.shift(1).rolling(365, min_periods=28).median()
    f["price_change_7"] = g.price_paid / g.price_paid.shift(7)
    f["n_other_promo"] = g.promos_in_store - promo
    # public calendar: Christmas, Easter, payday, school holidays
    to_christmas = (pd.to_datetime(day.dt.year.astype(str) + "-12-24") - day).dt.days
    f["days_to_christmas"] = to_christmas.where(to_christmas.between(0, 31), 31)
    f["between_holidays"] = ((day.dt.month == 12) & (day.dt.day >= 27)).astype(int)
    to_easter = (day.dt.year.map(EASTER) - day).dt.days
    f["days_to_easter"] = to_easter.where(to_easter.between(0, 14), 14)
    f["day_of_month"] = day.dt.day
    f["payday_window"] = day.dt.day.between(10, 15).astype(int)
    f["month_end"] = (day.dt.days_in_month - day.dt.day < 3).astype(int)
    md_ = day.dt.month * 100 + day.dt.day
    maundy_thursday = day == day.dt.year.map(EASTER) - pd.Timedelta(days=3)
    f["school_holiday"] = (day.dt.month.isin([7, 8]) | (md_ >= 1223) | (md_ <= 102) | md_.between(1026, 1030)
                           | maundy_thursday).astype(int)
    # target, scale and the flags the models need
    f.insert(0, "target", g.target)
    f["scale_level"] = level
    f["is_target"] = g.is_target
    return f.reset_index()


def add_identity(context, frame):
    # days_open, residents, sales area, and the codes of article, store and Week 2 store type (Week 4, 2.7 and 2.8b)
    table = context.store_table
    opened = frame.store.map(table.first_day.where(table.first_day > context.data_start))
    frame["days_open"] = (frame.DAY - opened).dt.days.clip(upper=365).fillna(365)
    frame["residents"] = frame.store.map(table.residents)
    frame["sales_area"] = frame.store.map(table.sales_area)
    frame["article_id"] = frame.article.map({a: i for i, a in enumerate(context.all_articles)})
    frame["store_id"] = frame.store.map({s: i for i, s in enumerate(context.all_stores)})
    frame["store_type"] = frame.store.map(lambda s: context.type_codes.get(context.store_type.get(s),
                                                                           len(context.type_codes)))
    frame["unit_kg"] = (frame.article.map(context.units).str.upper() == "KG").astype(int)
    return frame


def mark_rows(frame):
    # forecastable: a day the article can be bought and the recent sales and the 28-day level are known on D - 3;
    # usable (for training and scoring): forecastable and the actual sales are known
    frame["forecastable"] = frame.is_target & frame[GROUPS["recent"] + ["scale_level"]].notna().all(axis=1)
    frame["usable"] = frame.forecastable & frame.target.notna()
    return frame


def read_daily(context, articles, stores=None, end=None):
    # The daily rows of some articles (and stores), up to `end`
    filters = [("ENGLISH", "in", list(articles))] + ([("STORE_ID", "in", list(stores))] if stores is not None else [])
    daily = pd.read_parquet(context.data_file, columns=COLUMNS, filters=filters)
    daily["ENGLISH"], daily["UNIT"] = daily.ENGLISH.astype(str), daily.UNIT.astype(str)
    return daily if end is None else daily[daily.DAY <= end]


def series_rows(context, article, store, end=None, daily=None):
    # One combination, every calendar day, with all features: what the dashboard forecasts
    daily = read_daily(context, [article], [store], end) if daily is None else daily
    t = make_candidates(build_series(daily, context.promos, article, store))
    t.insert(0, "store", store)
    t.insert(0, "article", article)
    return mark_rows(add_identity(context, t))


def build_pool(context, article_type, end=None):
    # Every article of one Week 2 type in every store where it is sold: the training rows of the global model
    daily = read_daily(context, context.articles_of(article_type), end=end)
    tables = [series_rows(context, a, s, daily=daily[(daily.ENGLISH == a) & (daily.STORE_ID == s)])
              for a, s in daily.groupby(["ENGLISH", "STORE_ID"]).size().index]
    pool = pd.concat(tables, ignore_index=True)
    pool = pool[pool.usable].copy()                         # the model only ever learns from usable days
    num = pool.select_dtypes("float64").columns
    pool[num] = pool[num].astype("float32")                 # float32: half the memory (as in Week 4)
    pool["type"] = article_type
    return pool


class GlobalModel:
    # One gradient boosting model for every article of a Week 2 type in all stores. Inputs in kg or pieces and the
    # target are divided by the store's 28-day level + 1, so that big and small stores and articles share one scale.
    def __init__(self, settings=None, columns=None):
        self.settings = settings or S2
        self.requested = columns or GLOBAL_FEATURES

    def inputs(self, rows):
        scale = rows.scale_level + 1
        X = rows[self.columns].copy()
        sales = [c for c in self.columns if c in SALES_FEATURES]
        X[sales] = X[sales].div(scale, axis=0)
        return X, scale

    def fit(self, rows, sample_weight=None):
        self.columns = [c for c in self.requested if rows[c].notna().any()]
        X, scale = self.inputs(rows)
        self.model = HistGradientBoostingRegressor(loss="absolute_error", random_state=0,
                                                   categorical_features=[c in CATEGORICAL for c in X.columns],
                                                   **self.settings)
        self.model.fit(X, rows.target.to_numpy() / scale, sample_weight=sample_weight)
        self.train_start, self.train_end = rows.DAY.min(), rows.DAY.max()
        return self

    def predict(self, rows):
        X, scale = self.inputs(rows)
        return np.clip(self.model.predict(X) * scale.to_numpy(), 0, None)


def wmape(actual, forecast):
    # Weighted MAPE: total absolute error / total sales
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return np.abs(actual - forecast).sum() / np.abs(actual).sum()


def bias(actual, forecast):
    # Net error / (forecast + actual): above 0 too high on balance, below 0 too low
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return (forecast - actual).sum() / (forecast + actual).sum()
