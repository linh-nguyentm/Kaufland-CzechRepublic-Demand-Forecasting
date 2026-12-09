"""Build the Kaufland Czech Republic dataset: one row per store x article x day.

The whole build as one reusable function, so the dataset can be rebuilt from the raw tables at any time.
With the raw data folder (not part of this repository):

    from build_dataset import build_dataset
    data, report = build_dataset("Data Week 1-4")

Two stages (the notebook walks through both: Week 1, Part 2 and Week 2, sections B and C):
    build_week1()  the Week 1 build (Week 1, Part 2 of the notebook), unchanged: 35 columns
    finalize()     the rules agreed for Week 2: data gaps, the training filter, flags, smaller types
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from dateutil.easter import easter

KEY = ["STORE_ID", "ARTICLE_ID", "DAY"]
TABLES = ["sales", "opening_times", "prices", "promotions", "lifecycle", "articles", "stores"]
STATUSES = ["sold", "zero", "closed", "not_listed", "data_gap"]
GAP_SHARE = 0.4           # an open store-day selling < 40% of its usual share of listed articles is a data gap
LONG_ZERO_RUN_DAYS = 14   # zero runs this long are flagged (kept as 0): possibly an empty shelf

# Data-specific values (article names and units, short-day closing times) describe the confidential dataset, so they
# are kept outside the repository in local_settings.json (format: local_settings.example.json)
SETTINGS_FILE = Path(__file__).resolve().parent / "local_settings.json"


def local_settings():
    """The data-specific values from local_settings.json."""
    if not SETTINGS_FILE.exists():
        raise FileNotFoundError("local_settings.json not found: copy local_settings.example.json and fill it in")
    return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))

# Final columns: (group, meaning). The order here is the column order of the saved file.
COLUMNS = {
    "STORE_ID": ("key", "the store"),
    "ARTICLE_ID": ("key", "the article (7-digit key; the sales table's KL_ARTICLE_ID x 10)"),
    "DAY": ("key", "the day"),
    "QUANTITY": ("target", "amount sold in UNIT; 0 = open and listed but nothing sold; empty = closed, not listed or data gap"),
    "STATUS": ("target", "sold / zero / closed / not_listed / data_gap"),
    "IS_BUYABLE": ("target", "store open, article listed, no data gap: the rows to train and score on"),
    "HAS_SALES_ROW": ("target", "the raw sales table had a row for this store-article-day"),
    "SOLD_UNLISTED": ("target", "sold on a day the article was not listed (leftover stock): kept, but not buyable"),
    "DATA_GAP_DAY": ("target", "open store-day with far fewer articles sold than usual: its zeros are not trusted"),
    "LONG_ZERO_RUN": ("target", f"part of {LONG_ZERO_RUN_DAYS}+ buyable days in a row with 0 (possibly an empty shelf); kept as 0"),
    "IS_OPEN": ("store day", "1 = the store was open"),
    "OPEN_FIXED": ("store day", "marked closed in the raw data, but had sales -> set to open"),
    "OPEN_FROM_H": ("store day", "opening time in decimal hours (7.0 = 07:00); empty when closed"),
    "OPEN_TO_H": ("store day", "closing time in decimal hours (14.5 = 14:30); empty when closed"),
    "OPEN_HOURS": ("store day", "hours open that day; 0 when closed"),
    "HOURS_IMPUTED": ("store day", "the hours were filled with the store's usual hours for that weekday"),
    "REGULAR_PRICE": ("price", "regular gross price in CZK per kg or per piece"),
    "PROMO_PRICE": ("price", "promotion price in CZK; empty without promotion"),
    "IS_PROMO": ("price", "a promotion was running that day (lowest price when promotions overlap)"),
    "PRICE_PAID": ("price", "promotion price on promotion days, otherwise the regular price"),
    "DISCOUNT": ("price", "1 - price paid / regular price (0 without promotion)"),
    "LISTED": ("listing", "1 = the article can be ordered or assigned to the store (0 also without a lifecycle row)"),
    "ORDERABLE": ("listing", "1 = the store orders it; 0 = the distribution centre assigns the quantity"),
    "LIFECYCLE_ROW": ("listing", "a lifecycle period covered this day"),
    "ARTICLE_NAME": ("article", "German article name"),
    "CATEGORY_NAME": ("article", "German product group"),
    "ENGLISH": ("article", "English article name"),
    "UNIT": ("article", "KG or ST (pieces); never add the two"),
    "NUM_RESIDENTS": ("store", "population in the store's area"),
    "SALES_AREA": ("store", "customer sales area in m²"),
    "OPERATING_AREA": ("store", "whole store incl. storage in m²"),
    "WEEKDAY": ("calendar", "0 = Monday ... 6 = Sunday"),
    "MONTH": ("calendar", "1 to 12"),
    "YEAR": ("calendar", "calendar year"),
    "WEEK": ("calendar", "ISO week number"),
    "IS_HOLIDAY": ("calendar", "one of the 13 Czech public holidays (a calendar fact, not a closure)"),
}

# Week 1 columns that move to the Week 4 feature step: they are features, and IS_OPEN already records the closures
MOVED_TO_FEATURES = ["IS_CLOSURE_HOLIDAY", "IS_PRE_CLOSURE", "IS_SHORT_DAY"]

# The 35 columns of the Week 1 dataset (outputs/week1/week1_dataset.parquet), in its order
WEEK1_COLUMNS = [
    "STORE_ID", "ARTICLE_ID", "DAY", "QUANTITY", "STATUS", "HAS_SALES_ROW", "IS_OPEN", "OPEN_FIXED", "OPEN_FROM_H",
    "OPEN_TO_H", "OPEN_HOURS", "HOURS_IMPUTED", "REGULAR_PRICE", "PROMO_PRICE", "IS_PROMO", "PRICE_PAID", "DISCOUNT",
    "LISTED", "ORDERABLE", "LIFECYCLE_ROW", "ARTICLE_NAME", "CATEGORY_NAME", "ENGLISH", "UNIT", "NUM_RESIDENTS",
    "SALES_AREA", "OPERATING_AREA", "WEEKDAY", "MONTH", "YEAR", "WEEK", "IS_HOLIDAY", *MOVED_TO_FEATURES,
]

TYPES = {
    "STORE_ID": "int16", "ARTICLE_ID": "int32", "QUANTITY": "float32", "IS_OPEN": "int8", "OPEN_FROM_H": "float32",
    "OPEN_TO_H": "float32", "OPEN_HOURS": "float32", "REGULAR_PRICE": "float32", "PROMO_PRICE": "float32",
    "PRICE_PAID": "float32", "DISCOUNT": "float32", "LISTED": "int8", "ORDERABLE": "int8", "NUM_RESIDENTS": "int32",
    "SALES_AREA": "float32", "OPERATING_AREA": "float32", "WEEKDAY": "int8", "MONTH": "int8", "YEAR": "int16",
    "WEEK": "int8", "ARTICLE_NAME": "category", "CATEGORY_NAME": "category", "ENGLISH": "category", "UNIT": "category",
}


# ----------------------------------------------------------------------------------------------- helpers
def to_date(col):
    """Text or date objects -> datetime64[ns]; 9999-12-31 ("valid until further notice") becomes 2262-04-11."""
    return pd.to_datetime(col.astype(str).replace("9999-12-31", "2262-04-11")).astype("datetime64[ns]")


def as_hours(col):
    """HHMMSS numbers -> decimal hours: 70000 -> 7.0, 143000 -> 14.5."""
    x = col.astype(float)
    return x // 10000 + (x // 100 % 100) / 60


def periods(df, start, end):
    """Validity periods with real start and end dates, sorted per store-article."""
    return df.assign(start=to_date(df[start]), end=to_date(df[end])).sort_values(["STORE_ID", "ARTICLE_ID", "start"])


def expand_to_days(iv):
    """One row per day of every period."""
    rows = iv.loc[iv.index.repeat((iv.end - iv.start).dt.days + 1)]
    return rows.assign(DAY=rows.start + pd.to_timedelta(rows.groupby(level=0).cumcount(), unit="D"))


def czech_holidays(year):
    """The 13 Czech public holidays of one year and whether stores > 200 m² must close (Act 223/2016)."""
    easter_sunday = pd.Timestamp(easter(year))
    rows = [
        (f"{year}-01-01", "New Year's Day", "all day"),
        (easter_sunday - pd.Timedelta(days=2), "Good Friday", "no"),
        (easter_sunday + pd.Timedelta(days=1), "Easter Monday", "all day"),
        (f"{year}-05-01", "Labour Day", "no"),
        (f"{year}-05-08", "Liberation Day", "all day"),
        (f"{year}-07-05", "Saints Cyril and Methodius Day", "no"),
        (f"{year}-07-06", "Jan Hus Day", "no"),
        (f"{year}-09-28", "Statehood Day (St. Wenceslas)", "all day"),
        (f"{year}-10-28", "Independence Day", "all day"),
        (f"{year}-11-17", "Freedom and Democracy Day", "no"),
        (f"{year}-12-24", "Christmas Eve", "from 12:00"),
        (f"{year}-12-25", "Christmas Day", "all day"),
        (f"{year}-12-26", "St. Stephen's Day", "all day"),
    ]
    out = pd.DataFrame(rows, columns=["date", "holiday", "large_stores_closed"])
    out["date"] = pd.to_datetime(out["date"])
    return out


def read_hours(ot):
    """Raw opening times -> STORE_ID, DAY, IS_OPEN and decimal hours (empty when closed or not real hours)."""
    hours_cols = ["OPEN_FROM_H", "OPEN_TO_H"]
    ot_c = pd.DataFrame({"STORE_ID": ot.STORE_ID, "DAY": to_date(ot.DATE), "IS_OPEN": ot.IS_OPEN.astype(int),
                         "OPEN_FROM_H": as_hours(ot.OPEN_FROM), "OPEN_TO_H": as_hours(ot.OPEN_TO)})
    ot_c.loc[(ot_c.OPEN_FROM_H == 0) | (ot_c.OPEN_TO_H <= 1) | (ot_c.IS_OPEN == 0), hours_cols] = np.nan
    return ot_c


def usual_hours(ot_c):
    """The most common opening and closing time per store and weekday, from days with real hours."""
    hours_cols = ["OPEN_FROM_H", "OPEN_TO_H"]
    real = ot_c[(ot_c.IS_OPEN == 1) & ot_c[hours_cols].notna().all(axis=1)]
    return real.groupby(["STORE_ID", real.DAY.dt.day_of_week.rename("WEEKDAY")])[hours_cols].agg(lambda s: s.mode().iloc[0])


def holiday_calendar(first_year, last_year):
    """All public holidays from first_year to last_year."""
    return pd.concat([czech_holidays(y) for y in range(first_year, last_year + 1)], ignore_index=True)


def load_tables(raw_dir):
    """Read the 7 raw .parquet tables of one folder."""
    raw_dir = Path(raw_dir)
    tables = {f.stem: pd.read_parquet(f) for f in sorted(raw_dir.glob("*.parquet"))}
    missing = set(TABLES) - set(tables)
    if missing:
        raise FileNotFoundError(f"{raw_dir}: missing tables {sorted(missing)}")
    return tables


# ----------------------------------------------------------------------------------------------- stage 1
def build_week1(tables):
    """The Week 1 build, step by step as in the notebook (Week 1, 2.5): every store-day x every article, 35 columns."""
    articles, sales, stores = tables["articles"], tables["sales"], tables["stores"]
    ot, prices, promos, lifecycle = tables["opening_times"], tables["prices"], tables["promotions"], tables["lifecycle"]

    # Article keys and units: one key for every join, one unit per article
    settings = local_settings()
    ENGLISH, UNITS = settings["article_names"], settings["article_units"]
    assert (articles.ARTICLE_ID == articles.KL_ARTICLE_ID * 10).all(), "ARTICLE_ID must be KL_ARTICLE_ID x 10"
    sales_units = sales.groupby("ARTICLE_NAME").UNIT_ID.agg(["nunique", "first"])
    assert (sales_units["nunique"] == 1).all() and (sales_units["first"] == sales_units.index.map(UNITS)).all(), "unexpected units"
    sales_x = sales.assign(DAY=to_date(sales.BON_DATE), ARTICLE_ID=sales.KL_ARTICLE_ID * 10)
    expected_rows = len(ot) * len(articles)

    # Opening times: decimal hours, store-days marked closed but with sales set to open, missing hours filled
    hours_cols = ["OPEN_FROM_H", "OPEN_TO_H"]
    ot_c = read_hours(ot)
    sold = pd.MultiIndex.from_frame(sales_x[["STORE_ID", "DAY"]].drop_duplicates())
    ot_c["OPEN_FIXED"] = (ot_c.IS_OPEN == 0) & pd.MultiIndex.from_frame(ot_c[["STORE_ID", "DAY"]]).isin(sold)
    ot_c.loc[ot_c.OPEN_FIXED, "IS_OPEN"] = 1

    ot_c["WEEKDAY"] = ot_c.DAY.dt.day_of_week
    ot_c["HOURS_IMPUTED"] = (ot_c.IS_OPEN == 1) & ot_c[hours_cols].isna().any(axis=1)
    usual = usual_hours(ot_c)
    ot_c.loc[ot_c.HOURS_IMPUTED, hours_cols] = (
        ot_c.loc[ot_c.HOURS_IMPUTED, ["STORE_ID", "WEEKDAY"]].join(usual, on=["STORE_ID", "WEEKDAY"])[hours_cols].to_numpy())
    month_day = ot_c.DAY.dt.strftime("%m-%d")
    for md_, close in settings["short_day_closing"].items():                          # the two short days
        ot_c.loc[ot_c.HOURS_IMPUTED & (month_day == md_), "OPEN_TO_H"] = close
    ot_c["OPEN_HOURS"] = (ot_c.OPEN_TO_H - ot_c.OPEN_FROM_H).where(ot_c.IS_OPEN == 1, 0.0)

    # The grid (every store-day x every article) with the sales
    grid = ot_c[["STORE_ID", "DAY", "IS_OPEN", "OPEN_FIXED", "OPEN_FROM_H", "OPEN_TO_H", "OPEN_HOURS", "HOURS_IMPUTED"]].merge(
        articles[["ARTICLE_ID"]], how="cross")
    grid = grid.merge(sales_x[["STORE_ID", "ARTICLE_ID", "DAY", "QUANTITY"]], on=KEY, how="left",
                      validate="one_to_one", indicator="SALES_ROW")
    grid["HAS_SALES_ROW"] = grid.pop("SALES_ROW") == "both"
    assert len(grid) == expected_rows and grid.HAS_SALES_ROW.sum() == len(sales), "grid + sales changed the rows"

    # Regular price and supply status (as-of joins: the period that started last before the day)
    price_iv = periods(prices, "DATE_FROM", "DATE_TO")
    grid = pd.merge_asof(grid.sort_values("DAY"), price_iv.sort_values("start")[["STORE_ID", "ARTICLE_ID", "start", "end", "PRICE"]]
                         .rename(columns={"PRICE": "REGULAR_PRICE"}), left_on="DAY", right_on="start", by=["STORE_ID", "ARTICLE_ID"])
    grid.loc[grid.DAY > grid.end, "REGULAR_PRICE"] = np.nan
    life = periods(lifecycle, "DATE_FROM", "DATE_TO").assign(
        LISTED=lambda d: d.LISTING_ID.astype(int), ORDERABLE=lambda d: d.IS_ORDERABLE.astype(int))
    grid = pd.merge_asof(grid.drop(columns=["start", "end"]),
                         life.sort_values("start")[["STORE_ID", "ARTICLE_ID", "start", "end", "LISTED", "ORDERABLE"]],
                         left_on="DAY", right_on="start", by=["STORE_ID", "ARTICLE_ID"])
    grid["LIFECYCLE_ROW"] = grid.end.notna() & (grid.DAY <= grid.end)
    grid.loc[~grid.LIFECYCLE_ROW, ["LISTED", "ORDERABLE"]] = 0                        # no lifecycle row = not listed
    grid[["LISTED", "ORDERABLE"]] = grid[["LISTED", "ORDERABLE"]].astype(int)
    grid = grid.drop(columns=["start", "end"])

    # Promotions: one row per day, lowest price when promotions overlap; above the regular price = no promotion
    promo_days = expand_to_days(periods(promos, "CONDITION_VALID_FROM", "CONDITION_VALID_TO"))
    promo_day = promo_days.groupby(KEY).PRICE.min().rename("PROMO_PRICE").reset_index()
    grid = grid.merge(promo_day, on=KEY, how="left", validate="one_to_one")
    above = grid.PROMO_PRICE > grid.REGULAR_PRICE
    grid["IS_PROMO"] = grid.PROMO_PRICE.notna() & ~above
    grid.loc[above, "PROMO_PRICE"] = np.nan
    grid["PRICE_PAID"] = grid.PROMO_PRICE.where(grid.IS_PROMO, grid.REGULAR_PRICE)
    grid["DISCOUNT"] = 1 - grid.PRICE_PAID / grid.REGULAR_PRICE

    # Article and store attributes, calendar
    grid = grid.merge(articles[["ARTICLE_ID", "ARTICLE_NAME", "CATEGORY_NAME"]].assign(
        ENGLISH=articles.ARTICLE_NAME.map(ENGLISH), UNIT=articles.ARTICLE_NAME.map(UNITS)),
        on="ARTICLE_ID", how="left", validate="many_to_one")
    grid = grid.merge(stores, on="STORE_ID", how="left", validate="many_to_one")
    holidays = holiday_calendar(grid.DAY.min().year, grid.DAY.max().year)
    closure_days = holidays.loc[holidays.large_stores_closed == "all day", "date"]
    grid = grid.assign(WEEKDAY=grid.DAY.dt.day_of_week, MONTH=grid.DAY.dt.month, YEAR=grid.DAY.dt.year,
                       WEEK=grid.DAY.dt.isocalendar().week.astype(int), IS_HOLIDAY=grid.DAY.isin(holidays.date),
                       IS_CLOSURE_HOLIDAY=grid.DAY.isin(closure_days),
                       IS_PRE_CLOSURE=(grid.DAY + pd.Timedelta(days=1)).isin(closure_days),
                       IS_SHORT_DAY=grid.DAY.dt.strftime("%m-%d").isin(["12-24", "12-31"]))
    assert len(grid) == expected_rows, "a join changed the number of rows"

    # The quantity rule: sold > closed > not listed > zero (the first rule that applies wins)
    grid["STATUS"] = pd.Categorical(np.select([grid.HAS_SALES_ROW, grid.IS_OPEN == 0, grid.LISTED == 0],
                                              ["sold", "closed", "not_listed"], default="zero"),
                                    categories=["sold", "zero", "closed", "not_listed"])
    grid.loc[grid.STATUS == "zero", "QUANTITY"] = 0.0

    out = grid[WEEK1_COLUMNS].sort_values(KEY).reset_index(drop=True)
    text = ["ARTICLE_NAME", "CATEGORY_NAME", "ENGLISH", "UNIT"]
    out[text] = out[text].astype("category")
    return out


# ----------------------------------------------------------------------------------------------- stage 2
def store_day_sales_share(df):
    """Per open store-day: articles sold, articles listed, the share that sold, the store's usual share
    (median of the same weekday 1 to 4 weeks before and after) and the ratio of the two."""
    o = df.loc[df.IS_OPEN == 1, ["STORE_ID", "DAY"]].assign(sold=(df.STATUS == "sold"), listed=(df.LISTED == 1))
    day = o.groupby(["STORE_ID", "DAY"])[["sold", "listed"]].sum()
    day["share"] = day.sold / day.listed.where(day.listed > 0)
    wide = day.share.unstack("STORE_ID")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D")).rename_axis("DAY")
    neighbours = np.stack([wide.shift(7 * k).to_numpy() for k in (-4, -3, -2, -1, 1, 2, 3, 4)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                              # all-empty windows give NaN
        usual = pd.DataFrame(np.nanmedian(neighbours, axis=0), index=wide.index, columns=wide.columns)
    usual = usual.stack().rename("usual").swaplevel().sort_index()
    out = day.join(usual)
    out["ratio"] = out.share / out.usual
    return out.reset_index()


def data_gap_days(df, share=GAP_SHARE):
    """Open store-days whose share of listed articles that sold is below `share` x the store's usual share.
    Returns a MultiIndex of (STORE_ID, DAY)."""
    t = store_day_sales_share(df)
    return pd.MultiIndex.from_frame(t.loc[t.ratio < share, ["STORE_ID", "DAY"]])


def long_zero_runs(df, min_days=LONG_ZERO_RUN_DAYS):
    """True for zeros that belong to a run of at least `min_days` buyable days in a row with 0."""
    b = df.loc[df.IS_BUYABLE, KEY + ["QUANTITY"]].sort_values(KEY)
    zero = b.QUANTITY.eq(0)
    new_series = b.STORE_ID.ne(b.STORE_ID.shift()) | b.ARTICLE_ID.ne(b.ARTICLE_ID.shift())
    run_id = (zero.ne(zero.shift()) | new_series).cumsum()
    run_len = zero.groupby(run_id).transform("size")
    flag = pd.Series(False, index=df.index)
    flag.loc[b.index[(zero & (run_len >= min_days)).to_numpy()]] = True
    return flag


def finalize(week1):
    """The rules agreed for Week 2: data gaps, the training filter, flags, columns, smaller types."""
    df = week1.drop(columns=MOVED_TO_FEATURES).copy()

    # 1. Data gaps: on open store-days with far fewer sales than usual, the zeros are not real -> empty
    gaps = data_gap_days(df)
    df["DATA_GAP_DAY"] = pd.MultiIndex.from_frame(df[["STORE_ID", "DAY"]]).isin(gaps)
    df["STATUS"] = df.STATUS.cat.set_categories(STATUSES)
    zero_on_gap = df.DATA_GAP_DAY & (df.STATUS == "zero")
    df.loc[zero_on_gap, "STATUS"] = "data_gap"
    df.loc[zero_on_gap, "QUANTITY"] = np.nan

    # 2. Sales on unlisted days (leftover stock) and the training filter
    df["SOLD_UNLISTED"] = (df.STATUS == "sold") & (df.LISTED == 0)
    df["IS_BUYABLE"] = (df.IS_OPEN == 1) & (df.LISTED == 1) & ~df.DATA_GAP_DAY

    # 3. Long zero runs: flagged, still 0
    df["LONG_ZERO_RUN"] = long_zero_runs(df)

    # 4. Column order and smaller types
    df = df[list(COLUMNS)].astype(TYPES)
    return df


# ----------------------------------------------------------------------------------------------- checks
def run_checks(df, tables):
    """Statements that must be true for every build; the expected sizes come from the input tables."""
    sales, st = tables["sales"], df.STATUS
    days = df.groupby(["STORE_ID", "ARTICLE_ID"], observed=True).DAY
    return {
        "one row per store x article x day": len(df) == len(tables["opening_times"]) * len(tables["articles"])
                                              and not df.duplicated(KEY).any(),
        "no missing calendar days per store-article": bool(((days.max() - days.min()).dt.days + 1 == days.size()).all()),
        "every raw sales row is in the dataset": int((st == "sold").sum()) == len(sales),
        "total quantity unchanged": bool(np.isclose(df.QUANTITY.astype("float64").sum(), sales.QUANTITY.astype(float).sum(), rtol=1e-6)),
        "zero rows are exactly 0": bool((df.QUANTITY[st == "zero"] == 0).all()),
        "quantity empty exactly when closed, not listed or data gap": bool(
            (df.QUANTITY.isna() == st.isin(["closed", "not_listed", "data_gap"])).all()),
        "no negative quantities": bool((df.QUANTITY.dropna() >= 0).all()),
        "buyable rows are sold or zero": bool(st[df.IS_BUYABLE].isin(["sold", "zero"]).all()),
        "every buyable row has a regular price": bool(df.loc[df.IS_BUYABLE, "REGULAR_PRICE"].notna().all()),
        "every open row has opening hours": bool(df.loc[df.IS_OPEN == 1, ["OPEN_FROM_H", "OPEN_TO_H"]].notna().all().all()),
        "promotion price never above the regular price": not bool((df.PROMO_PRICE > df.REGULAR_PRICE).any()),
    }


def summary(df):
    """Counts that describe a build (for the notebook and DATASET.md)."""
    gap_days = df.loc[df.DATA_GAP_DAY, ["STORE_ID", "DAY"]].drop_duplicates()
    return {
        "rows": len(df), "columns": df.shape[1], "stores": df.STORE_ID.nunique(), "articles": df.ARTICLE_ID.nunique(),
        "first day": df.DAY.min().date(), "last day": df.DAY.max().date(),
        **{f"status {s}": int((df.STATUS == s).sum()) for s in STATUSES},
        "buyable rows": int(df.IS_BUYABLE.sum()), "sold while unlisted": int(df.SOLD_UNLISTED.sum()),
        "data gap store-days": len(gap_days), "zeros in long runs": int(df.LONG_ZERO_RUN.sum()),
        "store-days set to open": int(df.loc[df.OPEN_FIXED, ["STORE_ID", "DAY"]].drop_duplicates().shape[0]),
        "store-days with filled hours": int(df.loc[df.HOURS_IMPUTED, ["STORE_ID", "DAY"]].drop_duplicates().shape[0]),
        "memory MB": round(df.memory_usage(deep=True).sum() / 1e6),
    }


def column_dictionary():
    """The column dictionary as a table: column, group, meaning."""
    return pd.DataFrame([(c, g, m) for c, (g, m) in COLUMNS.items()], columns=["column", "group", "meaning"])


def build_dataset(raw_dir):
    """Raw folder -> final dataset and a report (checks and counts). Stops if any check fails."""
    tables = load_tables(raw_dir)
    final = finalize(build_week1(tables))
    checks = run_checks(final, tables)
    failed = [name for name, ok in checks.items() if not ok]
    assert not failed, f"checks failed: {failed}"
    return final, {"checks": checks, "summary": summary(final)}
