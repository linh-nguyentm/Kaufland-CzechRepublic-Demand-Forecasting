"""Data drift detection for the store forecasts (Week 5, Part 2), shared by 03_week5_deployment_monitoring.ipynb and the dashboard.

Two datasets are compared input by input: a reference (what the model knows: the 365 days before the current window)
and the current data (the last 28 days). Each watched input gets the check that suits it:

1. Out of range, for the planned inputs the model reads (discount, price, other promotions): the share of current days
   outside the 1st to 99th percentile of the reference. A tree model handles more or fewer promotions inside the range
   it has seen, but cannot extrapolate beyond it.
2. Distribution shift, Population Stability Index (PSI), for the sales relative to the store's 28-day level (how the
   sales move around their level from day to day):
       PSI = sum over bins of (current share - reference share) * ln(current share / reference share)
   Bins: the quintiles of the reference (28 current days per article and store are too few for deciles).
3. Level change, for the sales level: |ln(level now / level in the same 28 days one year earlier)|; a store that sells
   much more or less than a year ago, beyond the usual year-to-year change.

Thresholds per article, store and input are set on two normal years (03_week5_deployment_monitoring.ipynb, 2.4): "watch" above the 95th and
"alert" above the 99th percentile of the scores seen then, and never below a floor by the common reading of the score
(FLOORS), so that a warning needs a shift that is both unusual for the series and large in itself. A series without
scores in the normal years (a store opened later) borrows the median threshold of its article type.
"""
import numpy as np
import pandas as pd
from scipy import stats

CHECKS = {   # input: (meaning for planners, check, kind of values)
    "discount": ("discount depth", "out of range", "number"),
    "price_rel": ("price vs its usual level", "out of range", "number"),
    "n_other_promo": ("other articles on promotion", "out of range", "number"),
    "relative_sales": ("daily sales around the 28-day level", "PSI", "number"),
    "log_level": ("sales level vs one year earlier", "level change", "number"),
}
RAW_INPUTS = ["is_promo", "discount", "price_rel", "n_other_promo", "relative_sales", "log_level"]   # compared in 2.2
KIND = {"is_promo": "category"}
WINDOW_DAYS, REFERENCE_DAYS, N_BINS, EPS = 28, 365, 5, 1e-4     # quintile bins: 28 days per series and window
MIN_REFERENCE_DAYS = 100                     # fewer reference rows: no score (e.g. a store in its first months)
STATUS_ORDER = {"no data": -1, "OK": 0, "watch": 1, "alert": 2}


def add_watched(rows):
    # The one watched input that is not a model feature: the day's sales relative to the store's 28-day level
    rows = rows.copy()
    rows["relative_sales"] = rows.target / (rows.scale_level + 1)
    return rows


def _clean(values):
    values = np.asarray(values, dtype=float)
    return values[~np.isnan(values)]


def psi(reference, current, kind="number", n_bins=N_BINS):
    # Population Stability Index between two samples of one input (0 = the same distribution)
    reference, current = _clean(reference), _clean(current)
    if len(reference) == 0 or len(current) == 0:
        return np.nan
    if kind == "category":
        values = np.union1d(np.unique(reference), np.unique(current))
        ref = np.array([(reference == v).mean() for v in values])
        cur = np.array([(current == v).mean() for v in values])
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)[1:-1]))   # inner bin edges
        ref = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=len(edges) + 1) / len(reference)
        cur = np.bincount(np.searchsorted(edges, current, side="right"), minlength=len(edges) + 1) / len(current)
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def out_of_range(reference, current):
    # Share of the current values outside the 1st to 99th percentile of the reference (about 0.02 if nothing changed)
    reference, current = _clean(reference), _clean(current)
    if len(reference) == 0 or len(current) == 0:
        return np.nan
    low, high = np.quantile(reference, [0.01, 0.99])
    return float(((current < low) | (current > high)).mean())


def ks_pvalue(reference, current):
    # Two-sample Kolmogorov-Smirnov test: p-value of "both samples come from the same distribution" (for comparison)
    reference, current = _clean(reference), _clean(current)
    return float(stats.ks_2samp(reference, current).pvalue) if len(reference) and len(current) else np.nan


def level_change(reference, current):
    # |ln(mean level now / mean level before)| on the log1p scale of log_level: 0.1 is about 10% more or less
    reference, current = _clean(reference), _clean(current)
    if len(reference) == 0 or len(current) == 0:
        return np.nan
    return float(abs(current.mean() - reference.mean()))


def score(reference, current, column, year_ago=None):
    # The drift score of one input by the check chosen for it (level change: against the same days a year earlier)
    _, check, kind = CHECKS[column]
    if check == "PSI":
        return psi(reference, current, kind)
    if check == "out of range":
        return out_of_range(reference, current)
    return level_change(reference if year_ago is None else year_ago, current)


def window_scores(rows, window_ends, group_cols=()):
    # Scores of every input for every window end and group: current = the 28 days up to the window end,
    # reference = the 365 days before the current window, year_ago = the current days 364 days earlier (same weekdays)
    out = []
    groups = rows.groupby(list(group_cols)) if group_cols else [((), rows)]
    day = np.timedelta64(1, "D")
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        g = g.sort_values("DAY")
        days = g.DAY.to_numpy()
        values = {c: g[c].to_numpy(dtype=float) for c in CHECKS}
        for end in window_ends:
            end64 = np.datetime64(end)
            first = end64 - (WINDOW_DAYS - 1) * day
            cur = slice(np.searchsorted(days, first), np.searchsorted(days, end64, side="right"))
            ref = slice(np.searchsorted(days, first - REFERENCE_DAYS * day), cur.start)
            ago = slice(np.searchsorted(days, first - 364 * day), np.searchsorted(days, end64 - 364 * day, side="right"))
            row = dict(zip(group_cols, key))
            row.update({"window_end": pd.Timestamp(end), "current_days": cur.stop - cur.start,
                        "reference_days": ref.stop - ref.start})
            enough = row["current_days"] > 0 and row["reference_days"] >= MIN_REFERENCE_DAYS
            for c in CHECKS:
                year_ago = values[c][ago] if ago.stop > ago.start else np.array([np.nan])
                row[c] = score(values[c][ref], values[c][cur], c, year_ago) if enough else np.nan
            out.append(row)
    return pd.DataFrame(out)


# Minimum thresholds by the common reading of each score: a warning needs a shift that is large in itself
FLOORS = pd.DataFrame({"watch": {"discount": 0.10, "price_rel": 0.10, "n_other_promo": 0.10, "relative_sales": 0.10,
                                 "log_level": 0.10},
                       "alert": {"discount": 0.25, "price_rel": 0.25, "n_other_promo": 0.25, "relative_sales": 0.25,
                                 "log_level": 0.20}})


def calibrate(scores, group_cols, watch_q=0.95, alert_q=0.99):
    # Thresholds per group (article and store) and input from scores of normal times: watch above the 95th and alert
    # above the 99th percentile of the group's own scores, and never below the floors. A group without scores in normal
    # times (e.g. a store opened later) borrows the median threshold of its article type: it is judged by the usual
    # noise of similar series until it has a history of its own
    out = []
    for c in CHECKS:
        q = scores.groupby(list(group_cols))[c].quantile([watch_q, alert_q]).unstack()
        q.columns = ["watch", "alert"]
        if "type" in group_cols:
            q = q.fillna(q.groupby(level="type").transform("median"))
        q["watch"] = q.watch.fillna(FLOORS.at[c, "watch"]).clip(lower=FLOORS.at[c, "watch"])
        q["alert"] = q.alert.fillna(FLOORS.at[c, "alert"]).clip(lower=FLOORS.at[c, "alert"])
        out.append(q.assign(input=c))
    return pd.concat(out).reset_index()


def status_of(value, watch, alert):
    if pd.isna(value):
        return "no data"
    return "alert" if value > alert else ("watch" if value > watch else "OK")


def add_status(scores, thresholds, group_cols):
    # Status per input and overall (the worst input), and which input is furthest above its alert threshold.
    # Groups without thresholds (e.g. too new in the normal years) get the floors.
    scores = scores.copy()
    ratios = {}
    for c in CHECKS:
        t = thresholds[thresholds.input == c].drop(columns="input")
        th = scores[list(group_cols)].merge(t, on=list(group_cols), how="left")
        watch = th.watch.fillna(FLOORS.at[c, "watch"]).to_numpy()
        alert = th.alert.fillna(FLOORS.at[c, "alert"]).to_numpy()
        scores[f"{c}_status"] = [status_of(v, w, a) for v, w, a in zip(scores[c], watch, alert)]
        ratios[c] = scores[c].to_numpy() / np.where(np.isfinite(alert), alert, np.nan)
    ratio = pd.DataFrame(ratios, index=scores.index)               # 1 = at the alert threshold
    scores["worst_input"] = ratio.fillna(-1.0).idxmax(axis=1).where(ratio.notna().any(axis=1))
    status_cols = [f"{c}_status" for c in CHECKS]
    scores["status"] = scores[status_cols].apply(lambda r: max(r, key=STATUS_ORDER.get), axis=1)
    return scores


def detect_drift(reference, current, thresholds=None, year_ago=None):
    # Compare two datasets input by input: score, thresholds, status, the means, and the KS p-value for comparison.
    # thresholds: a table with index = input and columns watch / alert (default: the floors);
    # year_ago: the same days one year earlier for the level check (if missing: the reference)
    thresholds = FLOORS if thresholds is None else thresholds
    out = []
    for c, (meaning, check, _) in CHECKS.items():
        value = score(reference[c], current[c], c, None if year_ago is None else year_ago[c])
        out.append({"input": c, "meaning": meaning, "check": check, "score": value,
                    "watch above": thresholds.at[c, "watch"], "alert above": thresholds.at[c, "alert"],
                    "status": status_of(value, thresholds.at[c, "watch"], thresholds.at[c, "alert"]),
                    "reference mean": reference[c].mean(), "current mean": current[c].mean(),
                    "KS p-value": ks_pvalue(reference[c], current[c])})
    return pd.DataFrame(out).set_index("input")
