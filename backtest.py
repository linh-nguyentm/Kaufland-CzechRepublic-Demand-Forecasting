"""Historical backtesting of retraining strategies (Week 5, Part 3), with the Week 4 pipeline (forecast_pipeline.py).

Production is simulated day by day over the test year:
- on each retraining day R the global model of each article type is fitted on the days before R (all of them:
  "expanding", or only the last N months: "rolling"), as the engineering team would do on that day;
- the forecast of day D is made on D - 3 with the latest model retrained on or before D - 3 (T+3: nothing that was
  not known on D - 3 is used, neither in the features nor in the model);
- a "static" model is retrained never: it is fitted once before the test year.
"""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

import forecast_pipeline as fp


@dataclass(frozen=True)
class Strategy:
    name: str
    every: str = "never"          # never / week / month / quarter / drift (when many series are in drift alert)
    window_months: int = 0        # 0 = expanding (all history before the retraining day)

    @property
    def label(self):
        window = "all history" if self.window_months == 0 else f"last {self.window_months} months"
        if self.every == "never":
            return "static (trained once)"
        if self.every == "drift":
            return f"on a drift alarm, {window}"
        return f"every {self.every}, {window}"


def retrain_days(strategy, first, last, drift_days=None):
    # The retraining days of a strategy in [first, last]; `first` is always one (the model before the test year)
    if strategy.every == "never":
        return [first]
    if strategy.every == "drift":
        return sorted({first, *[d for d in (drift_days or []) if first < d <= last]})
    step = {"week": pd.DateOffset(weeks=1), "month": pd.DateOffset(months=1), "quarter": pd.DateOffset(months=3)}[strategy.every]
    days, d = [], first
    while d <= last:
        days.append(d)
        d = d + step
    return days


def run(strategy, pools, test_rows, type_of, first, last, drift_days=None, settings=None, half_life_days=None):
    # Backtest one strategy. pools: training rows per article type (usable days); test_rows: the rows to forecast
    # (usable days of the test year). half_life_days: weight recent training days more (a day half_life_days older
    # counts half). Returns the forecasts and one line per retraining (rows, seconds)
    days = retrain_days(strategy, first, last, drift_days)
    model_day = pd.Series(pd.to_datetime(days)).searchsorted(test_rows.DAY - pd.Timedelta(days=fp.H), side="right") - 1
    test_rows = test_rows.assign(retrained_on=np.asarray(days, dtype="datetime64[ns]")[np.clip(model_day, 0, None)])
    forecasts, log = [], []
    for day in days:
        todo = test_rows[test_rows.retrained_on == day]
        if todo.empty:
            continue
        for article_type, pool in pools.items():
            rows = todo[todo.article.map(type_of) == article_type]
            if rows.empty:
                continue
            start = day - pd.DateOffset(months=strategy.window_months) if strategy.window_months else pool.DAY.min()
            train = pool[(pool.DAY < day) & (pool.DAY >= start)]
            t0 = time.time()
            weight = None if half_life_days is None else 0.5 ** ((day - train.DAY).dt.days.to_numpy() / half_life_days)
            model = fp.GlobalModel(settings).fit(train, sample_weight=weight)
            seconds = time.time() - t0
            forecasts.append(rows[["article", "store", "DAY", "target", "is_promo", "retrained_on"]].assign(
                forecast=model.predict(rows)))
            log.append({"retrained_on": day, "type": article_type, "training_days": len(train), "seconds": seconds})
    out = pd.concat(forecasts, ignore_index=True).rename(columns={"target": "actual"})
    return out.assign(strategy=strategy.label), pd.DataFrame(log).assign(strategy=strategy.label)


def window_average(test_rows, column, label):
    # A forecast without a model (mentor feedback, Week 4): the average of the store's own recent days
    out = test_rows[["article", "store", "DAY", "target", "is_promo"]].rename(columns={"target": "actual"})
    return out.assign(forecast=test_rows[column].to_numpy(), retrained_on=pd.NaT, strategy=label)


def level_correction(forecasts, days=28, low=0.5, high=2.0):
    # Rescale each series' forecast by actual / forecast of its own last `days` days known on D - 3 (sales of D - 3
    # and before): a fast reaction to a level shift that the model has not learned yet
    out = []
    for _, g in forecasts.sort_values("DAY").groupby(["article", "store"]):
        a = g.set_index("DAY").actual.asfreq("D")
        f = g.set_index("DAY").forecast.asfreq("D")
        known_a = a.shift(fp.H).rolling(days, min_periods=7).sum()
        known_f = f.where(a.notna()).shift(fp.H).rolling(days, min_periods=7).sum()
        factor = (known_a / known_f).clip(low, high).fillna(1.0)
        out.append(g.assign(forecast=g.forecast.to_numpy() * factor.reindex(g.DAY).to_numpy()))
    return pd.concat(out, ignore_index=True)
