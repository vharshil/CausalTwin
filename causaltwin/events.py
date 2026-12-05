"""Event logs -> time series, so the causal engine can use them (heterogeneous data).

Operations produce two kinds of data:
  * time series  - one row per time step (sensor readings, hourly KPIs)
  * event logs   - one row per thing that happened, at irregular times
                   ("maintenance done", "new deploy", "campaign launched", "carrier incident")

`events_to_series` puts each event on the time step it belongs to (the last step at or before the
event) and creates one column per event type: the number of such events in that step, or the sum
of an optional value column (e.g. size of a plan change). PCMCI then tests every event column like
any other variable: does it still predict the future after everything else is accounted for?
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd


def _slug(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_")
    return s or "event"


def _as_number(x: pd.Series) -> Optional[np.ndarray]:
    """Numeric times stay numeric; anything parseable as a date becomes seconds since epoch."""
    if pd.api.types.is_numeric_dtype(x):
        return x.to_numpy(dtype=float)
    dt = pd.to_datetime(x, errors="coerce")
    if dt.notna().mean() < 0.9:
        return None
    return (dt - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=float)


def events_to_series(series_times: pd.Series, events: pd.DataFrame, time_col: str, name_col: str,
                     value_col: Optional[str] = None, prefix: str = "event_") -> pd.DataFrame:
    """One column per event type, aligned row-by-row with `series_times`.

    Raises ValueError if the two time columns cannot be compared (e.g. one numeric, one not a date)."""
    st = _as_number(series_times)
    et = _as_number(events[time_col])
    if st is None or et is None:
        raise ValueError("Could not read the time columns as numbers or dates.")
    if pd.api.types.is_numeric_dtype(series_times) != pd.api.types.is_numeric_dtype(events[time_col]):
        raise ValueError("One time column is numeric and the other is a date. Use the same kind in both files.")
    order = np.argsort(st)
    s_sorted = st[order]
    step = float(np.median(np.diff(s_sorted))) if len(s_sorted) > 1 else 1.0
    pos_sorted = np.searchsorted(s_sorted, et, side="right") - 1
    ok = (pos_sorted >= 0) & (et < s_sorted[-1] + step) & ~np.isnan(et)
    rows = np.full(len(et), -1)
    rows[ok] = order[pos_sorted[ok]]
    vals = (pd.to_numeric(events[value_col], errors="coerce").fillna(0.0).to_numpy(float)
            if value_col else np.ones(len(events)))
    names = events[name_col].astype(str).to_numpy()
    out = {}
    for nm in sorted(set(names)):
        col = np.zeros(len(st))
        m = (names == nm) & ok
        np.add.at(col, rows[m], vals[m])
        out[prefix + _slug(nm)] = col
    return pd.DataFrame(out, index=series_times.index)
