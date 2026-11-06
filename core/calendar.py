"""US equity trading calendar and announcement-timing rules.

Historical sessions come from the benchmark's actual price history (the
ground truth of which days traded). For future dates (planned exits, upcoming
earnings) we extend with a rule-based NYSE holiday calendar.

Timing rules (all comparisons in America/New_York):

* ``BMO``    – accepted before 09:30 → market can react at the open of T.
* ``DURING`` – accepted 09:30–16:00 → partial reaction on T.
* ``AMC``    – accepted at/after 16:00 → first reaction at the open of T+1.
* Non-trading-day acceptance (weekend / holiday) behaves like AMC of the
  previous session: first reaction at the next session's open.

The strategy only makes decisions *after the close* of a session and fills at
the next session (MOO entries / MOC exits), so:

* SUE becomes tradable at the first session whose **open is strictly after**
  ``available_time`` (BMO releases can optionally enter that same morning).
* EAR uses days −1..+1 around day0 (= first session on/after the local
  announcement date), so it is only observable at the **close of day0+1**
  and the earliest entry is the open of **day0+2**.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)


# --------------------------------------------------------------------------
# NYSE holiday rules (full-day closures). Good enough for scheduling future
# exits; historical sessions always come from actual price data.
# --------------------------------------------------------------------------
def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    while d.weekday() != weekday:
        d += timedelta(days=1)
    return d + timedelta(weeks=n - 1)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    d = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def _easter(year: int) -> date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


@lru_cache(maxsize=None)
def nyse_holidays(year: int) -> frozenset[date]:
    hs = {
        _observed(date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),  # MLK
        _nth_weekday(year, 2, 0, 3),  # Presidents
        _easter(year) - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),  # Memorial
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),  # Labor
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),
    }
    if year >= 2022:
        hs.add(_observed(date(year, 6, 19)))
    # New Year observed on Fri Dec 31 is NOT a closure by NYSE rule
    hs = {h for h in hs if not (h.month == 12 and h.day == 31)}
    return frozenset(hs)


def is_rule_session(d: date) -> bool:
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


class TradingCalendar:
    """Ordered list of sessions with O(log n) navigation."""

    def __init__(self, sessions: pd.DatetimeIndex | list, extend_to: date | None = None) -> None:
        idx = pd.DatetimeIndex(pd.to_datetime(list(sessions))).normalize().unique().sort_values()
        n_hist = len(idx)
        if extend_to is not None:
            last = idx[-1].date() if len(idx) else date.today()
            extra = []
            d = last + timedelta(days=1)
            while d <= extend_to:
                if is_rule_session(d):
                    extra.append(pd.Timestamp(d))
                d += timedelta(days=1)
            if extra:
                idx = idx.append(pd.DatetimeIndex(extra))
        self.sessions = idx
        self._arr = idx.values.astype("datetime64[D]")
        self.n_historical = n_hist  # sessions backed by actual data; the rest are rule-based future sessions

    @classmethod
    def from_rules(cls, start: date, end: date) -> "TradingCalendar":
        days = pd.bdate_range(start, end)
        return cls([d for d in days if is_rule_session(d.date())])

    def __len__(self) -> int:
        return len(self.sessions)

    def _d(self, d) -> np.datetime64:
        return np.datetime64(pd.Timestamp(d).date(), "D")

    def index_on_or_after(self, d) -> int | None:
        i = int(np.searchsorted(self._arr, self._d(d), side="left"))
        return i if i < len(self._arr) else None

    def index_on_or_before(self, d) -> int | None:
        i = int(np.searchsorted(self._arr, self._d(d), side="right")) - 1
        return i if i >= 0 else None

    def is_session(self, d) -> bool:
        i = self.index_on_or_after(d)
        return i is not None and self._arr[i] == self._d(d)

    def session(self, i: int | None) -> pd.Timestamp | None:
        if i is None or i < 0 or i >= len(self.sessions):
            return None
        return self.sessions[i]

    def next_session(self, d) -> pd.Timestamp | None:
        i = int(np.searchsorted(self._arr, self._d(d), side="right"))
        return self.session(i)

    def prev_session(self, d) -> pd.Timestamp | None:
        i = int(np.searchsorted(self._arr, self._d(d), side="left")) - 1
        return self.session(i)

    def offset(self, d, n: int) -> pd.Timestamp | None:
        """Session n sessions after the session on/after d (n may be negative)."""
        i = self.index_on_or_after(d)
        if i is None:
            return None
        return self.session(i + n)

    def sessions_between(self, a, b) -> int:
        """Number of sessions in (a, b]."""
        ia = int(np.searchsorted(self._arr, self._d(a), side="right"))
        ib = int(np.searchsorted(self._arr, self._d(b), side="right"))
        return ib - ia


# --------------------------------------------------------------------------
# Announcement timing
# --------------------------------------------------------------------------
def to_utc_naive(ts) -> pd.Timestamp | None:
    if ts is None or (isinstance(ts, float) and np.isnan(ts)):
        return None
    t = pd.Timestamp(ts)
    if pd.isna(t):
        return None
    if t.tzinfo is None:
        return t
    return t.tz_convert("UTC").tz_localize(None)


def utc_to_local(ts_utc) -> pd.Timestamp:
    t = pd.Timestamp(ts_utc)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert(NY)


def classify_timing(available_utc, cal: TradingCalendar) -> str:
    """BMO / DURING / AMC / NON_SESSION for an acceptance timestamp (UTC)."""
    loc = utc_to_local(available_utc)
    in_hist = len(cal) > 0 and loc.date() <= cal.sessions[-1].date()
    if (in_hist and not cal.is_session(loc.date())) or (not in_hist and not is_rule_session(loc.date())):
        return "NON_SESSION"
    t = loc.time()
    if t < MARKET_OPEN:
        return "BMO"
    if t < MARKET_CLOSE:
        return "DURING"
    return "AMC"


def session_open_utc(session: pd.Timestamp) -> pd.Timestamp:
    loc = datetime.combine(pd.Timestamp(session).date(), MARKET_OPEN, tzinfo=NY)
    return pd.Timestamp(loc).tz_convert("UTC").tz_localize(None)


def session_close_utc(session: pd.Timestamp) -> pd.Timestamp:
    loc = datetime.combine(pd.Timestamp(session).date(), MARKET_CLOSE, tzinfo=NY)
    return pd.Timestamp(loc).tz_convert("UTC").tz_localize(None)


def first_tradable_session(available_utc, cal: TradingCalendar) -> pd.Timestamp | None:
    """First session whose OPEN is strictly after the information became available."""
    loc = utc_to_local(available_utc)
    i = cal.index_on_or_after(loc.date())
    while i is not None and i < len(cal):
        s = cal.session(i)
        if session_open_utc(s) > to_utc_naive(available_utc):
            return s
        i += 1
    return None


def announcement_day0(available_utc, cal: TradingCalendar) -> pd.Timestamp | None:
    """Day 0 for the EAR window: first session on/after the local announcement date.

    For AMC releases day0 is the announcement date itself, so the window
    [day0-1, day0+1] contains the first reaction day (day0+1).
    """
    loc = utc_to_local(available_utc)
    return cal.session(cal.index_on_or_after(loc.date()))


def signal_timeline(available_utc, cal: TradingCalendar, signal_mode: str = "composite",
                    bmo_same_day_entry: bool = False) -> dict:
    """Return the full point-in-time timeline for one announcement.

    Keys: timing, day0, ear_end (close needed for EAR), observable_date (the
    session after whose close the signal is fully known), entry_date (the
    first session the strategy may trade at the open).
    """
    timing = classify_timing(available_utc, cal)
    day0 = announcement_day0(available_utc, cal)
    first_open = first_tradable_session(available_utc, cal)
    out = {"timing": timing, "day0": day0, "ear_end": None, "observable_date": None, "entry_date": None,
           "first_tradable": first_open}
    if day0 is None:
        return out
    i0 = cal.index_on_or_after(day0)
    ear_end = cal.session(i0 + 1)
    out["ear_end"] = ear_end
    if signal_mode == "sue_only":
        if first_open is None:
            return out
        if timing == "BMO" and bmo_same_day_entry:
            # pre-market release: order placed pre-open, filled at the open of T
            entry = first_open
            out["preopen_entry"] = True
        else:
            # decision after the first close at/after availability, trade next open
            i = cal.index_on_or_after(utc_to_local(available_utc).date())
            decision = cal.session(i)
            while decision is not None and session_close_utc(decision) < to_utc_naive(available_utc):
                i += 1
                decision = cal.session(i)
            entry = cal.next_session(decision) if decision is not None else None
        out["entry_date"] = entry
        out["observable_date"] = cal.prev_session(entry) if entry is not None else None
    else:
        if ear_end is None:
            return out
        out["observable_date"] = ear_end
        out["entry_date"] = cal.session(i0 + 2)
    return out
