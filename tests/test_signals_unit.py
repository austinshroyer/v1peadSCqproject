"""Unit tests: SUE, quarterisation, PIT series, event construction, EAR arithmetic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.earnings import (as_of_series, build_events_for_company, compute_sue, quarter_number,
                           quarterize_facts)


# ---------------------------------------------------------------- SUE -----
def _hist(vals: dict[int, float]) -> pd.Series:
    return pd.Series(vals, dtype=float)


def test_sue_seasonal_random_walk_with_drift():
    # quarters 0..11 known; current q = 12
    eps = {q: 1.0 + 0.1 * q for q in range(12)}  # YoY change always 0.4
    eps[5] += 0.05  # perturb so sigma > 0
    h = _hist(eps)
    res = compute_sue(h, 12, 2.6, window=8, min_obs=6, sigma_floor=1e-6)
    diffs = [eps[j] - eps[j - 4] for j in range(4, 12)]
    expected = eps[8] + np.mean(diffs)
    sigma = np.std(diffs, ddof=1)
    assert res.n_obs == 8
    assert res.expected_eps == pytest.approx(expected)
    assert res.sigma == pytest.approx(sigma)
    assert res.sue_raw == pytest.approx((2.6 - expected) / sigma)


def test_sue_requires_minimum_history():
    h = _hist({q: 1.0 for q in range(6, 12)})  # only 2 YoY diffs possible
    res = compute_sue(h, 12, 1.2, min_obs=6)
    assert np.isnan(res.sue_raw)
    assert res.flag.startswith("insufficient_history")


def test_sue_missing_prior_year_quarter():
    h = _hist({q: 1.0 for q in range(0, 12) if q != 8})
    res = compute_sue(h, 12, 1.0)
    assert np.isnan(res.sue_raw) and res.flag == "missing_eps_q-4"


def test_sue_zero_dispersion_uses_floor_not_division_by_zero():
    h = _hist({q: 1.0 for q in range(12)})  # identical EPS → sigma 0
    res = compute_sue(h, 12, 1.10, sigma_floor=0.01)
    assert np.isfinite(res.sue_raw)
    assert res.sue_raw == pytest.approx(10.0)
    assert "sigma_floored" in res.flag


def test_sue_ignores_current_quarter_in_history():
    h = _hist({q: 1.0 + (0.01 * q) ** 2 for q in range(13)})
    with_cur = compute_sue(h, 12, 5.0)
    without = compute_sue(h.drop(12), 12, 5.0)
    assert with_cur.sue_raw == pytest.approx(without.sue_raw)


# ---------------------------------------------------- quarterisation -----
def _fact(start, end, val, accn, filed, form="10-Q", fp="Q1"):
    return {"start": start, "end": end, "val": val, "accn": accn, "filed": filed, "form": form, "fy": 2023, "fp": fp}


def test_q4_derived_from_fy_minus_9m_ytd():
    rows = [
        _fact("2023-01-01", "2023-03-31", 0.10, "a1", "2023-05-01"),
        _fact("2023-01-01", "2023-06-30", 0.30, "a2", "2023-08-01", fp="Q2"),
        _fact("2023-04-01", "2023-06-30", 0.20, "a2", "2023-08-01", fp="Q2"),
        _fact("2023-01-01", "2023-09-30", 0.60, "a3", "2023-11-01", fp="Q3"),
        _fact("2023-07-01", "2023-09-30", 0.30, "a3", "2023-11-01", fp="Q3"),
        _fact("2023-01-01", "2023-12-31", 1.00, "a4", "2024-02-20", form="10-K", fp="FY"),
    ]
    q = quarterize_facts(pd.DataFrame(rows))
    q4 = q[q["period_end"] == pd.Timestamp("2023-12-31").date()]
    assert len(q4) == 1
    assert q4.iloc[0]["value"] == pytest.approx(0.40)
    assert bool(q4.iloc[0]["derived"]) is True
    assert q4.iloc[0]["accession"] == "a4"


def test_ytd_difference_never_uses_prior_filed_later():
    # the 9M figure is only filed AFTER the 10-K → Q4 cannot be derived from it
    rows = [
        _fact("2023-01-01", "2023-09-30", 0.60, "a3", "2024-03-15", fp="Q3"),
        _fact("2023-01-01", "2023-12-31", 1.00, "a4", "2024-02-20", form="10-K", fp="FY"),
    ]
    q = quarterize_facts(pd.DataFrame(rows))
    assert q[q["period_end"] == pd.Timestamp("2023-12-31").date()].empty


def test_as_of_series_hides_restatements_until_filed():
    v = pd.DataFrame({
        "period_end": [pd.Timestamp("2022-03-31").date()] * 2,
        "value": [0.50, 0.55],
        "available_time": [pd.Timestamp("2022-05-01 20:00"), pd.Timestamp("2023-05-01 20:00")],
    })
    qn = quarter_number("2022-03-31")
    assert as_of_series(v, pd.Timestamp("2022-06-01"))[qn] == pytest.approx(0.50)
    assert as_of_series(v, pd.Timestamp("2023-06-01"))[qn] == pytest.approx(0.55)
    assert as_of_series(v, pd.Timestamp("2022-04-01")).empty


def test_quarter_number_robust_to_52_53_week_years():
    assert quarter_number("2023-12-30") == quarter_number("2023-12-31") == quarter_number("2024-01-02")
    assert quarter_number("2024-03-30") == quarter_number("2023-12-31") + 1


# ------------------------------------------------------ event builder -----
def _qf(period_end, val, accn, avail, form="10-Q"):
    return {"metric": "eps_diluted", "period_end": pd.Timestamp(period_end).date(), "value": val, "accession": accn,
            "form": form, "available_time": pd.Timestamp(avail), "derived": False, "fiscal_year": 2023,
            "fiscal_period": "Q1"}


def test_event_uses_8k_before_periodic_report_and_conservative_time():
    qf = pd.DataFrame([_qf("2023-03-31", 0.25, "10q-1", "2023-05-10 20:15")])
    filings = pd.DataFrame([
        {"accession": "8k-1", "form": "8-K", "items": "2.02,9.01", "acceptance_utc": pd.Timestamp("2023-05-02 20:05"),
         "filing_date": pd.Timestamp("2023-05-02").date(), "primary_document": "pr.htm"},
        {"accession": "10q-1", "form": "10-Q", "items": "", "acceptance_utc": pd.Timestamp("2023-05-10 20:15"),
         "filing_date": pd.Timestamp("2023-05-10").date(), "primary_document": "q.htm"},
    ])
    ev = build_events_for_company(1, "TST", "Test", filings, qf)
    assert len(ev) == 1
    r = ev.iloc[0]
    assert r["classification"] == "8K_ITEM_2.02"
    assert r["available_time_utc"] == pd.Timestamp("2023-05-02 20:05")
    assert r["eps"] == pytest.approx(0.25)
    assert "eps_from_periodic_report" in r["data_flags"]
    assert r["eps_source_lag_days"] == pytest.approx(8.0069, rel=1e-3)


def test_event_without_8k_uses_periodic_report_time():
    qf = pd.DataFrame([_qf("2023-03-31", 0.25, "10q-1", "2023-05-10 20:15")])
    ev = build_events_for_company(1, "TST", "Test", pd.DataFrame(columns=["accession", "form", "items",
                                  "acceptance_utc", "filing_date", "primary_document"]), qf)
    assert ev.iloc[0]["classification"] == "PERIODIC_REPORT"
    assert ev.iloc[0]["available_time_utc"] == pd.Timestamp("2023-05-10 20:15")


def test_late_8k_is_assigned_to_the_prior_quarter_not_the_next():
    qf = pd.DataFrame([_qf("2022-12-31", 0.9, "10k", "2023-04-14 20:00", "10-K"),
                       _qf("2023-03-31", 0.3, "10q", "2023-05-12 20:00")])
    filings = pd.DataFrame([
        {"accession": "8k-q4", "form": "8-K", "items": "2.02", "acceptance_utc": pd.Timestamp("2023-04-05 20:00"),
         "filing_date": pd.Timestamp("2023-04-05").date(), "primary_document": ""},
        {"accession": "8k-q1", "form": "8-K", "items": "2.02", "acceptance_utc": pd.Timestamp("2023-05-08 20:00"),
         "filing_date": pd.Timestamp("2023-05-08").date(), "primary_document": ""},
    ])
    ev = build_events_for_company(1, "TST", "Test", filings, qf).set_index("fiscal_period_end")
    assert ev.loc[pd.Timestamp("2022-12-31").date(), "accession"] == "8k-q4"
    assert ev.loc[pd.Timestamp("2023-03-31").date(), "accession"] == "8k-q1"
