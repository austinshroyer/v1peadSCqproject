"""Deterministic synthetic dataset for demo mode and tests.

!!! SYNTHETIC DATA – NOT MARKET DATA !!!
Every ticker is prefixed ``DMO`` / named "Demo ... (SYNTHETIC)". The data
generating process deliberately *contains* a post-earnings drift (controlled
by ``pead_strength``) so the full pipeline has something to find. Backtest
results on demo data therefore say nothing about real markets – they only
demonstrate that the machinery works.

The generator emits SEC-shaped JSON payloads (submissions + companyfacts),
FMP-style vendor rows (consensus estimates, forward-calendar snapshots,
profiles) and yfinance-shaped price frames, and pushes them through the *same* parsers,
event builder and feature builder that real data uses. It also embeds edge
cases: derived Q4 EPS (FY − 9M YTD), restated comparatives, AMC/BMO/intraday
and weekend filings, 8-K-less filers, a 2-for-1 split, a delisting, a SPAC and
an ADR (both must be excluded from the universe).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from collectors.sec_collector import parse_companyfacts, parse_submissions
from core.calendar import TradingCalendar
from core.database import connect, init_db, set_meta, upsert_df
from core.logging_utils import get_logger
from pipeline.ingest import rebuild_earnings_events, refresh_processed

log = get_logger(__name__)
NY = ZoneInfo("America/New_York")

SECTORS = [(3674, "Technology"), (2834, "Health Care"), (3560, "Industrials"), (5812, "Consumer Discretionary"),
           (6022, "Financials"), (1311, "Energy"), (2080, "Consumer Staples"), (4911, "Utilities"),
           (7372, "Technology"), (6798, "Real Estate")]


@dataclass
class DemoSpec:
    n_companies: int = 250
    start: date = date(2012, 1, 3)
    end: date | None = None  # default: last weekday before today
    seed: int = 7
    pead_strength: float = 1.0  # 0 disables the injected drift
    benchmark: str = "IWM"


def _local_to_utc(d: date, t: time) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(d, t, tzinfo=NY)).tz_convert("UTC").tz_localize(None)


def generate(spec: DemoSpec) -> dict:
    rng = np.random.default_rng(spec.seed)
    end = spec.end or (date.today() - timedelta(days=1))
    cal = TradingCalendar.from_rules(spec.start, end)
    days = cal.sessions
    T = len(days)

    # ---- market + sector factors ------------------------------------------
    mkt = rng.normal(0.00035, 0.0125, T)
    # a couple of stress episodes so drawdown controls get exercised
    for s0, ln, sh in [(int(T * 0.35), 25, -0.012), (int(T * 0.62), 40, -0.009)]:
        mkt[s0:s0 + ln] += sh
    sect_f = {s: rng.normal(0, 0.006, T) for _, s in SECTORS}
    bench_close = 80 * np.exp(np.cumsum(mkt))
    bench = pd.DataFrame({"ticker": spec.benchmark, "date": days.date, "close": bench_close})
    bench["adj_close"] = bench["close"]
    bench["open"] = bench["close"] / np.exp(mkt) * np.exp(rng.normal(0, 0.002, T))
    bench["high"] = bench[["open", "close"]].max(axis=1) * (1 + np.abs(rng.normal(0, 0.003, T)))
    bench["low"] = bench[["open", "close"]].min(axis=1) * (1 - np.abs(rng.normal(0, 0.003, T)))
    bench["volume"] = rng.lognormal(17, 0.3, T)
    bench["source"] = "synthetic"

    companies, sub_payloads, cf_payloads, price_frames, split_rows = [], [], [], [], []
    # synthetic FMP-style vendor data uses its own RNG so the core synthetic market is unchanged
    frng = np.random.default_rng(spec.seed + 1000)
    fmp_earn, fmp_cal, fmp_prof = [], [], []
    for i in range(spec.n_companies):
        cik = 9_000_000 + i
        ticker = f"DMO{i:03d}"
        sic, sector = SECTORS[i % len(SECTORS)]
        special = None
        if i == spec.n_companies - 1:
            special, sic = "spac", 6770
        elif i == spec.n_companies - 2:
            special = "adr"
        beta = rng.uniform(0.7, 1.5)
        idio = rng.uniform(0.018, 0.04)
        log_mcap0 = rng.uniform(np.log(4e7), np.log(2.6e9))
        price0 = float(np.exp(rng.uniform(np.log(4), np.log(60))))
        shares0 = float(np.exp(log_mcap0) / price0)
        eps_level = rng.normal(0.25, 0.35)
        eps_noise = abs(rng.normal(0.06, 0.03)) + 0.01
        eps_trend = rng.normal(0.004, 0.01)
        fye_offset = 0  # Dec fiscal year end
        uses_8k = rng.random() > 0.15
        delist_at = int(T * rng.uniform(0.5, 0.8)) if i == 3 else None
        split_at = int(T * rng.uniform(0.3, 0.7)) if i in (5, 17) else None

        # ---- quarterly fundamentals --------------------------------------
        q_ends = pd.date_range(pd.Timestamp(spec.start) - pd.DateOffset(years=3), end, freq="QE-DEC")
        eps, surprises, ann = [], [], []
        seasonal = rng.normal(0, 0.05, 4)
        for k, qe in enumerate(q_ends):
            base = eps_level + seasonal[qe.quarter - 1] + eps_trend * k
            shock = rng.normal(0, eps_noise)
            if k >= 4:
                e = eps[k - 4] + eps_trend * 4 + shock
            else:
                e = base + shock
            eps.append(round(float(e), 2))
            surprises.append(shock / eps_noise)
            lag = int(rng.integers(22, 46)) if qe.quarter != 4 else int(rng.integers(35, 62))
            ann_date = (qe + pd.Timedelta(days=lag)).date()
            r = rng.random()
            if r < 0.45:
                t = time(16, int(rng.integers(1, 59)))  # AMC
            elif r < 0.85:
                t = time(int(rng.integers(6, 9)), int(rng.integers(0, 59)))  # BMO
            elif r < 0.95:
                t = time(int(rng.integers(10, 15)), 15)  # intraday
            else:
                ann_date = ann_date + timedelta(days=(5 - ann_date.weekday()) % 7)  # a Saturday filing
                t = time(11, 0)
            ann.append(_local_to_utc(ann_date, t))
        for k, qe in enumerate(q_ends):
            if special is not None:
                break
            a_loc = pd.Timestamp(ann[k]).tz_localize("UTC").tz_convert(NY)
            if a_loc.date() > end:
                break
            # consensus ≈ the predictable part of EPS; street EPS ≈ GAAP + small adjustment
            est = eps[k] - surprises[k] * eps_noise + frng.normal(0, 0.3 * eps_noise)
            fmp_earn.append({"symbol": ticker, "date": a_loc.date(), "eps_actual": round(eps[k] + abs(frng.normal(0, 0.02)), 2),
                             "eps_estimated": round(est, 2), "revenue_actual": np.nan, "revenue_estimated": np.nan,
                             "report_time": "AMC" if a_loc.hour >= 16 else ("BMO" if a_loc.hour < 9 else None)})
            # vendors post an (estimated) next date shortly after the previous report → snapshot then (PIT)
            prev_loc = pd.Timestamp(ann[k - 1]).tz_localize("UTC").tz_convert(NY).date() if k > 0 else None
            snap = prev_loc + timedelta(days=int(frng.integers(1, 4))) if prev_loc else None
            if snap is not None and snap >= spec.start:
                fmp_cal.append({"snapshot_date": snap, "symbol": ticker, "date": a_loc.date(),
                                "eps_estimated": round(est, 2), "fetched_at": pd.Timestamp(snap) + pd.Timedelta(hours=23)})
        if special is None:
            fmp_prof.append({"cik": cik, "fmp_sector": {"Technology": "Technology", "Health Care": "Healthcare",
                             "Financials": "Financial Services", "Consumer Discretionary": "Consumer Cyclical",
                             "Consumer Staples": "Consumer Defensive", "Real Estate": "Real Estate"}.get(sector, sector),
                             "fmp_is_etf": False, "fmp_is_adr": False, "fmp_is_fund": False})
        revenue = [max(1e6, float(np.exp(log_mcap0) * rng.uniform(0.15, 0.4) / 4 * (1 + 0.01 * k + rng.normal(0, 0.05))))
                   for k in range(len(q_ends))]

        # ---- prices with injected post-announcement drift ---------------
        r_idio = rng.normal(0, idio, T)
        drift = np.zeros(T)
        jump = np.zeros(T)
        for k, a in enumerate(ann):
            a_local = pd.Timestamp(a).tz_localize("UTC").tz_convert(NY)
            i_r = cal.index_on_or_after(a_local.date())
            if i_r is None:
                continue
            if a_local.time() >= time(16, 0) or a_local.weekday() >= 5:
                i_r = i_r + 1 if a_local.weekday() < 5 else i_r
            if i_r >= T:
                continue
            s = float(np.clip(surprises[k], -4, 4))
            jump[i_r] += 0.025 * s + rng.normal(0, 0.03)
            d_end = min(T, i_r + 61)
            drift[i_r + 1:d_end] += spec.pead_strength * 0.00045 * s
        # + σ²/2 offsets volatility drag so synthetic prices do not decay mechanically
        ret = beta * (mkt - 0.0003) + sect_f[sector] + r_idio + 0.5 * idio ** 2 + 0.0001 + drift + jump
        ret = np.clip(ret, -0.6, 1.5)
        close = price0 * np.exp(np.cumsum(np.log1p(ret)))
        open_ = np.empty(T)
        open_[0] = close[0]
        open_[1:] = close[:-1] * np.exp(np.log1p(jump[1:]) * 0.8 + rng.normal(0, 0.004, T - 1))
        hl = np.abs(rng.normal(0, idio * 0.25, T)) + 0.002
        high = np.maximum(open_, close) * (1 + hl)
        low = np.minimum(open_, close) * (1 - hl * rng.uniform(0.5, 1.0, T))
        dollar_vol = np.exp(log_mcap0) * rng.uniform(0.002, 0.01) * rng.lognormal(0, 0.5, T)
        dollar_vol *= (1 + 3 * (np.abs(jump) > 0.02))
        volume = dollar_vol / close
        # dividends: a few payers → adj_close differs from close
        adj = close.copy()
        if i % 4 == 0:
            factor = np.exp(-np.arange(T)[::-1] * 0.00008)
            adj = close * factor
        n_keep = delist_at or T
        df = pd.DataFrame({"ticker": ticker, "date": days.date[:n_keep], "open": open_[:n_keep], "high": high[:n_keep],
                           "low": low[:n_keep], "close": close[:n_keep], "adj_close": adj[:n_keep],
                           "volume": volume[:n_keep], "source": "synthetic"})
        shares_path = np.full(T, shares0)
        if split_at is not None:
            # raw prices halve at the split; vendor series are split-ADJUSTED, so the
            # stored series stays continuous while raw shares double from the ex-date
            shares_path[split_at:] *= 2
            df.loc[df.index < split_at, ["open", "high", "low", "close", "adj_close"]] /= 2.0
            df.loc[df.index < split_at, "volume"] *= 2.0
            split_rows.append({"ticker": ticker, "date": days[split_at].date(), "action": "split", "value": 2.0,
                               "source": "synthetic"})
        price_frames.append(df)

        # ---- SEC-shaped payloads ------------------------------------------
        filings = {"accessionNumber": [], "filingDate": [], "reportDate": [], "acceptanceDateTime": [], "form": [],
                   "items": [], "primaryDocument": [], "isXBRL": []}
        facts_eps, facts_rev, facts_ni, facts_ocf, facts_assets, dei = [], [], [], [], [], []
        acc_n = 0

        def add_filing(form, when_utc, items="", report=None):
            nonlocal acc_n
            acc_n += 1
            acc = f"{cik:010d}-{when_utc.year % 100:02d}-{acc_n:06d}"
            filings["accessionNumber"].append(acc)
            filings["filingDate"].append(when_utc.tz_localize("UTC").tz_convert(NY).strftime("%Y-%m-%d"))
            filings["reportDate"].append(report or "")
            filings["acceptanceDateTime"].append(when_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z"))
            filings["form"].append(form)
            filings["items"].append(items)
            filings["primaryDocument"].append(f"{ticker.lower()}-{acc_n}.htm")
            filings["isXBRL"].append(1 if form.startswith("10") else 0)
            return acc

        for k, qe in enumerate(q_ends):
            a = ann[k]
            if a.date() > end:
                break
            if special == "adr":
                add_filing("6-K", a)
                continue
            if uses_8k:
                add_filing("8-K", a, items="2.02,9.01", report=qe.strftime("%Y-%m-%d"))
            rep_time = a + pd.Timedelta(days=int(rng.integers(1, 12)), hours=int(rng.integers(0, 5)))
            if rep_time.date() > end:
                break
            form = "10-K" if qe.quarter == 4 else "10-Q"
            acc = add_filing(form, rep_time, report=qe.strftime("%Y-%m-%d"))
            filed = rep_time.tz_localize("UTC").tz_convert(NY).strftime("%Y-%m-%d")
            fy, fp = qe.year, ("FY" if qe.quarter == 4 else f"Q{qe.quarter}")
            q_start = (qe - pd.offsets.QuarterBegin(startingMonth=1)).normalize()
            y_start = pd.Timestamp(qe.year, 1, 1)

            def f(val, start, end_, accn=acc):
                return {"start": start.strftime("%Y-%m-%d"), "end": end_.strftime("%Y-%m-%d"), "val": val,
                        "accn": accn, "fy": fy, "fp": fp, "form": form, "filed": filed}

            if form == "10-Q":
                facts_eps.append(f(eps[k], q_start, qe))
                facts_rev.append(f(round(revenue[k]), q_start, qe))
                facts_ni.append(f(round(eps[k] * shares0), q_start, qe))
                if k >= 4:  # prior-year comparative, occasionally restated by a cent
                    restated = eps[k - 4] + (0.01 if rng.random() < 0.1 else 0.0)
                    pq = q_ends[k - 4]
                    pq_start = (pq - pd.offsets.QuarterBegin(startingMonth=1)).normalize()
                    facts_eps.append(f(round(restated, 2), pq_start, pq))
                if qe.quarter >= 2:  # YTD values (6M / 9M)
                    ytd_idx = [j for j in range(k - qe.quarter + 1, k + 1)]
                    facts_eps.append(f(round(sum(eps[j] for j in ytd_idx), 2), y_start, qe))
                    facts_rev.append(f(round(sum(revenue[j] for j in ytd_idx)), y_start, qe))
                ytd_ocf = sum(revenue[j] * 0.1 * (1 + rng.normal(0, 0.3)) for j in range(k - qe.quarter + 1, k + 1))
                facts_ocf.append(f(round(ytd_ocf), y_start, qe))
            else:  # 10-K: full-year only → Q4 must be derived as FY − 9M
                fy_idx = list(range(k - 3, k + 1))
                facts_eps.append(f(round(sum(eps[j] for j in fy_idx), 2), y_start, qe))
                facts_rev.append(f(round(sum(revenue[j] for j in fy_idx)), y_start, qe))
                facts_ni.append(f(round(sum(eps[j] for j in fy_idx) * shares0), y_start, qe))
                facts_ocf.append(f(round(sum(revenue[j] for j in fy_idx) * 0.1), y_start, qe))
            facts_assets.append({"end": qe.strftime("%Y-%m-%d"), "val": round(np.exp(log_mcap0) * 0.8), "accn": acc,
                                 "fy": fy, "fp": fp, "form": form, "filed": filed})
            i_s = min(T - 1, cal.index_on_or_after(qe.date()) or T - 1)
            dei.append({"end": (qe + pd.Timedelta(days=20)).strftime("%Y-%m-%d"), "val": round(shares_path[i_s]),
                        "accn": acc, "fy": fy, "fp": fp, "form": form, "filed": filed})
        name = f"Demo {sector} Co {i:03d} (SYNTHETIC)"
        if special == "spac":
            name = f"Demo Acquisition Corp {i:03d} (SYNTHETIC)"
        sub_payloads.append({
            "cik": cik, "name": name, "tickers": [ticker], "exchanges": ["Nasdaq"], "sic": str(sic),
            "sicDescription": sector, "entityType": "operating", "category": "Non-accelerated filer",
            "fiscalYearEnd": "1231", "stateOfIncorporation": "DE",
            "filings": {"recent": filings, "files": []},
        })
        cf_payloads.append({"cik": cik, "entityName": name, "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": dei}}},
            "us-gaap": {
                "EarningsPerShareDiluted": {"units": {"USD/shares": facts_eps}},
                "Revenues": {"units": {"USD": facts_rev}},
                "NetIncomeLoss": {"units": {"USD": facts_ni}},
                "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": facts_ocf}},
                "Assets": {"units": {"USD": facts_assets}},
            }}})
    prices = pd.concat(price_frames, ignore_index=True)
    return {"benchmark": bench, "prices": prices, "splits": pd.DataFrame(split_rows), "submissions": sub_payloads,
            "companyfacts": cf_payloads, "calendar": cal, "fmp_earnings": pd.DataFrame(fmp_earn),
            "fmp_calendar": pd.DataFrame(fmp_cal), "fmp_profiles": pd.DataFrame(fmp_prof)}


def build_demo_database(db_path: Path, spec: DemoSpec | None = None, overwrite: bool = True) -> dict:
    """Create a fully-populated demo database through the real ingestion path."""
    spec = spec or DemoSpec()
    db_path = Path(db_path)
    if overwrite and db_path.exists():
        db_path.unlink()
        wal = db_path.with_suffix(db_path.suffix + ".wal")
        if wal.exists():
            wal.unlink()
    init_db(db_path)
    data = generate(spec)
    with connect(db_path) as con:
        set_meta(con, "data_mode", "DEMO_SYNTHETIC")
        set_meta(con, "demo_spec", str(spec))
        upsert_df(con, "benchmark_prices", data["benchmark"], ["ticker", "date"])
        upsert_df(con, "daily_prices", data["prices"], ["ticker", "date"])
        if not data["splits"].empty:
            upsert_df(con, "corporate_actions", data["splits"], ["ticker", "date", "action"])
    for sub, cf in zip(data["submissions"], data["companyfacts"]):
        company, filings = parse_submissions(sub)
        company["is_candidate"] = True
        qf, shares = parse_companyfacts(cf)
        with connect(db_path) as con:
            upsert_df(con, "companies", pd.DataFrame([company]), ["cik"])
            if not filings.empty:
                upsert_df(con, "sec_filings", filings, ["cik", "accession"])
            if not qf.empty:
                acc = filings[["accession", "acceptance_utc"]]
                qf = qf.merge(acc, on="accession", how="left")
                qf["available_time"] = qf["acceptance_utc"]
                qf = qf.drop(columns=["acceptance_utc"])
                upsert_df(con, "quarterly_financials", qf, ["cik", "metric", "period_end", "accession"])
            if not shares.empty:
                upsert_df(con, "shares_outstanding", shares, ["cik", "as_of_date", "accession"])
    with connect(db_path) as con:  # synthetic vendor (FMP-style) data, flowing through the same tables
        fe = data["fmp_earnings"].copy()
        if not fe.empty:
            fe["snapshot_date"] = data["benchmark"]["date"].max()
            fe["fetched_at"] = pd.Timestamp(fe["snapshot_date"].iloc[0])
            upsert_df(con, "fmp_earnings", fe, ["symbol", "date", "snapshot_date"])
        if not data["fmp_calendar"].empty:
            upsert_df(con, "fmp_earnings_calendar", data["fmp_calendar"], ["snapshot_date", "symbol", "date"])
        for r in data["fmp_profiles"].itertuples():
            con.execute("UPDATE companies SET fmp_sector = ?, fmp_is_etf = ?, fmp_is_adr = ?, fmp_is_fund = ? WHERE cik = ?",
                        [r.fmp_sector, r.fmp_is_etf, r.fmp_is_adr, r.fmp_is_fund, r.cik])
    n_feat = refresh_processed(db_path)
    n_ev = rebuild_earnings_events(db_path, is_demo=True)
    with connect(db_path) as con:
        set_meta(con, "last_price_update", str(data["benchmark"]["date"].max()))
        set_meta(con, "last_sec_update", str(data["benchmark"]["date"].max()))
    stats = {"companies": len(data["submissions"]), "price_rows": len(data["prices"]), "features": n_feat,
             "events": n_ev}
    log.info("demo database built at %s: %s", db_path, stats)
    return stats
