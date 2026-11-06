"""Data pipeline orchestration: initial collection and the idempotent daily job.

Daily workflow (each step logged to ``pipeline_runs``; a failing step does not
abort independent later steps):

  0. (fmp)        – optional: Financial Modeling Prep (CapEdge's vendor) forward
                    calendar snapshot, delisted list, estimates/profiles/market cap
  1. sec          – detect CIKs with new 8-K/10-Q/10-K filings (EDGAR daily
                    index) and refresh their submissions + company facts
  2. prices       – incremental price + benchmark update
  3. features     – rebuild processed price features
  4. events       – rebuild earnings events for touched companies
  5. validate     – data-quality / point-in-time checks
  6. signals      – compute + persist PEAD signals (default config)
  7. universe     – store today's universe snapshot (forward survivorship record)
  8. paper        – run the paper-trading engine for new sessions
  9. finalize     – metadata + logs

Re-running is safe: collectors upsert on natural keys, events are keyed by
(cik, period), the paper engine processes each session exactly once, and a
lock file prevents two pipeline runs overlapping.
"""
from __future__ import annotations

import json
import os
import traceback
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from collectors.benchmark_collector import update_benchmarks
from collectors.http import SECClient
from collectors.price_collector import PriceCollector
from collectors.sec_collector import LISTED_EXCHANGES, SECCollector
from config.settings import AppSettings, StrategyConfig, default_strategy_config, load_settings
from core.data_validation import run_all_checks
from core.database import connect, get_meta, init_db, set_meta, upsert_df
from core.logging_utils import attach_db_sink, configure_logging, get_logger
from core.signals import build_signals
from pipeline.ingest import rebuild_earnings_events, refresh_processed

log = get_logger(__name__)
Progress = Callable[[str, float], None] | None


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class PipelineLocked(RuntimeError):
    pass


@contextmanager
def pipeline_lock(settings: AppSettings):
    lock = settings.data_dir / "pipeline.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists():
        try:
            pid = int(lock.read_text().strip() or 0)
            os.kill(pid, 0)  # raises if process is gone
            raise PipelineLocked(f"Another pipeline run is in progress (pid {pid}).")
        except (ProcessLookupError, ValueError):
            lock.unlink(missing_ok=True)  # stale lock from a crashed run
        except PermissionError:
            raise PipelineLocked("Another pipeline run is in progress.")
    lock.write_text(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


class StepRunner:
    def __init__(self, db_path: Path, run_id: str, progress: Progress = None) -> None:
        self.db_path, self.run_id, self.progress = db_path, run_id, progress
        self.results: dict[str, dict] = {}

    def run(self, name: str, fn: Callable[[], object], frac: float) -> object:
        if self.progress:
            self.progress(name, frac)
        started = _now()
        status, detail, rows, out = "ok", "", None, None
        try:
            out = fn()
            if isinstance(out, (int, np.integer)):
                rows = int(out)
            detail = json.dumps(out, default=str)[:4000] if out is not None else ""
        except Exception as e:  # recorded, pipeline continues
            status, detail = "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
            log.error("pipeline step %s failed: %s", name, e)
        with connect(self.db_path) as con:
            con.execute("INSERT OR REPLACE INTO pipeline_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
                        [self.run_id, name, started, _now(), status, rows, detail])
        self.results[name] = {"status": status, "detail": detail[:500]}
        return out


# --------------------------------------------------------------------------
# Financial Modeling Prep (CapEdge's market-data vendor)
# --------------------------------------------------------------------------
def fmp_step(settings: AppSettings, db: Path, progress: Progress = None) -> dict:
    """Calendar snapshot (1 call) → delisted list (weekly) → budgeted per-company enrichment."""
    if not settings.fmp_active():
        return {"skipped": "FMP not configured (set FMP_API_KEY) or disabled"}
    from collectors.fmp_client import FMPAccessError, FMPBudgetExceeded, FMPClient
    from collectors.fmp_collector import FMPCollector

    client = FMPClient(os.environ["FMP_API_KEY"], settings.raw_dir, db, settings.fmp_daily_call_budget,
                       settings.fmp_calls_per_minute)
    col = FMPCollector(db, client)
    out: dict = {"budget_remaining_start": client.remaining_budget()}
    try:
        out["calendar_rows"] = col.fetch_calendar()
    except FMPBudgetExceeded:
        out["budget_exhausted"] = True
        return out
    except FMPAccessError as e:
        out["calendar_error"] = str(e)[:300]
    if settings.fmp_fetch_delisted:
        with connect(db, read_only=True) as con:
            last = get_meta(con, "last_fmp_delisted")
        if not last or pd.Timestamp(last) < pd.Timestamp.now() - pd.Timedelta(days=7):
            try:
                out["delisted_rows"] = col.fetch_delisted(max_pages=5)
                with connect(db) as con:
                    set_meta(con, "last_fmp_delisted", _now().isoformat())
            except FMPBudgetExceeded:
                out["budget_exhausted"] = True
                return out
            except FMPAccessError as e:
                out["delisted_error"] = str(e)[:300]
    with connect(db, read_only=True) as con:
        comp = con.execute("SELECT cik, ticker, fmp_fetched_at FROM companies WHERE is_candidate").df()
    out["enrich"] = col.enrich(comp, settings.fmp_refresh_days, with_prices=False,
                               price_start=pd.Timestamp(settings.price_history_start).date(),
                               progress_cb=(lambda f: progress(f"FMP enrichment {f:.0%}", 0.2)) if progress else None)
    out["budget_remaining_end"] = client.remaining_budget()
    with connect(db) as con:
        set_meta(con, "last_fmp_update", _now().isoformat())
    return out


def update_prices(settings: AppSettings, db: Path, tickers: list[str], progress_cb=None) -> dict:
    """Prices from the configured source; FMP falls back to Yahoo for anything it cannot serve."""
    pc = PriceCollector(db, settings.raw_dir)
    if settings.price_source != "fmp" or not settings.fmp_active():
        return {"source": "yahoo", **pc.update(tickers, settings.price_history_start, progress_cb=progress_cb)}
    from collectors.fmp_client import FMPAccessError, FMPBudgetExceeded, FMPClient
    from collectors.fmp_collector import FMPCollector

    col = FMPCollector(db, FMPClient(os.environ["FMP_API_KEY"], settings.raw_dir, db, settings.fmp_daily_call_budget,
                                     settings.fmp_calls_per_minute))
    last = pc.last_dates()
    done, fallback = 0, []
    for i, t in enumerate(tickers):
        start = (last[t] - timedelta(days=5)) if t in last else pd.Timestamp(settings.price_history_start).date()
        try:
            if col.fetch_prices(t, start) > 0:
                done += 1
            else:
                fallback.append(t)
        except FMPBudgetExceeded:
            fallback.extend(tickers[i:])
            break
        except FMPAccessError:
            fallback.append(t)
        if progress_cb:
            progress_cb(i + 1, len(tickers))
    yahoo = pc.update(fallback, settings.price_history_start) if fallback else {}
    return {"source": "fmp", "fmp_tickers": done, "yahoo_fallback": len(fallback), "yahoo": yahoo}


# --------------------------------------------------------------------------
# Candidate screen + initial collection
# --------------------------------------------------------------------------
def screen_candidates(settings: AppSettings, sec: SECCollector, pc: PriceCollector, cfg: StrategyConfig,
                      progress: Progress = None) -> pd.DataFrame:
    companies = sec.refresh_company_list()
    listed = companies[companies["exchange"].isin(LISTED_EXCHANGES)]
    listed = listed[~listed["ticker"].str.contains(r"[-^]", regex=True)]  # preferreds/warrants/units
    shares = sec.latest_shares_frame()
    m = listed.merge(shares, on="cik", how="inner")
    if progress:
        progress(f"screening {len(m)} listed filers with share counts", 0.05)
    closes = pc.latest_closes(sorted(m["ticker"].unique()))
    m = m.merge(closes, on="ticker", how="inner")
    m["mcap"] = m["shares"] * m["close"]
    b = settings.candidate_mcap_buffer
    lo, hi = cfg.min_market_cap * (1 - b), cfg.max_market_cap * (1 + b)
    cand = m[m["mcap"].between(lo, hi) & (m["close"] >= cfg.min_price * 0.5)
             & (m["dollar_volume"].fillna(0) >= cfg.min_adv_dollars * 0.5)].copy()
    cand = cand.sort_values("mcap")
    if len(cand) > settings.max_companies:
        idx = np.linspace(0, len(cand) - 1, settings.max_companies).round().astype(int)
        cand = cand.iloc[np.unique(idx)]
    if settings.seed_tickers:
        extra = m[m["ticker"].isin([t.upper() for t in settings.seed_tickers])]
        cand = pd.concat([cand, extra]).drop_duplicates("cik")
    with connect(settings.db_path) as con:
        con.execute("UPDATE companies SET is_candidate = FALSE")
        con.register("_c", cand[["cik", "mcap"]])
        con.execute("UPDATE companies SET is_candidate = TRUE, screen_market_cap = _c.mcap FROM _c "
                    "WHERE companies.cik = _c.cik")
        con.unregister("_c")
        set_meta(con, "last_screen", _now().isoformat())
    log.info("candidate screen: %d of %d listed filers selected", len(cand), len(listed))
    return cand


def collect_sec_for(settings: AppSettings, sec: SECCollector, ciks: list[int], progress: Progress = None,
                    base_frac: float = 0.1, span: float = 0.5) -> dict:
    ok = fail = 0
    for i, cik in enumerate(ciks):
        try:
            sec.fetch_submissions(int(cik))
            sec.fetch_companyfacts(int(cik))
            ok += 1
        except Exception as e:
            fail += 1
            log.warning("SEC fetch failed for CIK %s: %s", cik, e)
        if progress and i % 5 == 0:
            progress(f"SEC filings {i + 1}/{len(ciks)}", base_frac + span * (i + 1) / max(1, len(ciks)))
    return {"ok": ok, "failed": fail}


def candidate_tickers(db_path: Path) -> list[str]:
    with connect(db_path, read_only=True) as con:
        df = con.execute("SELECT ticker FROM companies WHERE is_candidate AND ticker IS NOT NULL").df()
    return sorted(df["ticker"].unique())


def initial_collect(settings: AppSettings | None = None, progress: Progress = None,
                    max_companies: int | None = None) -> dict:
    settings = settings or load_settings()
    if max_companies:
        settings.max_companies = int(max_companies)
    configure_logging(settings.log_level, settings.log_dir)
    init_db(settings.db_path)
    attach_db_sink(settings.db_path)
    cfg = default_strategy_config(settings)
    client = SECClient(settings.sec_user_agent, settings.raw_dir, settings.sec_requests_per_second)
    sec = SECCollector(settings.db_path, client)
    pc = PriceCollector(settings.db_path, settings.raw_dir)
    run_id = f"init_{_now():%Y%m%d_%H%M%S}"
    sr = StepRunner(settings.db_path, run_id, progress)
    with pipeline_lock(settings):
        with connect(settings.db_path) as con:
            set_meta(con, "data_mode", "REAL")
        cand = sr.run("screen", lambda: len(screen_candidates(settings, sec, pc, cfg, progress)), 0.02)
        ciks = _candidate_ciks(settings.db_path)
        sr.run("sec", lambda: collect_sec_for(settings, sec, ciks, progress, 0.08, 0.5), 0.08)
        sr.run("benchmarks", lambda: update_benchmarks(settings.db_path, settings.raw_dir,
                                                       [settings.benchmark] + list(settings.extra_benchmarks),
                                                       settings.price_history_start), 0.6)
        sr.run("fmp", lambda: fmp_step(settings, settings.db_path, progress), 0.58)
        sr.run("prices", lambda: update_prices(settings, settings.db_path, candidate_tickers(settings.db_path),
                                               progress_cb=lambda d, n: progress and progress(f"prices {d}/{n}", 0.62 + 0.25 * d / max(n, 1))), 0.62)
        sr.run("features", lambda: refresh_processed(settings.db_path), 0.88)
        sr.run("events", lambda: rebuild_earnings_events(settings.db_path), 0.92)
        sr.run("validate", lambda: [r.__dict__ for r in run_all_checks(settings.db_path) if r.n_issues], 0.95)
        sr.run("signals", lambda: len(build_signals(settings.db_path, cfg, persist=True, use_cache=False)), 0.97)
        sr.run("universe", lambda: snapshot_universe(settings.db_path, cfg), 0.99)
        with connect(settings.db_path) as con:
            set_meta(con, "last_sec_update", date.today().isoformat())
            set_meta(con, "last_price_update", _now().isoformat())
    if progress:
        progress("done", 1.0)
    return {"run_id": run_id, "candidates": cand, "steps": sr.results}


def _candidate_ciks(db_path: Path) -> list[int]:
    with connect(db_path, read_only=True) as con:
        return [int(r[0]) for r in con.execute("SELECT cik FROM companies WHERE is_candidate ORDER BY cik").fetchall()]


# --------------------------------------------------------------------------
# Universe snapshot (forward-looking survivorship record)
# --------------------------------------------------------------------------
def snapshot_universe(db_path: Path, cfg: StrategyConfig, as_of: date | None = None) -> int:
    with connect(db_path, read_only=True) as con:
        d = as_of or con.execute("SELECT MAX(date) FROM price_features").fetchone()[0]
        if d is None:
            return 0
        df = con.execute("""
            WITH last AS (
              SELECT p.ticker, p.raw_close, p.adv20, p.date FROM price_features p
              WHERE p.date = (SELECT MAX(date) FROM price_features q WHERE q.ticker = p.ticker AND q.date <= ?)
            ), sh AS (
              SELECT cik, shares FROM (SELECT cik, shares, ROW_NUMBER() OVER (PARTITION BY cik ORDER BY filed_date DESC,
                     as_of_date DESC) rn FROM shares_outstanding WHERE filed_date < ?) WHERE rn = 1
            )
            SELECT c.cik, c.ticker, c.sector, c.is_adr, c.is_spac, c.is_fund, c.files_10q, l.raw_close AS price,
                   l.adv20, l.date AS price_date, sh.shares
            FROM companies c JOIN last l ON l.ticker = c.ticker LEFT JOIN sh ON sh.cik = c.cik
            WHERE c.is_candidate OR c.cik >= 9000000
        """, [d, d]).df()
    if df.empty:
        return 0
    df["snapshot_date"] = pd.Timestamp(d).date()
    df["market_cap"] = df["price"] * df["shares"]
    df["mcap_source"] = np.where(df["shares"].notna(), "pit", "missing")
    df["type_ok"] = ~(df["is_adr"].fillna(False) | df["is_spac"].fillna(False) | df["is_fund"].fillna(False)) \
        & df["files_10q"].fillna(True)
    from core.universe import universe_flags

    df = universe_flags(df, cfg)
    with connect(db_path) as con:
        return upsert_df(con, "universe_snapshots", df, ["snapshot_date", "ticker"])


# --------------------------------------------------------------------------
# Daily job
# --------------------------------------------------------------------------
def run_daily(settings: AppSettings | None = None, progress: Progress = None, demo: bool = False,
              steps: list[str] | None = None) -> dict:
    settings = settings or load_settings()
    configure_logging(settings.log_level, settings.log_dir)
    db = settings.demo_db_path if demo else settings.db_path
    init_db(db)
    attach_db_sink(db)
    cfg = default_strategy_config(settings)
    run_id = f"daily_{_now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"
    sr = StepRunner(db, run_id, progress)
    want = set(steps) if steps else None

    def on(name):
        return want is None or name in want

    with pipeline_lock(settings):
        touched: list[int] = []
        if not demo and on("sec"):
            def sec_step():
                client = SECClient(settings.sec_user_agent, settings.raw_dir, settings.sec_requests_per_second)
                sec = SECCollector(db, client)
                with connect(db, read_only=True) as con:
                    last = get_meta(con, "last_sec_update")
                since = (pd.Timestamp(last).date() - timedelta(days=2)) if last else date.today() - timedelta(days=7)
                cands = set(_candidate_ciks(db))
                new = sorted(sec.ciks_with_new_filings(since) & cands)
                # also pick up candidates never fetched (recovery from interrupted initial runs)
                with connect(db, read_only=True) as con:
                    never = [int(r[0]) for r in con.execute(
                        "SELECT cik FROM companies WHERE is_candidate AND companyfacts_fetched_at IS NULL").fetchall()]
                todo = sorted(set(new) | set(never[:200]))
                touched.extend(todo)
                res = collect_sec_for(settings, sec, todo)
                with connect(db) as con:
                    set_meta(con, "last_sec_update", date.today().isoformat())
                return {"new_filers": len(new), "refetched": len(todo), **res}
            sr.run("sec", sec_step, 0.05)
        if not demo and on("fmp"):
            sr.run("fmp", lambda: fmp_step(settings, db), 0.2)
        if not demo and on("prices"):
            def price_step():
                b = update_benchmarks(db, settings.raw_dir, [settings.benchmark] + list(settings.extra_benchmarks),
                                      settings.price_history_start)
                p = update_prices(settings, db, candidate_tickers(db))
                with connect(db) as con:
                    set_meta(con, "last_price_update", _now().isoformat())
                return {"benchmarks": b, "prices": p}
            sr.run("prices", price_step, 0.3)
        if on("features") and not demo:
            sr.run("features", lambda: refresh_processed(db), 0.5)
        if on("events") and not demo:
            sr.run("events", lambda: rebuild_earnings_events(db, touched or None), 0.6)
        if on("validate"):
            sr.run("validate", lambda: {r.name: r.n_issues for r in run_all_checks(db)}, 0.65)
        if on("signals"):
            sr.run("signals", lambda: len(build_signals(db, cfg, persist=True, use_cache=False)), 0.7)
        if on("universe"):
            sr.run("universe", lambda: snapshot_universe(db, cfg), 0.8)
        if on("paper"):
            def paper_step():
                from paper_trading.engine import PaperTradingEngine

                eng = PaperTradingEngine(db, settings.paper_account_id)
                if eng.account() is None:
                    return {"skipped": "no paper account"}
                return eng.run()
            sr.run("paper", paper_step, 0.9)
        with connect(db) as con:
            set_meta(con, "last_pipeline_run", _now().isoformat())
            set_meta(con, "last_pipeline_run_id", run_id)
    if progress:
        progress("done", 1.0)
    return {"run_id": run_id, "steps": sr.results}
