"""DuckDB access layer: connections, schema migrations, idempotent upserts.

Design notes
------------
* Connections are **short-lived** (`with connect(path) as con:`). DuckDB holds
  an exclusive file lock per writing process, so keeping connections brief
  lets the Streamlit UI and a cron-launched pipeline share one database file.
  Lock conflicts are retried with back-off.
* The schema is versioned (`schema_version` table). Migrations are an ordered
  list of SQL scripts; `init_db` applies any that are missing. Never edit an
  applied migration – append a new one.
* All timestamps are stored as naive UTC `TIMESTAMP`s. Original local
  announcement times (America/New_York) are preserved as text columns.
* Raw downloads live on disk under `data/raw/` (registered in
  `raw_downloads`); every table below is "processed" data derived from raw.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

import duckdb
import pandas as pd

from core.logging_utils import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------
# Migrations
# --------------------------------------------------------------------------
MIGRATIONS: list[tuple[int, str, str]] = [
    (
        1,
        "initial schema",
        r"""
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY, description VARCHAR, applied_at TIMESTAMP DEFAULT current_timestamp);

CREATE TABLE IF NOT EXISTS db_metadata (key VARCHAR PRIMARY KEY, value VARCHAR, updated_at TIMESTAMP DEFAULT current_timestamp);

-- raw layer registry (payloads live on disk)
CREATE TABLE IF NOT EXISTS raw_downloads (
    source VARCHAR, resource_key VARCHAR, path VARCHAR, fetched_at TIMESTAMP,
    sha256 VARCHAR, bytes BIGINT, status VARCHAR,
    PRIMARY KEY (source, resource_key));

-- 1. companies
CREATE TABLE IF NOT EXISTS companies (
    cik BIGINT PRIMARY KEY, ticker VARCHAR, name VARCHAR, exchange VARCHAR,
    sic INTEGER, sic_description VARCHAR, sector VARCHAR, entity_type VARCHAR,
    filer_category VARCHAR, fiscal_year_end VARCHAR, state_of_incorporation VARCHAR,
    is_adr BOOLEAN, is_spac BOOLEAN, is_fund BOOLEAN, files_10q BOOLEAN,
    exclusion_reason VARCHAR, is_candidate BOOLEAN DEFAULT FALSE,
    screen_market_cap DOUBLE, submissions_fetched_at TIMESTAMP, companyfacts_fetched_at TIMESTAMP,
    updated_at TIMESTAMP DEFAULT current_timestamp);
CREATE INDEX IF NOT EXISTS idx_companies_ticker ON companies(ticker);

-- SEC filing index (from Submissions API)
CREATE TABLE IF NOT EXISTS sec_filings (
    cik BIGINT, accession VARCHAR, form VARCHAR, filing_date DATE,
    acceptance_utc TIMESTAMP, report_date DATE, items VARCHAR, primary_document VARCHAR,
    is_xbrl BOOLEAN, ingested_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (cik, accession));

-- 2. daily_prices (split-adjusted OHLC as delivered by provider; adj_close also dividend-adjusted)
CREATE TABLE IF NOT EXISTS daily_prices (
    ticker VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
    adj_close DOUBLE, volume DOUBLE, source VARCHAR, ingested_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (ticker, date));

CREATE TABLE IF NOT EXISTS corporate_actions (
    ticker VARCHAR, date DATE, action VARCHAR, value DOUBLE, source VARCHAR,
    PRIMARY KEY (ticker, date, action));

-- 5. benchmark_prices
CREATE TABLE IF NOT EXISTS benchmark_prices (
    ticker VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
    adj_close DOUBLE, volume DOUBLE, source VARCHAR, ingested_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (ticker, date));

-- processed per-day features (rebuilt from daily_prices + corporate_actions)
CREATE TABLE IF NOT EXISTS price_features (
    ticker VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, adj_close DOUBLE,
    volume DOUBLE, raw_close DOUBLE, split_cum_log DOUBLE, adj_factor DOUBLE, ret DOUBLE,
    dollar_volume DOUBLE, adv20 DOUBLE, vol60 DOUBLE, cs_spread DOUBLE, cs_spread20 DOUBLE,
    PRIMARY KEY (ticker, date));

-- point-in-time shares outstanding (dei cover page)
CREATE TABLE IF NOT EXISTS shares_outstanding (
    cik BIGINT, as_of_date DATE, shares DOUBLE, accession VARCHAR, form VARCHAR,
    filed_date DATE, source_tag VARCHAR, PRIMARY KEY (cik, as_of_date, accession));

-- 4. quarterly_financials (long format; every reported version kept for PIT)
CREATE TABLE IF NOT EXISTS quarterly_financials (
    cik BIGINT, metric VARCHAR, period_start DATE, period_end DATE, value DOUBLE, unit VARCHAR,
    tag VARCHAR, accession VARCHAR, form VARCHAR, fiscal_year INTEGER, fiscal_period VARCHAR,
    filed_date DATE, available_time TIMESTAMP, derived BOOLEAN, derivation VARCHAR,
    PRIMARY KEY (cik, metric, period_end, accession));

-- 3. earnings_events
CREATE TABLE IF NOT EXISTS earnings_events (
    event_id VARCHAR PRIMARY KEY, cik BIGINT, ticker VARCHAR, company_name VARCHAR,
    fiscal_period_end DATE, fiscal_year INTEGER, fiscal_period VARCHAR,
    form VARCHAR, filing_date DATE, accession VARCHAR,
    event_time_utc TIMESTAMP, available_time_utc TIMESTAMP, announcement_local VARCHAR,
    announcement_tz VARCHAR, timing VARCHAR, classification VARCHAR,
    report_accession VARCHAR, report_form VARCHAR, report_available_utc TIMESTAMP,
    eps DOUBLE, eps_tag VARCHAR, eps_yago DOUBLE, revenue DOUBLE, net_income DOUBLE,
    eps_source_lag_days DOUBLE, source_url VARCHAR, exhibit_url VARCHAR,
    data_flags VARCHAR, is_demo BOOLEAN DEFAULT FALSE, ingested_at TIMESTAMP DEFAULT current_timestamp);
CREATE INDEX IF NOT EXISTS idx_events_ticker ON earnings_events(ticker);

-- 6. universe_snapshots
CREATE TABLE IF NOT EXISTS universe_snapshots (
    snapshot_date DATE, ticker VARCHAR, cik BIGINT, market_cap DOUBLE, price DOUBLE, adv20 DOUBLE,
    sector VARCHAR, passes_mcap BOOLEAN, passes_price BOOLEAN, passes_adv BOOLEAN,
    passes_type BOOLEAN, in_universe BOOLEAN, mcap_source VARCHAR,
    PRIMARY KEY (snapshot_date, ticker));

-- 7. calculated_signals
CREATE TABLE IF NOT EXISTS calculated_signals (
    signal_hash VARCHAR, event_id VARCHAR, ticker VARCHAR, cik BIGINT, sector VARCHAR,
    available_time_utc TIMESTAMP, timing VARCHAR, day0 DATE, observable_date DATE, entry_date DATE,
    projected_next_earnings DATE, eps DOUBLE, expected_eps DOUBLE, eps_yago DOUBLE,
    sue_raw DOUBLE, sue DOUBLE, sue_sigma DOUBLE, sue_n INTEGER, sue_flag VARCHAR,
    ear DOUBLE, z_sue DOUBLE, z_ear DOUBLE, composite DOUBLE, rank_pct DOUBLE, window_n INTEGER,
    market_cap DOUBLE, price DOUBLE, adv20 DOUBLE, vol60 DOUBLE, mcap_source VARCHAR,
    in_universe BOOLEAN, selected BOOLEAN, exclusion VARCHAR, computed_at TIMESTAMP,
    PRIMARY KEY (signal_hash, event_id));

-- 8/9. backtests
CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id VARCHAR PRIMARY KEY, name VARCHAR, created_at TIMESTAMP, kind VARCHAR,
    start_date DATE, end_date DATE, config_json VARCHAR, config_hash VARCHAR,
    metrics_json VARCHAR, data_mode VARCHAR, data_caveats VARCHAR, parent_run_id VARCHAR,
    experiment_id VARCHAR, status VARCHAR, duration_sec DOUBLE);
CREATE TABLE IF NOT EXISTS backtest_equity (
    run_id VARCHAR, date DATE, equity DOUBLE, gross_equity DOUBLE, cash DOUBLE,
    positions_value DOUBLE, n_positions INTEGER, benchmark DOUBLE, drawdown DOUBLE,
    risk_status VARCHAR, PRIMARY KEY (run_id, date));
CREATE TABLE IF NOT EXISTS backtest_trades (
    run_id VARCHAR, trade_id VARCHAR, ticker VARCHAR, event_id VARCHAR, sector VARCHAR,
    entry_date DATE, exit_date DATE, entry_price DOUBLE, exit_price DOUBLE, units DOUBLE,
    entry_notional DOUBLE, exit_notional DOUBLE, entry_cost DOUBLE, exit_cost DOUBLE,
    gross_pnl DOUBLE, net_pnl DOUBLE, net_return DOUBLE, gross_return DOUBLE, benchmark_return DOUBLE,
    holding_days INTEGER, exit_reason VARCHAR, market_cap DOUBLE, mcap_bucket VARCHAR,
    composite DOUBLE, sue DOUBLE, ear DOUBLE, spread_source VARCHAR,
    PRIMARY KEY (run_id, trade_id));

-- 10-12. paper trading
CREATE TABLE IF NOT EXISTS paper_accounts (
    account_id VARCHAR PRIMARY KEY, created_at TIMESTAMP, initial_capital DOUBLE, cash DOUBLE,
    status VARCHAR, last_processed_date DATE, start_date DATE, config_json VARCHAR,
    reference_run_id VARCHAR, peak_equity DOUBLE, cum_costs DOUBLE, realized_pnl DOUBLE,
    risk_status VARCHAR, halt_reason VARCHAR, updated_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS portfolio_positions (
    account_id VARCHAR, ticker VARCHAR, event_id VARCHAR, units DOUBLE, shares DOUBLE,
    entry_date DATE, entry_price DOUBLE, entry_adj_price DOUBLE, entry_notional DOUBLE,
    entry_cost DOUBLE, planned_exit_date DATE, sector VARCHAR, market_cap DOUBLE,
    target_weight DOUBLE, last_price DOUBLE, last_adj_price DOUBLE, last_date DATE,
    signal_json VARCHAR, PRIMARY KEY (account_id, ticker));
CREATE TABLE IF NOT EXISTS paper_trading_orders (
    order_id VARCHAR PRIMARY KEY, account_id VARCHAR, created_at TIMESTAMP, decision_date DATE,
    execution_date DATE, ticker VARCHAR, side VARCHAR, order_type VARCHAR, notional DOUBLE,
    units DOUBLE, reason VARCHAR, event_id VARCHAR, status VARCHAR, status_detail VARCHAR,
    signal_json VARCHAR, simulated BOOLEAN DEFAULT TRUE);
CREATE TABLE IF NOT EXISTS paper_trading_fills (
    fill_id VARCHAR PRIMARY KEY, order_id VARCHAR, account_id VARCHAR, fill_date DATE,
    ticker VARCHAR, side VARCHAR, price DOUBLE, adj_price DOUBLE, units DOUBLE, shares DOUBLE,
    notional DOUBLE, cost DOUBLE, cost_bps DOUBLE, spread_bps DOUBLE, impact_bps DOUBLE,
    spread_source VARCHAR, simulated BOOLEAN DEFAULT TRUE, created_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS paper_equity (
    account_id VARCHAR, date DATE, equity DOUBLE, cash DOUBLE, positions_value DOUBLE,
    n_positions INTEGER, benchmark DOUBLE, drawdown DOUBLE, risk_status VARCHAR,
    PRIMARY KEY (account_id, date));
CREATE TABLE IF NOT EXISTS paper_closed_trades (
    account_id VARCHAR, trade_id VARCHAR, ticker VARCHAR, event_id VARCHAR, entry_date DATE,
    exit_date DATE, entry_price DOUBLE, exit_price DOUBLE, units DOUBLE, net_pnl DOUBLE,
    net_return DOUBLE, exit_reason VARCHAR, PRIMARY KEY (account_id, trade_id));

-- 13. risk
CREATE TABLE IF NOT EXISTS risk_metrics (
    scope VARCHAR, as_of DATE, equity DOUBLE, drawdown DOUBLE, vol_20d DOUBLE, vol_60d DOUBLE,
    sharpe_6m DOUBLE, gross_exposure DOUBLE, cash_weight DOUBLE, max_position_weight DOUBLE,
    max_sector_weight DOUBLE, max_sector VARCHAR, n_positions INTEGER, risk_status VARCHAR,
    details_json VARCHAR, PRIMARY KEY (scope, as_of));
CREATE TABLE IF NOT EXISTS risk_events (
    event_ts TIMESTAMP, scope VARCHAR, as_of DATE, trigger VARCHAR, action VARCHAR,
    severity VARCHAR, value DOUBLE, threshold DOUBLE, explanation VARCHAR, resolved BOOLEAN DEFAULT FALSE);

-- 14-15. research
CREATE TABLE IF NOT EXISTS signal_registry (
    hypothesis_id VARCHAR PRIMARY KEY, name VARCHAR, family VARCHAR, feature_key VARCHAR,
    feature_definition VARCHAR, formula VARCHAR, data_requirements VARCHAR, economic_rationale VARCHAR,
    expected_direction VARCHAR, holding_period VARCHAR, validation_methodology VARCHAR,
    implementable BOOLEAN, implementation_note VARCHAR, status VARCHAR, created_by VARCHAR,
    created_at TIMESTAMP, updated_at TIMESTAMP, approved_by VARCHAR, approved_at TIMESTAMP,
    retirement_reason VARCHAR, notes VARCHAR);
CREATE TABLE IF NOT EXISTS signal_status_history (
    hypothesis_id VARCHAR, changed_at TIMESTAMP, old_status VARCHAR, new_status VARCHAR,
    changed_by VARCHAR, reason VARCHAR);
CREATE TABLE IF NOT EXISTS experiment_ledger (
    experiment_id VARCHAR PRIMARY KEY, hypothesis_id VARCHAR, kind VARCHAR, feature_formula VARCHAR,
    params_json VARCHAR, created_at TIMESTAMP, test_start DATE, test_end DATE, trial_number INTEGER,
    backtest_run_id VARCHAR, results_json VARCHAR, validation_json VARCHAR, status VARCHAR,
    retirement_reason VARCHAR, data_mode VARCHAR, notes VARCHAR, row_sha VARCHAR);

-- 16. system logs + pipeline runs
CREATE TABLE IF NOT EXISTS system_logs (
    ts TIMESTAMP, level VARCHAR, logger VARCHAR, message VARCHAR, context_json VARCHAR);
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id VARCHAR, step VARCHAR, started_at TIMESTAMP, finished_at TIMESTAMP, status VARCHAR,
    rows_affected BIGINT, detail VARCHAR, PRIMARY KEY (run_id, step));
CREATE TABLE IF NOT EXISTS data_quality_checks (
    checked_at TIMESTAMP, check_name VARCHAR, severity VARCHAR, status VARCHAR,
    n_issues BIGINT, detail VARCHAR);
CREATE TABLE IF NOT EXISTS press_release_text (
    event_id VARCHAR PRIMARY KEY, url VARCHAR, fetched_at TIMESTAMP, n_chars INTEGER,
    tone DOUBLE, uncertainty DOUBLE, guidance_score DOUBLE, text_excerpt VARCHAR);
""",
    ),
    (
        2,
        "Financial Modeling Prep (CapEdge vendor) source tables",
        r"""
ALTER TABLE companies ADD COLUMN IF NOT EXISTS fmp_sector VARCHAR;
ALTER TABLE companies ADD COLUMN IF NOT EXISTS fmp_industry VARCHAR;
ALTER TABLE companies ADD COLUMN IF NOT EXISTS fmp_is_etf BOOLEAN;
ALTER TABLE companies ADD COLUMN IF NOT EXISTS fmp_is_adr BOOLEAN;
ALTER TABLE companies ADD COLUMN IF NOT EXISTS fmp_is_fund BOOLEAN;
ALTER TABLE companies ADD COLUMN IF NOT EXISTS fmp_is_active BOOLEAN;
ALTER TABLE companies ADD COLUMN IF NOT EXISTS fmp_fetched_at TIMESTAMP;

-- per-symbol earnings history incl. consensus estimates; every fetch is kept as a snapshot
CREATE TABLE IF NOT EXISTS fmp_earnings (
    symbol VARCHAR, date DATE, snapshot_date DATE, eps_actual DOUBLE, eps_estimated DOUBLE,
    revenue_actual DOUBLE, revenue_estimated DOUBLE, last_updated DATE, report_time VARCHAR,
    fiscal_period VARCHAR, confirmed VARCHAR, fetched_at TIMESTAMP,
    PRIMARY KEY (symbol, date, snapshot_date));

-- forward earnings calendar snapshots (point-in-time from the snapshot time onwards)
CREATE TABLE IF NOT EXISTS fmp_earnings_calendar (
    snapshot_date DATE, symbol VARCHAR, date DATE, eps_estimated DOUBLE, revenue_estimated DOUBLE,
    last_updated DATE, report_time VARCHAR, fiscal_period VARCHAR, confirmed VARCHAR, fetched_at TIMESTAMP,
    PRIMARY KEY (snapshot_date, symbol, date));

CREATE TABLE IF NOT EXISTS fmp_market_cap (
    symbol VARCHAR, date DATE, market_cap DOUBLE, fetched_at TIMESTAMP, PRIMARY KEY (symbol, date));

CREATE TABLE IF NOT EXISTS fmp_delisted (
    symbol VARCHAR PRIMARY KEY, company_name VARCHAR, exchange VARCHAR, ipo_date DATE, delisted_date DATE,
    fetched_at TIMESTAMP);

CREATE TABLE IF NOT EXISTS api_usage (source VARCHAR, day DATE, calls INTEGER, PRIMARY KEY (source, day));
""",
    ),
    (
        3,
        "Stochastic Alpha Discovery Engine (S-ADE) tables",
        r"""
-- one row per discovery / null / validation run (control = UI pause/resume/terminate requests)
CREATE TABLE IF NOT EXISTS discovery_runs (
    run_id VARCHAR PRIMARY KEY, mode VARCHAR, status VARCHAR, control VARCHAR, is_null BOOLEAN DEFAULT FALSE,
    null_kind VARCHAR, dataset_name VARCHAR, dataset_hash VARCHAR, data_version VARCHAR, config_json VARCHAR,
    seed BIGINT, started_at TIMESTAMP, finished_at TIMESTAMP, heartbeat_at TIMESTAMP, generations_done INTEGER,
    n_evaluated INTEGER, n_new_trials INTEGER, n_duplicates INTEGER, eval_seconds DOUBLE, message VARCHAR,
    pid INTEGER, estimate_json VARCHAR, summary_json VARCHAR);

-- every candidate generated (removed only by an explicit run deletion, which leaves a
-- deleted_discovery_runs tombstone); status is the current lifecycle pointer,
-- its full history lives in discovery_events
CREATE TABLE IF NOT EXISTS candidate_signals (
    candidate_id VARCHAR PRIMARY KEY, run_id VARCHAR, generation INTEGER, origin VARCHAR, expr_hash VARCHAR,
    rank_key VARCHAR, signal_hash VARCHAR, sexpr VARCHAR, formula VARCHAR, horizon INTEGER, variables VARCHAR,
    operations VARCHAR, n_nodes INTEGER, depth INTEGER, complexity DOUBLE, valid BOOLEAN, invalid_reason VARCHAR,
    duplicate_of VARCHAR, predictive DOUBLE, novelty DOUBLE, stability DOUBLE, simplicity DOUBLE,
    independence DOUBLE, oos_ic DOUBLE, oos_ic_t DOUBLE, ic_insample DOUBLE, incremental_oos_ic DOUBLE,
    net_top_quintile DOUBLE, coverage DOUBLE, pareto_rank INTEGER, niche VARCHAR, status VARCHAR,
    retirement_reason VARCHAR, is_null BOOLEAN DEFAULT FALSE, random_seed BIGINT, eval_seconds DOUBLE,
    created_at TIMESTAMP);
CREATE INDEX IF NOT EXISTS idx_cand_run ON candidate_signals(run_id);
CREATE INDEX IF NOT EXISTS idx_cand_hash ON candidate_signals(signal_hash);

CREATE TABLE IF NOT EXISTS expression_trees (
    candidate_id VARCHAR PRIMARY KEY, expr_hash VARCHAR, sexpr VARCHAR, tree_json VARCHAR, horizon INTEGER);

CREATE TABLE IF NOT EXISTS candidate_generations (
    run_id VARCHAR, generation INTEGER, created_at TIMESTAMP, n_population INTEGER, n_offspring INTEGER,
    n_valid INTEGER, n_duplicates INTEGER, n_new_trials INTEGER, n_mutations INTEGER, n_crossovers INTEGER,
    n_immigrants INTEGER, n_failed_variation INTEGER, best_predictive DOUBLE, median_predictive DOUBLE,
    mean_novelty DOUBLE, diversity DOUBLE, mean_complexity DOUBLE, archive_size INTEGER, elite_cells INTEGER,
    novelty_threshold DOUBLE, n_interesting INTEGER, survivors_json VARCHAR, stats_json VARCHAR,
    elapsed_seconds DOUBLE, PRIMARY KEY (run_id, generation));

CREATE TABLE IF NOT EXISTS candidate_mutations (
    child_id VARCHAR, parent_id VARCHAR, run_id VARCHAR, generation INTEGER, mutation_type VARCHAR,
    created_at TIMESTAMP);

CREATE TABLE IF NOT EXISTS candidate_crossovers (
    child_id VARCHAR, parent_a VARCHAR, parent_b VARCHAR, run_id VARCHAR, generation INTEGER, detail VARCHAR,
    created_at TIMESTAMP);

CREATE TABLE IF NOT EXISTS candidate_fingerprints (
    candidate_id VARCHAR PRIMARY KEY, dataset_hash VARCHAR, fingerprint_json VARCHAR, niche VARCHAR);

CREATE TABLE IF NOT EXISTS candidate_evaluations (
    evaluation_id VARCHAR PRIMARY KEY, candidate_id VARCHAR, run_id VARCHAR, dataset_hash VARCHAR,
    horizon INTEGER, period VARCHAR, objectives_json VARCHAR, metrics_json VARCHAR, created_at TIMESTAMP);

CREATE TABLE IF NOT EXISTS novelty_archive (
    archive_id VARCHAR PRIMARY KEY, candidate_id VARCHAR, run_id VARCHAR, dataset_hash VARCHAR,
    archive_type VARCHAR, niche VARCHAR, niche_label VARCHAR, quality DOUBLE, novelty DOUBLE, generation INTEGER,
    is_null BOOLEAN DEFAULT FALSE, inserted_at TIMESTAMP);

CREATE TABLE IF NOT EXISTS validation_results (
    validation_id VARCHAR PRIMARY KEY, candidate_id VARCHAR, attempt INTEGER, stage VARCHAR, passed BOOLEAN,
    required BOOLEAN, reason VARCHAR, details_json VARCHAR, experiment_id VARCHAR, created_at TIMESTAMP);

CREATE TABLE IF NOT EXISTS null_experiments (
    null_id VARCHAR PRIMARY KEY, kind VARCHAR, run_id VARCHAR, created_at TIMESTAMP, description VARCHAR,
    limitations VARCHAR, config_json VARCHAR, summary_json VARCHAR);

CREATE TABLE IF NOT EXISTS discovery_events (
    event_id VARCHAR PRIMARY KEY, run_id VARCHAR, candidate_id VARCHAR, created_at TIMESTAMP, kind VARCHAR,
    actor VARCHAR, payload_json VARCHAR);
""",
    ),
    (
        4,
        "S-ADE deleted-run tombstones (trial accounting survives deletion)",
        r"""
-- one row per deleted discovery run: the search it represented still counts toward
-- multiple-testing corrections, so deleting a run can never make validation easier
CREATE TABLE IF NOT EXISTS deleted_discovery_runs (
    run_id VARCHAR PRIMARY KEY, deleted_at TIMESTAMP, actor VARCHAR, reason VARCHAR, is_null BOOLEAN,
    null_kind VARCHAR, mode VARCHAR, dataset_hash VARCHAR, started_at TIMESTAMP, n_generated INTEGER,
    n_scored INTEGER, family_t_json VARCHAR, excess_sharpes_json VARCHAR, deleted_rows_json VARCHAR);
""",
    ),
]

CORE_TABLES = [
    "companies", "daily_prices", "earnings_events", "quarterly_financials", "benchmark_prices",
    "universe_snapshots", "calculated_signals", "backtest_runs", "backtest_trades",
    "portfolio_positions", "paper_trading_orders", "paper_trading_fills", "risk_metrics",
    "signal_registry", "experiment_ledger", "system_logs",
]


# --------------------------------------------------------------------------
# Connections
# --------------------------------------------------------------------------
@contextmanager
def connect(db_path: Path | str, read_only: bool = False, retries: int = 30) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a short-lived DuckDB connection with lock-retry back-off."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = None
    delay = 0.1
    last_err: Exception | None = None
    for _ in range(max(1, retries)):
        try:
            con = duckdb.connect(str(db_path), read_only=read_only and db_path.exists())
            break
        except (duckdb.IOException,  # lock held by another process
                duckdb.ConnectionException) as e:  # this process has it open in the other mode (e.g. a polling
            last_err = e                           # UI fragment reading while a page writes) – wait for it to close
            time.sleep(delay)
            delay = min(delay * 1.6, 2.0)
    if con is None:
        raise RuntimeError(f"Could not open DuckDB at {db_path}: {last_err}")
    try:
        yield con
    finally:
        con.close()


def init_db(db_path: Path | str) -> int:
    """Create / migrate the schema. Returns current schema version."""
    with connect(db_path) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, description VARCHAR, applied_at TIMESTAMP DEFAULT current_timestamp)"
        )
        applied = {r[0] for r in con.execute("SELECT version FROM schema_version").fetchall()}
        for version, desc, sql in MIGRATIONS:
            if version in applied:
                continue
            con.execute("BEGIN TRANSACTION")
            try:
                for stmt in _split_sql(sql):
                    con.execute(stmt)
                con.execute("INSERT INTO schema_version (version, description) VALUES (?, ?)", [version, desc])
                con.execute("COMMIT")
                log.info("applied migration %s: %s", version, desc)
            except Exception:
                con.execute("ROLLBACK")
                raise
        return max([v for v, _, _ in MIGRATIONS])


def _split_sql(sql: str) -> list[str]:
    no_comments = "\n".join(ln for ln in sql.splitlines() if not ln.strip().startswith("--"))
    return [s.strip() for s in no_comments.split(";") if s.strip()]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def upsert_df(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame, key_cols: Sequence[str]) -> int:
    """Idempotent upsert: delete rows with matching keys, then insert, in one transaction.

    Duplicate keys inside ``df`` are dropped (last wins) so repeated collector
    runs never create duplicate rows.
    """
    if df is None or df.empty:
        return 0
    df = df.drop_duplicates(subset=list(key_cols), keep="last").copy()
    table_cols = [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
    cols = [c for c in df.columns if c in table_cols]
    df = df[cols]
    con.register("_upsert_df", df)
    try:
        con.execute("BEGIN TRANSACTION")
        on = " AND ".join([f"t.{k} = s.{k}" for k in key_cols])
        con.execute(f"DELETE FROM {table} t USING _upsert_df s WHERE {on}")
        col_list = ", ".join(cols)
        con.execute(f"INSERT INTO {table} ({col_list}) SELECT {col_list} FROM _upsert_df")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("_upsert_df")
    return len(df)


def insert_df(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    table_cols = [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
    cols = [c for c in df.columns if c in table_cols]
    con.register("_ins_df", df[cols])
    try:
        con.execute(f"INSERT INTO {table} ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _ins_df")
    finally:
        con.unregister("_ins_df")
    return len(df)


def query_df(db_path: Path | str, sql: str, params: Sequence | None = None) -> pd.DataFrame:
    with connect(db_path, read_only=True) as con:
        return con.execute(sql, params or []).df()


def set_meta(con: duckdb.DuckDBPyConnection, key: str, value: str) -> None:
    con.execute(
        "INSERT OR REPLACE INTO db_metadata (key, value, updated_at) VALUES (?, ?, current_timestamp)", [key, str(value)]
    )


def get_meta(con: duckdb.DuckDBPyConnection, key: str, default: str | None = None) -> str | None:
    r = con.execute("SELECT value FROM db_metadata WHERE key = ?", [key]).fetchone()
    return r[0] if r else default


def table_counts(db_path: Path | str) -> dict[str, int]:
    out: dict[str, int] = {}
    with connect(db_path, read_only=True) as con:
        existing = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        for t in sorted(existing):
            try:
                out[t] = int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            except Exception:
                out[t] = -1
    return out
