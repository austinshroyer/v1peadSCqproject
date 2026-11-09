================================================================================
 PEAD RESEARCH TERMINAL  -  TECHNICAL README (tchreadme.txt)
 How the system is built, inside and out
================================================================================

This document covers:
  * the architecture
  * every module and what it owns
  * the database schema
  * the data flow from HTTP request to dashboard pixel
  * the point-in-time rules and where they are enforced
  * the simulation loop that backtests and paper trading share
  * the research layer (hypothesis lab and the stochastic discovery engine)
  * operational behaviour (idempotency, locking, recovery)
  * the test strategy
  * the design decisions behind all of the above, and how to extend the system

README.md is the user guide. This file is for whoever maintains the code.

--------------------------------------------------------------------------------
CONTENTS
--------------------------------------------------------------------------------
  1. Design principles
  2. Runtime architecture
  3. Directory map (every file)
  4. Configuration system
  5. Database layer and schema
  6. Data collection (SEC EDGAR, Yahoo)
  7. Processed layer: price features (DuckDB SQL)
  8. Earnings events: XBRL quarterisation and event construction
  9. Trading calendar and announcement timing
 10. Signal engine (SUE, EAR, standardisation, composite)
 11. Universe and point-in-time market cap
 12. The shared simulation core (strategy, execution, accounting)
 13. Backtest engine, metrics and validation
 14. Paper-trading engine
 15. Risk engine
 16. AI research layer
 17. Pipeline orchestration and scheduling
 18. Demo / synthetic data generator
 19. Streamlit application
 20. Logging and observability
 21. Test suite
 22. Point-in-time guarantees: an audit map
 23. Performance characteristics
 24. Extension guide
 25. Known technical debt
 26. Vendor data: Financial Modeling Prep (CapEdge)
 27. Stochastic Alpha Discovery Engine (genetic programming, novelty search)

================================================================================
1. DESIGN PRINCIPLES
================================================================================

  P1  ONE implementation of each piece of strategy logic. Signals are built by
      core/signals.py, trading decisions by core/simulation.PEADStrategy, fills
      by core/simulation.simulate_fill, and accounting by
      core/simulation.process_session. The backtester, the paper trader, the UI
      and the research layer all call these same functions.

  P2  Point-in-time first. Every datum carries the moment it became public.
      Decisions are made "after the close of session d" and may only use data
      whose availability is <= that close.

  P3  Raw is immutable; processed is rebuildable.
        * HTTP payloads are stored gzip-compressed under data/raw/.
        * Every DuckDB table except the ledgers and account state can be rebuilt
          from raw data plus code.

  P4  Idempotent everything.
        * Upserts are keyed on natural keys.
        * Events are keyed by (cik, fiscal period end).
        * The paper engine processes each session exactly once.
        * A lock file prevents overlapping pipeline runs.

  P5  Transparency over false precision.
        * Assumptions are explicit and flagged per row: assumed spreads,
          approximate market caps, derived Q4 EPS, EPS taken from the periodic
          report.
        * Unavailable data is reported as unavailable, never fabricated.

  P6  Local-first, dependency-light. Python plus DuckDB plus Streamlit. There is
      no server, no message queue and no cloud. The cost is about $0 per month,
      plus optional LLM API usage.

================================================================================
2. RUNTIME ARCHITECTURE
================================================================================

  +---------------------------+      +-----------------------------------+
  | run.py (CLI)              |      | Streamlit (app/main.py + pages)   |
  |  app|demo|collect|daily|  |      |  st.navigation, cached loaders     |
  |  backtest|paper|check|test|      +-----------------+-----------------+
  +-------------+-------------+                        |
                |                                      | calls the same library
                v                                      v
  +------------------------------------------------------------------------+
  | pipeline/          initial_collect, run_daily, ingest (shared)          |
  | collectors/        SECClient -> SECCollector, PriceCollector            |
  | core/              database, calendar, earnings, features, signals,     |
  |                    universe, market, portfolio, risk, simulation        |
  | backtesting/       engine, metrics, validation, costs                   |
  | paper_trading/     engine, orders, reconciliation, simulator            |
  | ai_research/       hypotheses, features, validation, ledger, generator  |
  +-------------------------------------+----------------------------------+
                                        |
                       short-lived DuckDB connections (lock retry)
                                        v
        data/database/pead.duckdb   (REAL)     data/database/demo.duckdb (DEMO)
        data/raw/sec/*.gz, data/raw/prices/*.parquet  (raw layer)

Process model
  * The UI is one Streamlit process.
  * The scheduled pipeline (launchd or cron) is a separate process.
  * DuckDB allows only one writer process at a time. Every DB access therefore
    goes through core.database.connect(), a context manager that opens a
    connection, yields it, and closes it immediately. If the file is locked, it
    retries with exponential back-off for up to about 30 seconds. Long jobs
    open and close connections per batch, never holding one across network
    I/O. This is what lets the UI and the cron job coexist.

DEMO vs REAL
  * Two physical database files. The sidebar toggle chooses which path
    state.db_path() returns.
  * db_metadata.data_mode is "DEMO_SYNTHETIC" or "REAL". Backtest caveats read
    it, so a demo result can never be presented as real.

================================================================================
3. DIRECTORY MAP
================================================================================

run.py
    CLI dispatcher. _ensure_env() re-execs inside .venv when dependencies are
    missing. The default command builds the demo DB if it is absent and then
    launches Streamlit.

config/settings.py
    StrategyConfig (dataclass)
        All strategy, cost, sizing and risk parameters.
        to_json(), config_hash(), signal_hash(), replace(), validate().
    AppSettings (dataclass)
        Paths, SEC User-Agent, LLM flags, collection settings.
        PERSISTED_KEYS are saved to config/app_settings.json.
    load_settings(), default_strategy_config()
    update_env_file()
        Writes one KEY=value line into .env (used by the Settings page).

collectors/http.py
    RateLimiter (minimum interval, thread-safe).
    SECClient:
        * requests.Session with the User-Agent
        * retry/back-off on 403, 429 and 5xx
        * a 404 raises immediately
        * save_raw() writes gzip payloads; load_raw_json()
collectors/sec_collector.py
    Pure parsers:
        parse_company_tickers_exchange, parse_submissions, parse_companyfacts,
        parse_daily_form_index
    SECCollector (I/O + persistence):
        refresh_company_list, latest_shares_frame (Frames API),
        fetch_submissions (including paginated history files),
        fetch_companyfacts -> store_companyfacts, ciks_with_new_filings
collectors/price_collector.py
    normalize_yf_frame (multi-ticker yfinance -> long rows + splits).
    drop_incomplete_session (no partial intraday bars).
    PriceCollector.update:
        * groups tickers by required start date (last stored date − 5 days)
        * batches of 50
        * upserts
    latest_closes (screen only, not stored).
collectors/benchmark_collector.py
    update_benchmarks -> benchmark_prices table.
collectors/sources.py
    DataSource registry (sec_edgar, yahoo, fmp, capedge) with capabilities,
    required env vars, PIT notes; configured_sources(), provider_for().
collectors/fmp_client.py
    FMPClient for FMP's /stable API: key from env, daily call budget in
    api_usage, rate limit, retries, "Error Message" -> FMPAccessError,
    FMPBudgetExceeded, raw gzip cache under data/raw/fmp/.
collectors/fmp_collector.py
    Pure parsers (earnings, profile, market cap, prices, splits, delisted)
    plus FMPCollector (per-symbol fetches, calendar snapshot, delisted list,
    budgeted and resumable enrich()).

core/logging_utils.py
    JSON-lines file handler, console handler, DuckDBLogHandler -> system_logs.
core/database.py
    MIGRATIONS (versioned DDL), connect(), init_db(), upsert_df() (transactional
    delete+insert on keys), insert_df(), query_df(), set_meta/get_meta,
    table_counts().
core/calendar.py
    NYSE holiday rules; TradingCalendar (historical sessions + rule-based
    future sessions); classify_timing; first_tradable_session;
    announcement_day0; signal_timeline.
core/earnings.py
    METRIC_TAGS (XBRL tag priority lists), quarterize_facts, quarter_number,
    as_of_series, compute_sue (SUEResult), choose_eps_metric, first_reported,
    build_events_for_company.
core/features.py
    FEATURES_SQL (window functions) -> price_features; rebuild_price_features.
core/universe.py
    SIC -> sector map, mcap buckets, classify_company (ADR/SPAC/fund flags),
    pit_shares, attach_pit_market_cap (vectorised, split-adjusted),
    universe_flags.
core/signals.py
    load_calendar, compute_event_base (expensive stage), standardize (cheap
    stage, rolling window, supports extra signals), build_signals (cached by
    base hash + data_version), persist_signals.
core/market.py
    MarketPanel: wide numpy arrays (dates x tickers) for open/high/low/close/
    adj_close/adj_factor/volume/raw_close/adv20/vol60/cs_spread20.
    bar(), get(), last_valid(), last_date(), bench_value().
core/portfolio.py
    size_entries (inverse vol plus constraints), sector_exposure.
core/risk.py
    evaluate_risk (status machine with hysteresis), rolling_sharpe,
    portfolio_risk_snapshot, sharpe_floor_from_backtest.
core/simulation.py
    Position, Order, Fill, PortfolioState, SessionResult, PEADStrategy (decide,
    planned_exit), simulate_fill, _close_position, process_session.
core/vendor_data.py
    PIT use of FMP data inside the signal engine: load_vendor,
    match_vendor_earnings, apply_vendor_dates (opt-in), calendar_projection
    (snapshot fetched before the decision close only), mcap_fallback.
core/data_validation.py
    CHECKS (SQL integrity and look-ahead checks), run_all_checks ->
    data_quality_checks.

backtesting/engine.py
    BacktestEngine.run, BacktestResult, data_caveats, save_result, load_run,
    list_runs.
backtesting/costs.py
    estimate_cost -> CostEstimate.
backtesting/execution.py
    Documentation and re-export of the fill model.
backtesting/metrics.py
    equity_metrics, annual_returns, trade_metrics, benchmark_relative,
    exposure_metrics, bucket_performance, yearly_profit_share, full_report.
backtesting/validation.py
    PSR, expected_max_sharpe, deflated_sharpe, walk_forward, cost_stress,
    signal_variants, sensitivity, acceptance_criteria.

paper_trading/engine.py
    PaperTradingEngine: account lifecycle, load_state, run, _persist_session.
paper_trading/orders.py
    order_rows, load_pending_orders.
paper_trading/reconciliation.py
    reconcile (ledger re-derivation).
paper_trading/simulator.py
    Fill re-export + BrokerAdapter protocol (future).

ai_research/hypotheses.py
    Hypothesis, SEED (15), registry CRUD, lifecycle (ALLOWED transitions,
    REQUIRES_APPROVAL), PromotionError.
ai_research/features.py
    FeatureContext, FeatureSpec, FEATURES (13 implementable, 2 not),
    compute_feature.
ai_research/validation.py
    forward_labels, build_dataset, validate_hypothesis (stages 1-7),
    run_holdout (stage 8), signal_correlation_matrix.
ai_research/experiment_ledger.py
    record_experiment (append-only, hash chain), load_ledger, trial_count,
    verify_chain.
ai_research/generator.py
    Claude API: generate_hypotheses (structured JSON output), critique.
ai_research/text_features.py
    Exhibit 99.1 download, HTML -> text, lexicon tone, uncertainty share,
    guidance regex.

pipeline/ingest.py
    rebuild_earnings_events, refresh_processed, bump_data_version (shared by
    demo and real).
pipeline/daily.py
    pipeline_lock, StepRunner, screen_candidates, collect_sec_for,
    initial_collect, snapshot_universe, run_daily.

demo/synthetic.py
    DemoSpec, generate (synthetic market + SEC-shaped payloads),
    build_demo_database.

app/main.py
    Page config, sidebar (data-mode toggle, paper status), st.navigation.
app/components/state.py
    Settings, data mode, db_path, cached queries keyed by data_version, cached
    signals.
app/components/ui.py
    CSS, banners, status badges, formatters.
app/components/charts.py
    Plotly builders using the validated palette (dark and light steps).
app/components/config_form.py
    Full StrategyConfig form.
app/pages/*.py
    overview, market_earnings, portfolio, paper_trading_page, risk_management,
    strategy_research, ai_research_page, stochastic_discovery_page, settings.
    (Three page files carry a _page suffix so they cannot shadow the
    paper_trading, ai_research and stochastic_discovery packages when Streamlit runs them as
    scripts.)

tests/
    conftest.py (session fixture: 70-company synthetic DB),
    test_signals_unit.py, test_timing_costs_sizing_risk.py,
    test_integration.py, test_ui_pages.py, test_fmp.py, test_sade.py.
stochastic_discovery/
    Stochastic Alpha Discovery Engine (see section 27 for the module map).
scripts/
    run_daily.sh (cron/launchd wrapper), install_schedule.sh (launchd plist or
    cron line).
.github/workflows/tests.yml
    CI test run.
.streamlit/config.toml
    Dark theme, headless server, telemetry off.

================================================================================
4. CONFIGURATION SYSTEM
================================================================================

Precedence
  * Environment variables (from .env via python-dotenv, never overriding the
    real environment) hold secrets and paths.
  * config/app_settings.json holds the non-secret settings the UI can write.
  * StrategyConfig defaults are filled from AppSettings (initial capital, cost
    defaults, benchmark) by default_strategy_config().

StrategyConfig is the unit of reproducibility
  * config_hash() = sha256 of the sorted JSON of all fields (first 16 hex
    characters). It is stored with every backtest run and ledger entry.
  * signal_hash() covers only the fields that change signal values. It keys
    calculated_signals.
  * core.signals.base_hash() covers only the fields that change the expensive
    event-base stage: signal_mode (it alters the timeline), EPS-history
    settings, sigma floor, benchmark, universe mode and BMO entry. Weights,
    percentiles and the window do NOT invalidate the base, which is why
    walk-forward grids are cheap.

================================================================================
5. DATABASE LAYER AND SCHEMA
================================================================================

Engine: DuckDB, a single file per mode.
Migrations: core/database.MIGRATIONS is an ordered list of (version, desc, sql).
  * init_db() applies the missing versions inside a transaction and records
    them in schema_version.
  * Rule: never edit an applied migration; append version N+1.
Timestamps: naive UTC TIMESTAMPs everywhere. The original local announcement
  time is kept as text (earnings_events.announcement_local,
  announcement_tz = America/New_York).

Raw layer
  raw_downloads(source, resource_key, path, fetched_at, sha256, bytes, status)
    Registry of payloads on disk: data/raw/sec/<key>.gz and
    data/raw/prices/batch_*.parquet.

Reference / ingest tables
  companies
    One row per CIK: ticker, exchange, SIC, sector, entity type, filer
    category, FYE, flags (is_adr, is_spac, is_fund, files_10q),
    exclusion_reason, is_candidate, screen_market_cap, fetch timestamps.
  sec_filings(cik, accession, form, filing_date, acceptance_utc, report_date,
              items, primary_document, is_xbrl)
    acceptance_utc comes from the Submissions acceptanceDateTime, which is true
    UTC (verified: Apple's 16:30 ET releases show 20:30Z in summer and 21:30Z
    in winter).
  daily_prices(ticker, date, open, high, low, close, adj_close, volume, source)
    OHLC are split-adjusted as delivered by Yahoo; adj_close is also
    dividend-adjusted.
  corporate_actions(ticker, date, action='split', value=ratio)
  benchmark_prices(ticker, date, ...)   same shape as daily_prices
  shares_outstanding(cik, as_of_date, shares, accession, form, filed_date,
                     source_tag)
    dei cover-page counts, summed across share classes per filing.
  quarterly_financials(cik, metric, period_start, period_end, value, unit, tag,
                       accession, form, fiscal_year, fiscal_period, filed_date,
                       available_time, derived, derivation)
    EVERY reported version of every quarterly value; key (cik, metric,
    period_end, accession).

Processed tables
  price_features
    Features of section 7.
  earnings_events
    Section 8. Key: event_id = "<cik>-<YYYYMMDD period end>".
  calculated_signals(signal_hash, event_id, ...)
    Snapshot of build_signals output (persisted by the pipeline and the paper
    engine).
  universe_snapshots(snapshot_date, ticker, ...)
    Daily forward-looking survivorship record.

Research / simulation tables
  backtest_runs
    Run metadata, config JSON and hash, metrics JSON, data_mode, caveats,
    kind (backtest | walk_forward_test | hypothesis_dev | hypothesis_holdout),
    experiment link.
  backtest_equity(run_id, date, equity, gross_equity, cash, positions_value,
                  n_positions, benchmark, drawdown, risk_status)
  backtest_trades(run_id, trade_id, ...)
    Full round trips with costs, exit reason, mcap bucket and signal values.
  signal_registry, signal_status_history
    Hypotheses and their lifecycle.
  experiment_ledger
    Append-only, hash-chained (row_sha).

Paper trading tables
  paper_accounts
    Cash, status (RUNNING / PAUSED / HALTED), last_processed_date, start_date,
    config_json, reference_run_id, peak_equity, cum_costs, realized_pnl,
    risk_status, halt_reason.
  portfolio_positions
    Current positions snapshot: units, shares, entry data, planned exit,
    signal_json.
  paper_trading_orders
    All orders with status: PENDING, FILLED, EXPIRED, UNFILLED, CANCELLED or
    REJECTED. simulated = TRUE.
  paper_trading_fills
    Immutable fill ledger. simulated = TRUE.
  paper_equity
    Daily equity series.
  paper_closed_trades

Risk and operations tables
  risk_metrics(scope, as_of, ...)
    scope = "paper:<account>".
  risk_events
    Every status transition with an explanation.
  system_logs
  pipeline_runs(run_id, step, started_at, finished_at, status, rows_affected,
                detail)
  data_quality_checks
  press_release_text
  db_metadata(key, value)
    data_mode, data_version (a random token bumped on every data rebuild; it
    invalidates UI and signal caches), last_* timestamps.

upsert_df
  1. Drop duplicate keys within the frame (last wins).
  2. BEGIN.
  3. DELETE matching keys.
  4. INSERT.
  5. COMMIT, or ROLLBACK on error.
This makes every collector re-runnable without duplicates (tested).

================================================================================
6. DATA COLLECTION
================================================================================

SEC EDGAR (collectors/http.py + sec_collector.py)
  * The User-Agent is mandatory (SEC policy). The client refuses to start
    without one containing "@".
  * Rate limiting: a minimum interval of 1/8 s between requests (the SEC limit
    is 10/s).
  * Retry: up to 5 attempts with exponential back-off (1 s doubling to 30 s) on
    403, 429 and 5xx; immediate failure on 404.

  Endpoints used:
    company_tickers_exchange.json    universe of current filers
    /submissions/CIK##########.json  plus filings.files[] history pages
    /api/xbrl/companyfacts/CIK##########.json
    /api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json
                                     cheap market-cap screen
    /Archives/edgar/daily-index/{y}/QTR{q}/form.YYYYMMDD.idx
                                     incremental detection
    /Archives/edgar/data/{cik}/{acc}/index.json + exhibit
                                     optional press-release text

  parse_companyfacts
    For each metric in METRIC_TAGS it walks the tags in priority order (for
    example Revenues, then RevenueFromContractWithCustomer..., then
    SalesRevenueNet). It keeps periodic forms only and quarterises each tag
    separately (section 8). It then keeps one value per (period_end,
    accession), choosing the best tag and preferring direct over derived
    values. This handles ASC 606 tag switches.
  store_companyfacts
    Maps each accession to its acceptance_utc via sec_filings. Without one, it
    uses the filed date + 29 h (the end of the filing day in New York,
    expressed in UTC) as the conservative available_time.

Yahoo (collectors/price_collector.py)
  * yf.download with auto_adjust=False and actions=True, so we get both Close
    (split-adjusted) and Adj Close (split- and dividend-adjusted) plus split
    events.
  * Incremental: re-fetch from last_date − 5 days to pick up vendor
    corrections. Upserts make the overlap harmless.
  * Partial bars: drop_incomplete_session removes today's bar before 16:30 New
    York time.
  * Raw batches are written to data/raw/prices/*.parquet (best effort).
  * Failures are counted per ticker. yfinance's own logger is silenced to
    CRITICAL.

Candidate screen (pipeline/daily.screen_candidates)
  1. Listed filers (Nasdaq / NYSE / NYSE American / CBOE), excluding tickers
     with "-" or "^" (preferreds, warrants, units).
  2. Join cover-page shares from the last three instant frames.
  3. Multiply by the last Yahoo close to get the market cap.
  4. Keep [min × (1 − buffer), max × (1 + buffer)] with price ≥ ½ the minimum
     and dollar volume ≥ ½ the minimum.
  5. Evenly spaced sample by market cap up to max_companies, plus
     seed_tickers.
  6. Mark companies.is_candidate.

  Note: the screen uses *current* market cap, which is a survivorship-type
  selection for history. The buffer softens it; this is documented.

================================================================================
7. PROCESSED LAYER: PRICE FEATURES (core/features.py)
================================================================================

price_features is built with one CREATE OR REPLACE TABLE ... AS statement of
DuckDB window functions over daily_prices joined to split events. Every window
is trailing (ROWS ... PRECEDING AND CURRENT ROW); the one exception is the
split factor, which looks forward by construction because it describes how the
vendor adjusted history.

  split_cum_log(t) = Σ ln(ratio) over splits with ex-date > t
                     (ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING)
  raw_close        = close × exp(split_cum_log)
                     Split-UNadjusted, i.e. the price actually seen that day.
                     Needed for the $3 filter and for market cap.
  adj_factor       = adj_close / close
                     Converts execution prices (open, close) into total-return
                     units.
  ret              = adj_close_t / adj_close_{t−1} − 1
  dollar_volume    = close × volume
                     Split-invariant, because both are split-adjusted.
  adv20            = AVG(dollar_volume) over 20 rows
  vol60            = STDDEV_SAMP(ret) over 60 rows, requiring ≥ 20 obs
  cs_spread        = Corwin–Schultz (2012) two-day estimator:
                       β = ln(H_{t−1}/L_{t−1})² + ln(H_t/L_t)²
                       γ = ln(max(H)/min(L))² over the two days
                       α = (√(2β) − √β)/(3 − 2√2) − √(γ/(3 − 2√2))
                       S = 2(e^α − 1)/(1 + e^α), floored at 0
                     With the overnight adjustment (shift the day-t range when
                     its low > the previous close, or its high < the previous
                     close).
  cs_spread20      = AVG(cs_spread) over 20 rows, requiring ≥ 5 obs

Why the split factor looking forward is not look-ahead
  Yahoo's history is already split-adjusted with the vendor's knowledge of
  future splits. raw_close undoes that adjustment to recover the price that
  actually printed on day t, which was known on day t. Market cap then combines
  raw_close with the share count as reported, so both sides are as-of t.

================================================================================
8. EARNINGS EVENTS (core/earnings.py, pipeline/ingest.py)
================================================================================

8.1 quarterize_facts(df, instant=False)
  Input: one tag's companyfacts rows (start, end, val, accn, form, filed, fy, fp).
  * Direct quarters: duration 70–110 days -> a quarterly value
    (derived = False).
  * YTD rows (110–380 days) are matched against the prior cumulative value
    with the same start date (from the pool of 70–380 day rows) where:
      - prior.end < row.end
      - prior.filed <= row.filed         <- point-in-time: the prior must
                                            already be public
      - row.end − prior.end is 70–110 days
    Take the most recent prior end, then its most recently filed version.
    Q = YTD(end) − YTD(prior end), derived = True, with a human-readable
    derivation string.
  * This handles Q4 = FY − 9M, quarterly OCF from YTD cash flows, and so on.
  * Within a filing, a direct value beats a derived one.
  * Instant concepts (Assets) pass through with period_start = NULL.

8.2 Versions and point-in-time history
  Every (period_end, accession) is a version with an available_time. Two ways
  to read them:
  * as_of_series(versions, t): latest version per period with
    available_time < t, indexed by quarter_number.
  * The signal engine uses the equivalent O(n) sweep-line instead (section 10).

  quarter_number(p) = round(days since 2000-01-01 / 91.3125)
    A calendar-quarter index that maps 52/53-week fiscal period ends (for
    example Dec 30 vs Dec 31) to the same quarter. YoY comparisons use qn − 4.

8.3 build_events_for_company
  1. choose_eps_metric: diluted EPS unless its period coverage is < 70% of
     basic EPS.
  2. first_reported(versions): the earliest non-amendment version per period.
     This is the value "as announced".
  3. Candidate 8-Ks: form 8-K with item 2.02, sorted by acceptance time.
  4. Walk the periods chronologically. For period p (with report acceptance
     R_p), pick the earliest unused 8-K with acceptance in
     (period_end + 1 day, R_p + 1 hour].
       * Processing chronologically and marking 8-Ks as used means a late
         prior-quarter 8-K is consumed by the prior quarter (tested).
       * If the 8-K precedes the report: announcement = the 8-K,
         classification "8K_ITEM_2.02", flag "eps_from_periodic_report".
       * Otherwise: announcement = the report, classification
         "PERIODIC_REPORT".
       * Periods with report lag > 200 days are skipped as anomalous.
  5. Output, one row per period:
       * eps, revenue and net income (first reported)
       * eps_source_lag_days
       * event_time_utc = available_time_utc = the announcement acceptance
       * report accession, form and time
       * SEC source URL
       * data_flags
  6. rebuild_earnings_events adds is_demo and the local timestamp, upserts on
     event_id, and bumps data_version.

================================================================================
9. TRADING CALENDAR AND TIMING (core/calendar.py)
================================================================================

TradingCalendar(sessions, extend_to)
  * sessions = the distinct benchmark (IWM) dates: ground truth for which days
    traded.
  * extend_to adds rule-based future sessions (an NYSE holiday generator:
    New Year (observed, except a Friday Dec 31), MLK, Presidents, Good Friday
    via the Easter algorithm, Memorial, Juneteenth (≥ 2022), July 4, Labor,
    Thanksgiving, Christmas).
  * n_historical = the number of real sessions. Simulations only run over
    sessions[:n_historical]; future sessions exist only to schedule planned
    exits and projected dates.
  * Navigation is np.searchsorted over datetime64[D]: index_on_or_after,
    index_on_or_before, next_session, prev_session, offset(d, n),
    sessions_between(a, b) (counts the half-open interval (a, b]).

classify_timing(available_utc)
  Converts to America/New_York (DST-aware via zoneinfo):
    non-session day            -> NON_SESSION
    before 09:30               -> BMO
    09:30 to before 16:00      -> DURING
    16:00 or later             -> AMC

signal_timeline(available_utc, cal, mode, bmo_same_day_entry)
  day0
    The first session on or after the local announcement date.
  ear_end
    day0 + 1 session.
  composite / ear_only
    observable_date = ear_end, entry_date = day0 + 2.
  sue_only
    decision = the first session whose close >= available; entry = the next
    session; observable = the session before entry.
    With bmo_same_day_entry and BMO timing: entry = the same morning's open.
  first_tradable
    The first session whose open > available (diagnostic).
  Every session_open_utc / session_close_utc conversion is DST-correct.

================================================================================
10. SIGNAL ENGINE (core/signals.py)
================================================================================

Two stages, so parameter sweeps stay cheap.

Stage 1: compute_event_base(db, cfg)   [cached by (db, base_hash, data_version)]
  a. Load events joined to company flags, all EPS versions, benchmark returns
     and share counts.
  b. SUE sweep line. For each (cik, eps_tag), sort versions by available_time
     and events by available_time_utc. Advance a pointer adding versions with
     available_time < event time into a dict qn -> value (later versions
     overwrite earlier ones), then call compute_sue(dict, qn, eps). This is
     O(versions + events) per company and exactly point-in-time.
  c. Timeline via signal_timeline per event, plus day−1 and day+1 sessions.
  d. EAR. Three LEFT JOINs from a registered DataFrame to price_features (the
     stock ret on d−1, d0, d+1). The benchmark comes from a dict:
       EAR = Σ (r − r_b)
     EAR is set to NaN if day0+1 is beyond the last real session (not yet
     observable).
  e. Decision features. ASOF LEFT JOIN of price_features (raw_close, adv20,
     vol60, cs_spread20) at the observable date. Features more than 7 days
     stale are nulled.
  f. Point-in-time market cap via attach_pit_market_cap (section 11).
  g. Projected next announcement: the company's announcement for quarter
     q − 3 (the same fiscal quarter one year before the NEXT quarter) + 364
     days, if that announcement is before the current one; otherwise day0 +
     91 days.

Stage 2: standardize(base, cfg, extra={})
  a. universe_flags: passes_mcap / price / adv / type -> in_universe, plus a
     readable exclusion reason.
  b. qualifies = in_universe ∧ observable ∧ the signals the mode needs are
     present.
  c. Sort the qualifying rows by observable_date. For each unique date D:
       * window = rows with observable_date in (D − W days, D], found with two
         searchsorted calls
       * n = window size; ref_vol = the median vol60 in the window (for sizing)
       * SUE: winsorise bounds = the window's 1st/99th percentiles; the clipped
         value is reported even when n < min_window_obs
       * if n >= min_window_obs:
           - z = (clip(x) − mean(clip(window))) / sd(clip(window)) for SUE,
             EAR and each extra column
           - composite = w_s·z_sue + w_e·z_ear + Σ w_x·nan_to_num(z_x)
             (mode-specific)
           - rank_pct = the share of the window's composites <= this one
             (composites stored at their own time)
  d. selected = qualifies ∧ rank_pct >= entry_percentile ∧ entry_date known.

  Leakage argument
    Every statistic for date D uses only rows with observable_date <= D.
    test_standardisation_has_no_future_leakage removes all later rows and
    asserts identical outputs.

build_signals = stage 1 (cached) + stage 2. persist=True writes
calculated_signals keyed by signal_hash.

================================================================================
11. UNIVERSE AND POINT-IN-TIME MARKET CAP (core/universe.py)
================================================================================

classify_company (current SEC metadata, NOT point-in-time)
  files_10q
    The company has 10-Q or 10-K filings.
  is_adr
    20-F, 40-F or 6-K filer without 10-Qs.
  is_spac
    SIC 6770, or "ACQUISITION CORP" in the name with SIC in
    {None, 6770, 6799}.
  is_fund
    SIC 6221/6722/6726, fund-like name tokens, or entityType "investment".
  exchange
    Must be a US national exchange.

sic_to_sector
  The narrowest matching SIC range wins. The mapping is approximate, not GICS.

attach_pit_market_cap(events, shares, feats_at, splits, mode)
  1. merge_asof by cik: the latest share count with
     filed_date + 1 day <= decision date.
  2. In approximate mode, a missing count falls back to the cik's earliest
     count (flagged approx_future_shares). In strict mode it stays missing,
     which fails the market-cap filter.
  3. Split adjustment: multiply shares by Π(ratio) over splits with ex-date in
     (share_count_date, decision_date]. A count reported before a 2:1 split is
     doubled.
  4. market_cap = raw_close × adjusted shares.

================================================================================
12. THE SHARED SIMULATION CORE (core/simulation.py)
================================================================================

This module guarantees that backtest and paper performance are comparable.

State
  PortfolioState(cash, initial_capital, positions{ticker: Position},
                 pending[Order], peak_equity, equity_history, equity_dates,
                 traded_events, cum_costs, realized_pnl, risk: RiskState)
  Position
    units (total-return units), shares (indicative), entry date / price /
    adj price / notional / cost, planned_exit_date, sector, market cap, target
    weight, signal snapshot, last prices, bench_at_entry.
  Valuation
    value = units × last adj_close. Dividends therefore accrue through the
    adjusted series.

process_session(state, d, market, strategy, cfg, cal, sharpe_floor,
                reconciliation_ok, decide)
  1. Execute due orders (execution_date <= d) in stage order:
       MOO SELL -> MOO BUY -> MOC SELL.
     * A BUY whose execution session has passed -> EXPIRED.
     * A SELL with no bar -> UNFILLED; it is re-decided the next day because
       its exit condition still holds.
     * A BUY with no bar -> EXPIRED.
     * A BUY larger than cash is scaled down, or REJECTED if below the minimum
       position size.
     * Fills debit or credit cash including costs. Sells produce a closed-trade
       record: gross/net P&L, benchmark return over the hold, holding sessions.
  2. Data-ended check: a position whose last available bar is >= 5 sessions
     old is closed at that last close (reason data_ended). This covers
     delistings within the data we do have.
  3. Mark to market at the close.
  4. Equity, peak, risk evaluation (section 15).
  5. If decide: strategy.decide(...) for the next session. New orders are
     appended only if no pending order exists for the same (ticker, side),
     which prevents duplicate orders.

PEADStrategy.decide(state, d, market, risk)
  Exits (held positions), in this order:
    * planned_exit_date <= the next session -> MOC sell
      (reason holding_period or pre_earnings)
    * a newer announcement for the ticker became available after entry and at
      or before this close -> MOO sell (new_earnings_observed)
    * optional stop-loss variant -> MOO sell
  Entries (only if risk.allow_entries):
    1. Candidates = selected signals with entry_date in
       [next − max_entry_delay_days sessions, next].
    2. Remove events already traded and tickers already held or being traded.
    3. GUARD: keep only observable_date <= d; raise if any entry_date > next.
    4. Attach vol60 and adv20 as of d (MarketPanel.last_valid).
    5. Compute sector weights after the pending exits.
    6. size_entries (section 13).
    7. planned_exit = min(entry + holding_days sessions, the session before the
       projected next announcement − buffer). Skip the trade if that is not
       after entry.
    8. Snapshot the signal into the order (exposed later in the Portfolio
       inspector).

simulate_fill(order, bar, market, cfg, position)
  * Price: open for MOO; close for MOC; (O+H+L+C)/4 for the vwap_proxy entry
    mode.
  * adj_price = price × adj_factor.
  * BUY: units = notional / adj_price.
  * SELL: notional = units × adj_price.
  * Cost: estimate_cost(notional, price, cs_spread20, vol60, adv20, ...) using
    the last valid values within 5 sessions.

Order IDs are uuid4-based ("O" or "F" + 14 hex characters), so they are unique
across processes and runs.

================================================================================
13. BACKTEST ENGINE, METRICS, VALIDATION
================================================================================

BacktestEngine(db, cfg, signals=None, cal=None).run(start, end, ...)
  * Builds signals once (or accepts precomputed ones).
  * Loads a MarketPanel for the tickers that are ever selected inside the
    window, plus the benchmark.
  * Starts flat with initial capital and calls process_session for each
    historical session. On the last session, decide=False.
  * Then liquidates remaining positions at the final close
    (reason end_of_backtest) so every P&L is realised.
  * Computes metrics, annual returns and buckets; attaches caveats
    (data_caveats); persists the run, equity and trades unless persist=False.

  Gross equity = net equity + cumulative costs. This is a first-order
  approximation that ignores the compounding effect of costs on later sizes.

metrics.full_report
  equity_metrics
    total return, CAGR, annualised volatility, Sharpe (rf configurable, √252),
    Sortino, max drawdown, Calmar, skew, raw kurtosis, best/worst day
  gross_* variants
  trade_metrics
    hit rate, average/median trade return, average excess, holding period,
    total costs, average round-trip bps, profit factor, share of trades with
    an assumed spread
  benchmark_relative
    beta, annualised alpha, tracking error, information ratio, correlation,
    benchmark CAGR, excess CAGR
  exposure_metrics
    average exposure, average/max positions, % of days invested, annual
    turnover
  max_year_profit_share

validation.py
  probabilistic_sharpe(sr, sr*, n, skew, kurt)
      = Φ((sr − sr*)·√(n − 1) / √(1 − γ3·sr + (γ4 − 1)/4·sr²))
  expected_max_sharpe(N, Var[SR])
      = √Var·((1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))),
    where γ is the Euler–Mascheroni constant.
  deflated_sharpe
    PSR against that expected maximum. The cross-trial variance comes from
    the recorded trial Sharpes, or falls back to the estimator variance
    (flagged).
  walk_forward
    Yearly folds, train_years history, embargo = holding_days + 5 sessions,
    grid search on train Sharpe, one test run per year, chained
    out-of-sample returns, DSR with the trial count. Signals are cached per
    (signal_hash, percentile).
  cost_stress / signal_variants / sensitivity
    Loops of BacktestEngine runs.
  acceptance_criteria
    The four research thresholds.

================================================================================
14. PAPER-TRADING ENGINE (paper_trading/)
================================================================================

create_account(cfg, start_date, reference_run_id)
  Snaps start_date to a session; last_processed_date = start; inserts an
  initial equity row.

run(until=None)
  1. Read the account. If PAUSED -> return.
  2. reconcile(). On mismatch -> set HALTED (with a reason and a risk_events
     row) and return.
  3. If HALTED -> return.
  4. todo = historical sessions after last_processed_date, up to until.
  5. signals = build_signals(persist=True); state = load_state().
     Pending orders are rebuilt from paper_trading_orders WHERE
     status = 'PENDING'.
  6. MarketPanel covering the held tickers, pending orders and recent
     selections, from (the earliest entry − 120 days).
  7. sharpe_floor = the 5th percentile of the reference backtest's rolling
     126-day Sharpe (if one is set).
  8. For each session: process_session(...), then _persist_session(...) in
     ONE transaction:
       * order upserts and status updates
       * fill inserts
       * closed trades
       * positions snapshot (delete + insert)
       * equity row
       * risk metrics
       * risk events
       * account update (cash, last_processed_date, peak, costs, realised,
         risk status)
     A failure rolls back that session only. The next run resumes there.

reconcile(db, account)
  cash_ledger  = initial − Σ(buy notional + cost) + Σ(sell notional − cost)
  units_ledger = Σ(±units) per ticker
  Compared with paper_accounts.cash and portfolio_positions.units.
  Tolerances: $0.01 and 1e−6 units.

Replay vs forward
  If start_date < created_at − 3 days, the UI labels the sessions before
  created_at as a historical replay.

Consistency test
  test_paper_matches_backtest
    Paper created at (start − 1) versus a backtest starting at start, both up
    to the same end, gives identical trade_ids and net P&L to 1e−9 relative
    tolerance.

================================================================================
15. RISK ENGINE (core/risk.py)
================================================================================

evaluate_risk(equity_history, peak, cfg, date, prev_status, sharpe_floor,
              reconciliation_ok) -> (RiskState, [RiskEvent])

  dd = 1 − equity / peak

  Hysteresis
    The thresholds drop by dd_recovery_buffer (2%) when the previous status
    was already at or above that level, so a trigger clears only at
    threshold − 2%.

  Triggers
    dd > 20%                                     -> NO_NEW_ENTRIES
    dd > 12%                                     -> REDUCED (size_mult = 0.5)
    rolling 126-day Sharpe < floor (if a floor exists and enough history)
                                                 -> PAUSED
    reconciliation_ok = False                    -> HALTED

  Severity order: NORMAL < REDUCED < PAUSED < NO_NEW_ENTRIES < HALTED. The
  most severe trigger wins. allow_entries is true for NORMAL and REDUCED only.

  A RiskEvent is emitted only on a status change, carrying the trigger, value,
  threshold and a plain-English explanation; a "recovered" event is emitted
  when status returns to NORMAL.

portfolio_risk_snapshot
  20/60-day volatility, 6-month Sharpe, gross exposure, cash weight, maximum
  position and sector weight, sector map. Persisted daily to risk_metrics for
  paper trading.

================================================================================
16. AI RESEARCH LAYER (ai_research/)
================================================================================

16.1 Registry and lifecycle (hypotheses.py)
  STATUSES: proposed, in_development, testing, failed, passed_validation,
            paper_trading, approved_for_live, retired

  ALLOWED transitions (explicit graph):
    proposed           -> in_development, testing, retired
    in_development     -> testing, proposed, retired
    testing            -> failed, passed_validation, in_development, retired
    failed             -> in_development, testing, retired
    passed_validation  -> paper_trading, retired, in_development
    paper_trading      -> approved_for_live, retired, passed_validation
    approved_for_live  -> retired, paper_trading
    retired            -> proposed

  REQUIRES_APPROVAL = {paper_trading, approved_for_live}
    * The approver must be a non-empty human name; "llm", "ai", "system" and
      "auto" are rejected.
    * Entering paper_trading additionally requires coming from
      passed_validation.

  Every transition is written to signal_status_history. add_hypothesis sets
  implementable and implementation_note from FEATURES[feature_key].

16.2 Feature library (features.py)
  Each feature is fn(FeatureContext) -> Series indexed by event_id.
  FeatureContext.financial_versions(metric) loads and caches all versions with
  their quarter numbers.

  _pit_values(metric)
    The current quarter's first-reported value, plus the q−4 value as known
    strictly before the announcement.
  _seasonal_surprise(metric)
    The same sweep line + compute_sue as SUE (used for revenue).

  Price-based features come from one DuckDB join at day0, day+1 and day−1.
  They are PIT-safe for composite entries because the signal is observable at
  the close of day+1.

  Text features read press_release_text.
  Not implementable: sue_x_institutional, short_interest_change (no free PIT
  data). compute_feature raises for them.

16.3 Validation (validation.py)
  forward_labels
    Benchmark-excess total return from the entry open (open × adj_factor) to
    the close 60 sessions later. The label end date is kept for purging.

  build_dataset
    Qualifying events + labels + the candidate feature.

  Holdout
    Rows with observable_date >= max − 2 years are held out. Development rows
    must have label_end < holdout_start.

  Stage 1: purged walk-forward CV
    * The development set is split into 5 chronological folds.
    * For k = 1..4: train = folds < k with label_end < test_start − 5 sessions.
    * IC = Spearman(sign × feature, label).
    * Incremental IC = Spearman(sign × feature, label residual after a linear
      fit on the composite estimated on train).
    * Pass: mean incremental IC > 0 and >= 3 positive folds.
  Stage 3
    Trial count from the ledger (+1).
  Stage 6
    Fama–MacBeth by month: regress the label on [1, z(composite), z(feature)].
    t = mean/SE; t_adj = t/√3 for ~3 overlapping monthly cohorts per 60-day
    label. Pass: t_adj >= 2.
  Stage 7
    |Spearman| with SUE, EAR and composite < 0.7.
  Stages 4/5
    Base vs augmented backtests on the development period (augmented =
    standardize(extra={cand_feature: w})). The augmented run is persisted
    (kind hypothesis_dev).
    * DSR >= 0.95, using prior trial Sharpes from the ledger.
    * The 2× cost augmented run must have a positive total return.
  Result
    Recorded in the ledger (status passed_pre_holdout or failed); the registry
    moves to failed on any failure.
  run_holdout
    * Refuses unless a passed_pre_holdout row exists AND no holdout row exists.
    * Runs base vs augmented over the last 2 years.
    * Records the result; moves the hypothesis to passed_validation or failed.

16.4 Ledger (experiment_ledger.py)
  * Insert-only.
  * row_sha = sha256(previous row_sha + JSON of this row without created_at).
  * trial_number = count of non-"note" rows + 1.
  * verify_chain recomputes the chain; test_ledger_append_only_and_tamper_evident
    edits a row and expects detection at that index.
  * Notes (edits, LLM critiques) and retirements are new rows, never updates.

16.5 LLM (generator.py)
  * Anthropic Python SDK, model from PEAD_LLM_MODEL (default
    claude-opus-5-5), output_config effort "medium".
  * Hypothesis generation uses output_config.format json_schema, so responses
    are schema-valid JSON.
  * Calls go through client.beta.messages.create with the server-side refusal
    fallback (betas ["server-side-fallback-2026-07-01"], fallbacks "default").
    If the installed SDK or the model rejects that, it falls back to
    messages.create.
  * Handles stop_reason "refusal" and "max_tokens", plus typed SDK errors
    (authentication, rate limit, connection).
  * The system prompt lists exactly which data exist and which feature keys
    are implemented. Unknown feature keys are nulled.
  * Proposals are stored as proposed / created_by = llm.
  * critique() asks for a skeptical review and is stored as a ledger note.
  * Nothing the LLM returns can change a status beyond "proposed".

================================================================================
17. PIPELINE ORCHESTRATION (pipeline/)
================================================================================

pipeline_lock(settings)
  * data/pipeline.lock holds the PID. An existing lock whose PID is alive
    raises PipelineLocked.
  * A dead PID's lock is treated as stale and removed (crash recovery).

StepRunner.run(name, fn)
  Executes the step, catches exceptions, and writes pipeline_runs(run_id, step,
  started, finished, status, rows, detail with a traceback tail). Independent
  steps keep running after a failure.

initial_collect
  screen -> sec -> benchmarks -> prices -> features -> events -> validate ->
  signals -> universe; sets the last_* metadata.

run_daily(steps=None, demo=False)
  sec
    * Daily form indexes from (last_sec_update − 2 days) to today, intersected
      with the candidates.
    * Plus up to 200 candidates never fetched (recovery from interrupted
      initial runs).
    * Re-fetch submissions and company facts for them.
  prices
    Benchmarks + candidates, incremental.
  features
    Full SQL rebuild (seconds).
  events
    Rebuild for the touched CIKs.
  validate, signals (persist), universe (snapshot), paper (engine.run if an
  account exists).

  Demo mode skips the network steps.

snapshot_universe
  The latest raw price and ADV per candidate as of the last feature date, the
  latest share count filed before that date, type flags -> universe_flags ->
  upsert into universe_snapshots.

Scheduling
  scripts/install_schedule.sh writes ~/Library/LaunchAgents/com.pead.daily.plist
  (Mon–Fri at HH:MM, default 18:30 local). launchd runs a missed job when the
  Mac wakes. Use --cron for a crontab line, or --uninstall.
  scripts/run_daily.sh cds to the project and appends to
  logs/daily_pipeline.log.

================================================================================
18. DEMO / SYNTHETIC DATA (demo/synthetic.py)
================================================================================

Deterministic (numpy default_rng(seed)). generate(spec) produces:

  * A rule calendar from start to end (default: yesterday).
  * A market factor (with two stress episodes) plus 10 sector factors. IWM is
    the compounded market factor with synthetic OHLC.

  * Per company:
      - beta, idiosyncratic vol, log-uniform market cap ($40M–$2.6B), price
        ($4–$60)
      - Quarterly EPS: seasonal random walk with drift plus shocks. The
        standardised shock is the "true surprise".
      - Announcement times with a timing mix: ~45% AMC, ~40% BMO, ~10%
        intraday, ~5% Saturday.
      - Returns = beta·market + sector + idiosyncratic + σ²/2 drag
        compensation
          + an announcement jump (0.025 × surprise + noise) on the reaction
            day
          + a drift of pead_strength × 0.00045 × surprise per day for 60
            sessions   <- the injected PEAD
      - OHLC, volume (with announcement volume spikes); dividend payers have
        adj_close ≠ close.
      - SEC-shaped payloads:
          8-K item 2.02 (85% of firms)
          10-Q with direct quarters, prior-year comparatives (10% restated by
            a cent) and YTD values (6M/9M)
          10-K with full-year values only (forces derived Q4)
          dei shares per filing
          revenue, net income, YTD OCF, assets
      - Edge cases: company 3 delists mid-sample; companies 5 and 17 split
        2:1 (vendor-style adjusted history + a split event + a share-count
        jump); the last company is a SPAC (SIC 6770); the second-to-last
        files only 6-Ks (ADR).

build_demo_database pushes everything through parse_submissions,
parse_companyfacts, refresh_processed and rebuild_earnings_events: the same
code as real data.

================================================================================
19. STREAMLIT APPLICATION (app/)
================================================================================

main.py
  set_page_config(wide); configure logging; CSS; st.navigation with three
  groups (Monitor, Research, System); sidebar data-mode toggle, DB name and
  paper status badges; nav.run().

state.py
  * settings() cached in session_state.
  * data_mode() defaults to REAL if real prices exist, else DEMO.
  * db_path() runs init_db once per path.
  * q(sql, params): st.cache_data keyed by (db, sql, params, data_version), so
    caches invalidate automatically when data is rebuilt.
  * q_live(): uncached reads for fast-changing paper and risk tables.
  * signals(cfg): st.cache_data(max_entries=8) keyed by (db, cfg JSON,
    data_version).
  * strategy_cfg() / set_strategy_cfg(): one StrategyConfig per data mode in
    session_state, shared across pages.

charts.py: dataviz rules
  * The categorical slot order is fixed: strategy = slot 1 (blue), IWM = slot 2
    (orange), gross = slot 3 (aqua), ...
  * Dark and light hex steps are chosen from st.context.theme.type (validated
    palette; not an automatic flip).
  * Status colours (good, warning, serious, critical) are reserved for risk
    and limit states.
  * Diverging = blue ↔ red with a gray midpoint (correlation heatmap, P&L
    bars).
  * 2 px lines, 4 px rounded bar ends, recessive grid, unified x-hover with
    spikes, legend only when there are >= 2 series, a single y-axis per chart.

Pages
  Pages only orchestrate library calls. Long actions show st.progress fed by
  the library's progress_cb. Every page shows the DEMO or REAL banner.
  Informational secondary values are folded into metric values ("net / gross")
  rather than delta arrows.

================================================================================
20. LOGGING AND OBSERVABILITY
================================================================================

  * Logger namespace "pead.*". Console format plus logs/pead.jsonl (one JSON
    object per record, with an optional "context" dict).
  * attach_db_sink(db) adds DuckDBLogHandler (INFO+) -> system_logs, with a
    re-entrancy guard; failures to log never raise.
  * pipeline_runs = step-level audit; data_quality_checks = check history;
    risk_events = risk audit; experiment_ledger = research audit;
    paper_trading_orders/fills = trading audit.

================================================================================
21. TEST SUITE (tests/)
================================================================================

Run: python run.py test (pytest, ~3 min, 123 tests, no network; 44 of them cover S-ADE, see 27.11).

Fixture: conftest.demo_db is a session-scoped 70-company synthetic database
(2014–2021) built through the real ingestion path. demo_db_copy is a writable
per-test copy.

test_signals_unit.py
  SUE formula; minimum history; missing q−4; zero-dispersion floor; current
  quarter excluded from history; Q4 = FY − 9M; a YTD prior filed later is not
  used; restatements hidden until filed; quarter_number with 52/53-week years;
  8-K vs periodic timestamps and the EPS-source flag; late prior-quarter 8-K
  assignment.

test_timing_costs_sizing_risk.py
  DST-aware timing classes; AMC not tradable at the same open; composite entry
  at day0+2; BMO conservative vs same-day; weekend day0; holidays; calendar
  navigation; cost formula; explicit spread assumption; linear multiplier;
  inverse-vol proportionality; 4% cap; ADV cap; sector cap; maximum holdings
  and cash; drawdown triggers and hysteresis; reconciliation halt; Sharpe
  pause; drawdown metric; partial-bar removal.

test_integration.py
  Entry open > availability for every signal; entry after the EAR window; EAR
  equals a manual recomputation; restatement injection (filed in 2099) leaves
  SUE unchanged; standardisation leakage (truncated == full); backtest
  causality (a longer run leaves the earlier equity unchanged); accounting
  identity (equity = cash + positions, final equity = initial + Σ trade P&L,
  cash >= 0, caps respected); cost-stress monotonicity; idempotent event
  rebuild and upsert; paper idempotency and reconciliation; paper == backtest;
  reconciliation mismatch -> HALTED; walk-forward separation (train end +
  holding + 5 <= test start); ledger tamper detection; the human-approval gate;
  unavailable features raise.

test_ui_pages.py
  streamlit.testing AppTest executes every page on the fixture DB; no
  exceptions allowed.

================================================================================
22. POINT-IN-TIME GUARANTEES: AUDIT MAP
================================================================================

  Risk                                  Where it is prevented / detected
  ------------------------------------  ---------------------------------------
  Trading before the announcement       calendar.signal_timeline; simulation
                                        guard; DB check
                                        signal_entry_before_available; test
  Using T+1 close before T+1 is over    composite entry = day0+2; EAR NaN if
                                        day0+1 > the last real session
  Restated EPS in history               versions + sweep line (available_time
                                        < event); restatement-injection test
  Q4 from a 9M figure not yet public    quarterize_facts prior.filed <=
                                        row.filed; unit test
  z-scores using future announcements   trailing window (D−W, D]; leakage test
  Market cap from future shares         merge_asof on filed_date + 1 day;
                                        strict mode; approximate mode flagged
  Partial intraday bars                 drop_incomplete_session; unit test
  Next-earnings exit using actual date  projection from the prior-year
                                        announcement only
  Backtest peeking forward              causality test (extended end date)
  Walk-forward train/test overlap       embargo = holding + 5 sessions; test
  Holdout reuse                         run_holdout one-shot check via ledger
  Survivorship                          NOT preventable with free data -> caveat
                                        on every real run + forward snapshots
  Current-metadata security types       caveat (not point-in-time)

================================================================================
23. PERFORMANCE CHARACTERISTICS (Apple Silicon, demo DB with 250 cos.)
================================================================================

  build demo DB (250 companies, ~930k price rows)      ~40 s
  price_features SQL rebuild                           ~1–5 s
  compute_event_base (~17k events)                     ~3–5 s (then cached)
  standardize                                          < 1 s
  12-year backtest                                     ~10 s
  walk-forward (6 configs × ~11 years)                 ~4 min
  hypothesis validation                                ~35 s
  real collection, 25 companies                        ~2 min (screen ≈ 100 s)

  Hot spots: the per-session Python loop in process_session and MarketPanel
  loading per run. Both are fine for MVP scale. See section 24 for
  parallelisation.

================================================================================
24. EXTENSION GUIDE
================================================================================

Add a new XBRL metric
  Append to METRIC_TAGS (tag priority list). It flows into
  quarterly_financials on the next companyfacts fetch.

Add a research feature
  1. Write fn(ctx) -> Series indexed by event_id, using only _pit_values or
     versions with available_time < the event (or price data observable by
     the entry decision).
  2. Register a FeatureSpec in FEATURES. It becomes selectable in the UI and
     testable by the validation pipeline.

Promote a validated feature into the live composite
  After human approval, pass extra={"col": weight} to standardize. The cleanest
  route is adding the feature column in compute_event_base and an
  "extra_signals" dict to StrategyConfig, which the paper engine and backtester
  then share automatically.

IC-weighted composite
  Estimate the weights quarterly from trailing ICs (purged, from the ledger's
  validation results) and feed them as standardize weights.

Broker integration
  * Implement paper_trading/simulator.BrokerAdapter (submit, fills_since,
    positions).
  * Create a LiveEngine that reuses PEADStrategy.decide for orders, writes
    broker fills into the same fill ledger with simulated = FALSE, and runs
    reconcile() against broker positions; mismatch -> HALTED.

New data vendor (delisted securities)
  Write a collector producing daily_prices / corporate_actions rows (with
  delisting returns as a final bar) and set data_mode metadata. data_caveats
  will drop the survivorship warning only if you change its logic. Do so
  deliberately.

Schema change
  Append (version, description, sql) to MIGRATIONS. Never edit earlier
  entries.

Speed up walk-forward
  Run the grid configs of each fold in a ProcessPoolExecutor (each worker opens
  its own read-only DuckDB connection; DuckDB allows multiple read-only
  connections), and cache MarketPanel across runs that share the same ticker
  set.

================================================================================
25. KNOWN TECHNICAL DEBT
================================================================================

  * Gross equity is net + cumulative costs (it ignores the compounding of
    costs).
  * Positions are not rebalanced between entry and exit (by design for the
    MVP; weights drift).
  * Fama–MacBeth without Newey–West; the DSR variance fallback; a small
    walk-forward grid.
  * The universe screen uses current market cap (buffered) to choose which
    companies to collect at all.
  * The SIC-based sector map is approximate; ADR/SPAC/fund flags use current
    metadata.
  * The DuckDB lock retry (~30 s) can surface "Could not open DuckDB" in the
    UI if a very long write runs concurrently; the pipeline batches writes to
    keep locks short.
  * data_quality_checks.signal_entry_before_available uses 13:30 UTC as the
    earliest possible open (EDT), a conservative bound that could only produce
    false positives with bmo_same_day_entry in winter.
  * LightGBM is listed for future ML signal combination but is not used yet.

================================================================================
26. VENDOR DATA: FINANCIAL MODELING PREP (CAPEDGE)
================================================================================

Why FMP and not CapEdge
  CapEdge (capedge.com) is a free web application without a public API. Its
  help centre lists SEC EDGAR as the primary source and Financial Modeling Prep
  as the market-data provider.
    * EDGAR is already the system's primary source.
    * "Work with CapEdge" is therefore implemented as a first-class FMP
      integration using the user's own FMP key.
    * The CapEdge website is never scraped. Its terms could not be verified,
      and the underlying data is available from the originating sources.
  The registry entry `capedge` documents this (api = False).

Configuration
  FMP_API_KEY            .env (Settings -> Credentials)
  AppSettings:
    fmp_enabled, fmp_daily_call_budget (240), fmp_calls_per_minute (250),
    fmp_refresh_days (7), fmp_fetch_delisted, price_source (yahoo | fmp)
  StrategyConfig (part of base_hash and signal_hash):
    sector_source (auto | sec_sic | fmp)     default auto
    exclude_fmp_flagged_types                default True
    use_fmp_calendar                         default True
    mcap_fallback_fmp                        default True
    use_fmp_announcement_dates               default False

Schema (migration 2)
  companies
    + fmp_sector, fmp_industry, fmp_is_etf, fmp_is_adr, fmp_is_fund,
      fmp_is_active, fmp_fetched_at
  fmp_earnings(symbol, date, snapshot_date, eps_actual, eps_estimated,
               revenue_actual, revenue_estimated, last_updated, report_time,
               fiscal_period, confirmed, fetched_at)
      PK (symbol, date, snapshot_date). Every fetch is kept as a snapshot.
  fmp_earnings_calendar(snapshot_date, symbol, date, eps_estimated,
                        revenue_estimated, last_updated, report_time,
                        fiscal_period, confirmed, fetched_at)
      PK (snapshot_date, symbol, date).
  fmp_market_cap(symbol, date, market_cap, fetched_at)
  fmp_delisted(symbol, company_name, exchange, ipo_date, delisted_date,
               fetched_at)
  api_usage(source, day, calls)
      Per-day call counter (UPSERT with ON CONFLICT).

Endpoints (https://financialmodelingprep.com/stable/...; apikey query param)
  earnings?symbol=                    estimates + actuals per announcement
  earnings-calendar?from&to&includeReportTimes=true
                                      max 90 days, 4000 rows; one call covers
                                      all tickers
  profile?symbol=                     sector, industry, isEtf, isAdr, isFund,
                                      isActivelyTrading, cik
  historical-market-capitalization?symbol=&from=
  historical-price-eod/full?symbol=&from=
                                      split-adjusted OHLCV
  historical-price-eod/dividend-adjusted?symbol=&from=
                                      adjClose
  splits?symbol=                      numerator / denominator
  delisted-companies?page&limit=100
  The report-time, period and confirmation fields of includeReportTimes are
  not documented by name. parse_earnings looks for known candidate keys and
  normalises bmo/amc.

Pipeline
  pipeline/daily.fmp_step
    1. Calendar snapshot (1 call).
    2. Delisted list (weekly, up to 5 pages).
    3. FMPCollector.enrich(candidates): earnings + profile + market cap for
       companies never fetched or older than fmp_refresh_days, oldest first.
       It stops at the budget (FMPBudgetExceeded) and resumes on the next
       run. A refused symbol is marked fetched so it is not retried every run.
  update_prices
    price_source = fmp -> FMPCollector.fetch_prices per ticker (full +
    dividend-adjusted + splits). Tickers that fail, or that are left when the
    budget runs out, fall back to Yahoo in the same run.
  Order: sec -> fmp -> prices -> features -> events -> ... (initial_collect
  runs fmp before prices).

Signal engine integration (compute_event_base)
  a. match_vendor_earnings
     Nearest vendor record within ±5 days of the EDGAR local announcement
     date (latest snapshot). Adds fmp_date, fmp_date_diff_days,
     fmp_eps_actual/estimated, fmp_revenue_actual/estimated,
     fmp_report_time, fmp_snapshot_date.
  b. apply_vendor_dates (opt-in)
     If fmp_date is earlier, available_time = fmp_date 20:00 New York, with
     flag announce_date_from_fmp. Done BEFORE the SUE sweep and the timeline,
     so everything downstream is consistent.
  c. mcap_fallback
     Approximate mode only: for missing or approx_future_shares market caps,
     the latest FMP value within 7 days before the decision date
     (mcap_source = fmp_historical).
  d. Type exclusion
     type_ok &= not (fmp_is_etf or fmp_is_adr or fmp_is_fund).
  e. calendar_projection
     For each event, the earliest calendar date > day0 + 14 days among
     snapshots with fetched_at <= session_close_utc(observable_date)
     (projected_source = fmp_calendar_snapshot). Otherwise the own-history
     projection is kept. PIT by construction: future snapshots cannot
     influence past decisions (tested by injecting 2099 snapshots).
  f. Sector
     auto = FMP sector where present, else SIC (sector_source_used column).

Research features (ai_research/features.py)
  analyst_eps_surprise      (fmp_eps_actual − fmp_eps_estimated) / price
  analyst_revenue_surprise  (rev_actual − rev_est) / |rev_est|
  street_vs_gaap_gap        (fmp_eps_actual − GAAP eps) / price
  Three seeded hypotheses use them. They go through the standard validation
  pipeline. The point-in-time caveat on historical consensus is shown in the
  feature note.

UI
  * Settings & Data
      - Credentials: FMP key
      - Data sources: budget, price source, refresh
      - "Sources (EDGAR / FMP / CapEdge)" tab: registry, coverage, calls
        today, snapshot count, Run FMP enrichment
  * Market & Earnings: "Vendor cross-check (FMP)" tab, the calendar snapshot
    on the Upcoming tab, and FMP fields in the event inspector.
  * Strategy Research form: the five vendor switches.
  * Backtest caveats count FMP-derived market caps, calendar-scheduled exits
    and vendor-date overrides.

Demo
  demo/synthetic.py emits FMP-style rows with a separate RNG, so the core
  synthetic market is unchanged:
    * consensus ≈ the predictable part of EPS, with street EPS ≈ GAAP plus a
      small adjustment
    * calendar snapshots taken 1–3 days after the previous announcement
    * profiles with FMP-style sector names

Tests (tests/test_fmp.py, 16 tests)
  * parsers on documented payloads
  * a mocked session: error message -> exception, key not in the message,
    budget enforcement and counting
  * resumable budgeted enrichment across two "days"
  * the calendar-snapshot PIT rule
  * the vendor-date override (20:00 New York, earlier only)
  * the market-cap fallback (missing only, past values only)
  * future-snapshot injection leaves signals unchanged
  * demo FMP data reaches the signals and features
  * the registry

Not yet verified live
  No FMP key was available while building. The client was exercised against
  the real server for authentication and error handling. Successful-response
  parsing is tested against FMP's documented sample payloads. Run the FMP
  step once with a real key and check the Sources tab.

================================================================================
27. STOCHASTIC ALPHA DISCOVERY ENGINE (stochastic_discovery/)
================================================================================

Purpose
  Find relationships nobody hypothesised. The engine builds random typed
  expression trees, evolves them with genetic programming under several
  objectives at once (including novelty), archives unusual behaviour, and
  validates survivors skeptically.
  It never trades. It shares the experiment ledger, the forward-label
  definition, the cost model, the BacktestEngine and the Deflated Sharpe with
  the rest of the system. It is independent of the Streamlit UI and of the
  PEAD strategy code: it only calls their public functions.

27.1 Module map
  config.py                DiscoveryConfig; mode_preset(exploratory |
                           evolutionary | validation)
  expressions/
    context.py             EvalContext; build_prev_idx (company event
                           history); CrossSection (trailing calendar windows)
    operators.py           Operator dataclass + REGISTRY (53 operators). Each
                           declares arg types, return type, legal parameter
                           values, a vectorised fn, a format string, cost and
                           required variables. apply() sanitises output
                           (inf -> NaN, clip ±1e9).
    expression_tree.py     Node and Expression (tree + horizon gene). Canonical
                           S-expression, infix formula, JSON, metrics,
                           complexity().
    grammar.py             Typed random construction (full / grow / ramped),
                           category-balanced sampling, validate().
    parser.py              S-expression -> tree. Token grammar only: unknown
                           operators, parameters or tokens raise ParseError.
                           Nothing is ever eval'd.
    evaluator.py           Recursive vectorised evaluation with a bounded LRU
                           memo keyed by subtree S-expression.
    simplifier.py          Safe rewrites to a fixed point, plus rank_key()
                           (strips strictly monotone root transforms) for
                           duplicate detection.
  integration/
    variable_registry.py   VarSpec list (57 variables): category, source,
                           calculation, lookback, family/window, dtype;
                           coverage_table(); FORBIDDEN_PREFIXES.
    dataset.py             Dataset (variables, labels, label ends, residual
                           labels, eval mask, months, costs, reference
                           signals, regimes, holdout boundary). Gives out
                           discovery_rows(h) and holdout_rows(h) separately.
    data_adapter.py        load_dataset / build_dataset from DuckDB. Disk
                           cache keyed by dataset version, data_version and
                           StrategyConfig hash.
    synthetic.py           Planted and null benchmark datasets.
    backtest_adapter.py    Augmented-composite backtests with the existing
                           BacktestEngine.
    ai_adapter.py          factual_report() (deterministic) and llm_interpret()
                           (Claude; output stored as an event, labelled
                           speculative).
  evaluation/
    predictive_metrics.py  HorizonView, month ranks, monthly IC (bincount),
                           walk_forward (purge + embargo), t-stats,
                           overlap factor.
    candidate_evaluator.py compute_signal (integrity + behavioural hash) and
                           score (objectives, metrics, 27-d fingerprint,
                           niche).
  novelty/                 novelty_search.py (pairwise distances, kNN novelty,
                           diversity); archive.py (NoveltyArchive + MAP-Elites
                           grid).
  fitness/pareto.py        Non-dominated sort, crowding distance,
                           nsga2_select.
  engine/
    variation.py           10 mutation operators and subtree crossover.
    selection.py           Crowded / novelty tournaments; survivors().
    parallel.py            BatchEvaluator (serial, or a spawn
                           ProcessPoolExecutor that receives the pickled
                           dataset once).
    discovery_engine.py    DiscoveryEngine.run(): the loop, dedup, archive,
                           persistence, control, budget.
  validation/
    stats.py               Block bootstrap, permutation test, BH/BY,
                           Bonferroni, IC-stream DSR.
    pipeline.py            validate() (stages 1–8), holdout_test(),
                           validate_candidate() and run_holdout() (registry
                           integrated).
    null_experiments.py    NULL_KINDS, null_dataset(), run_null_experiment(),
                           summarize().
    batch.py               candidate_pool(), select_batch(), validate_batch():
                           bulk stages 1–8 on the top N by OOS t.
  registry/
    store.py               All DuckDB reads and writes (one transaction per
                           generation), trial_counts().
    lifecycle.py           Statuses, allowed transitions, the human-only gate.
    deletion.py            preview(), delete_run(): delete one run, leaving a
                           deleted_discovery_runs audit record (its trials
                           are no longer counted).
  runner.py                estimate_cost, launch_background (detached
                           subprocess), run_queued, stale_runs.
  benchmark.py             run_benchmark (planted and null synthetic).
  app/pages/stochastic_discovery_page.py
                           The UI. It has the _page suffix for the usual
                           package-shadowing reason.

27.2 Observation unit and point-in-time contract
  Row = one earnings event with a decision date (core.signals.build_signals).
  Rows are sorted by (decision_date, available_time).
  Variables are decision-time information only:
    * Event variables come from the PIT event table (SUE uses only filings
      accepted before the announcement).
    * Price-window variables come from DAILY_SQL: trailing ROWS windows over
      price_features, joined with an ASOF join on date <= decision_date and
      at most 7 days stale.
    * Market variables come from IWM via BENCH_SQL with the same ASOF rule.
      The regime median uses only the previous 252 sessions.
    * Announcement variables (rel_volume, gap, day returns) use day −1..+1
      prices, all at or before the decision close.
  Time-series operators read through prev_idx[k-1, i], the k-th previous event
  of the same CIK by decision order, so they cannot see later events.
  Cross-sectional operators use CrossSection. For row i the population is the
  in-universe events with decision date in (d_i − 90 days, d_i]. Same-day
  events are mutually visible because they are all known at that close.
  Means and stds come from cumulative sums; ranks come from a per-date
  searchsorted over the sorted window.
  Labels (labels[h], label_end[h], resid[h]) are NOT in ctx.variables, so no
  operator can reach them. FORBIDDEN_PREFIXES is asserted in tests.
  Tests:
    * future price rows ×3 → earlier events' variables are unchanged
    * future values altered → past cs_rank is unchanged
    * lag reads only the same company's past

27.3 Periods
  holdout_start = last eligible decision date − 2 years (HOLDOUT_YEARS, as in
  the AI Research Lab).
  discovery_rows(h) = eligible rows with a finite label and
  label_end[h] < holdout_start − embargo (7 calendar days ≈ 5 sessions).
  Evolution, novelty, fingerprints and validation stages 1–8 call
  discovery_rows / view(ds, h) only.
  holdout_rows is called only by holdout_test(). A test monkeypatches it to
  raise during a full engine run plus validate(). A second test changes
  holdout labels and asserts an identical search outcome.

27.4 Candidate evaluation
  compute_signal
    1. Evaluate the tree (memoised).
    2. Integrity on the discovery rows: coverage >= 50 %, >= 8 distinct
       values, no single value covering > 90 %, finite std.
    3. Behavioural hash:
       a. integer mid-ranks v = 2·rank − 1
       b. mirrored to a canonical orientation (sign of the dot product with a
          fixed pseudo-random vector)
       c. quantised to 200 levels, SHA-1, + "@horizon"
       A formula and its negative, or any rank-equivalent rewrite, share the
       hash exactly.
  score (HorizonView for the candidate's horizon)
    * Within-month percentile ranks of signal, label and residual label (the
      label is re-ranked among rows where the signal exists, for an exact
      Spearman).
    * Monthly IC via bincount moments; months with < 10 observations -> NaN.
    * Walk-forward
      - K = 4 month folds.
      - For fold k >= 1 the training months are earlier months whose
        max(label_end) < first test day − embargo. This is the purge.
      - direction = sign(mean train IC); OOS IC = direction × test IC.
      - predictive = mean(OOS IC) / (sd/√n) / √(h/21). The last factor is the
        overlap adjustment.
    * Incremental IC: the same procedure on labels residualised on the
      composite (per-month OLS, computed within each month only).
    * OOS quintiles: rows whose month has a known out-of-sample direction;
      top = signed rank > 0.8. net = mean(label − round-trip cost), where the
      cost is backtesting.costs.estimate_cost × 2 for a notional of
      initial_capital × max_position_weight.
    * stability = ½ · share of folds positive + ½ · share of years positive
      (full-period sign).
    * independence = 1 − max |pooled within-month rank corr| with SUE, EAR and
      the composite.
    * Fingerprint (27 dims, each squashed to about [−1, 1] with tanh, all
      direction-normalised):
        6  correlations with SUE, EAR, composite, log_mcap, vol_60d, ret_60d
        5  IC at h = 5, 10, 20, 40, 60
        3  IC in small, mid, large (PIT size terciles)
        4  IC in high- and low-vol, bull and bear regimes
        1  sector IC dispersion
        5  quintile profile of month-demeaned labels
        3  skew, kurtosis, mode share
    * niche = (SUE dependence, vol tilt, best size tercile, best horizon band,
      regime dependence), each with 3 bins.

27.5 The evolution loop (DiscoveryEngine.run)
  gen 0
    * Optional archive seeds (evolutionary mode), then ramped random trees.
    * Every child is simplified, validated, and checked for uniqueness by
      rank_key against all keys seen in the run.
  Evaluate
    * BatchEvaluator in batches of batch_size.
    * Results are consumed in submission order, so parallel runs are
      deterministic (tested).
    * A result whose hash was already scored in this run, or in a previous
      real run on the same dataset_hash (prior), becomes a duplicate. It takes
      the original's objectives and fingerprint, is marked
      duplicate_of + retired, and is NOT a new trial.
  Novelty
    kNN (k = 10) over population ∪ archive (all prior real runs) ∪ fingerprints
    of the REFERENCE_SIGNALS (SUE, EAR, composite, SUE × size, SUE × vol,
    announcement volume, momentum).
  Archive
    * NoveltyArchive.consider: novelty >= threshold (up to 10 per generation;
      the threshold ×1.1 when full, ×0.95 when empty).
    * MAP-Elites replaces a niche's elite when quality (predictive) is higher,
      or equal and simpler. The displaced elite keeps its row, and an
      elite_displaced event is logged.
  Statuses
    * evaluated → interesting (t >= interesting_t, net top quintile > 0,
      stability >= .6, incremental OOS IC > 0)
    * else novelty_archived if archived
    * invalid or duplicate → retired, with the reason
  Generations 1..G
    1. Check control (pause loops on a 1 s poll; terminate breaks) and the
       budget (max_evaluations, max_minutes).
    2. Parents: crowded tournament (or novelty_tournament / random) over valid
       non-duplicates.
    3. Crossover with p_c (both children kept), then mutation with p_m.
       Clones are always mutated.
    4. Unique children fill population_size − immigrants; the rest are fresh
       random immigrants.
    5. Evaluate, then recompute novelty over population + offspring.
    6. survivors(): round(novelty_weight·N) slots by novelty, the rest by
       NSGA-II; elite_count best-predictive candidates are forced in.
       Optional validation-guided elitism (cfg.validation_selection; every
       vs_every generations): the top vs_candidates valid non-duplicates by
       predictive go through pipeline.validate() with
         family_t = DB scored predictive (real runs) + this run's,
         n_trials = trial_counts().total at start + new trials so far,
         null_maxima from null_experiments, min_null_runs = 0,
         n_perm = vs_permutations, db only if vs_backtests (never for null
         runs), persist_backtests = False.
       validation_score() = required stages passed + 0.99 × (0.5 + 0.5·
       tanh(walk-forward OOS t / 4)). The vs_elites best replace the
       predictive elites for that generation. Results are cached per
       candidate (deterministic), logged as loop_validation events, and
       summarised in the generation's stats_json (validated,
       validation_elites, best_validation_score). Nothing is written to
       validation_results and no status changes. validate_candidate() adds a
       non-required selection_bias stage for candidates from such runs.
    7. Persist: candidates, trees, evaluations, fingerprints, mutations,
       crossovers, archive rows, events, the generation row and Pareto ranks
       in ONE transaction. Then one ledger row (kind sade_generation).
  Summary
    best 10, a parsimony pick (minimum complexity within 0.5 t of the best),
    every scored predictive value (for nulls / BH), archive sizes, timing.
  Reproducibility
    A single numpy Generator(seed) drives every draw. Same seed + same dataset
    + same archive state → identical candidates and metrics (tested). Each
    candidate row stores the run seed; its tree_json reproduces the
    evaluation exactly (tested).

27.6 Validation pipeline (validation/pipeline.py)
  validate(ds, expr, family_t, n_trials, null_maxima, min_null_runs, db, ...)
    1 integrity          re-runs compute_signal.
    2 preliminary        |in-sample IC t| >= 2.
    3 purged_walk_forward
                         5 folds (separate from the 4 inner folds); >= 3
                         positive and OOS t >= 2; folds and purge counts
                         reported.
    4 stability          years >= 60 %; size/regime IC >= −.02; sectors
                         >= 50 % positive (sectors with >= 50 observations).
    5 cost_stress        OOS top quintile net of 1×/2×/3× costs; with a db,
                         augmented_backtests():
                           - composite + candidate with weight 0.5, through
                             core.signals.standardize(extra=...)
                           - BacktestEngine on the dev period, augmented
                             AND plain composite at each cost multiplier
                           - 1× augmented persisted as kind sade_candidate;
                             the rest not persisted
                         improvement_2x = augmented − base total return at
                         2× costs; it must be > 0. (Judging the candidate's
                         contribution, not whether the base strategy is
                         profitable over the period.)
    6 incrementality     max |ρ| < .7, and monthly Fama–MacBeth of label ranks
                         on (composite rank, candidate rank); overlap-adjusted
                         t >= 2.
    7 deflated_sharpe    backtesting.validation.deflated_sharpe on the
                         candidate's excess daily returns (augmented − base
                         at 1× costs; excess_sharpe is stored):
                           - n_trials = store.trial_counts().total (all
                             scored S-ADE candidates + hypothesis trials)
                           - prior Sharpes = excess_sharpe of earlier
                             validations (older records, which stored only
                             absolute Sharpes, are ignored)
                         Without a db: ic_deflated_sharpe on the OOS IC
                         stream, with the cross-trial variance from the
                         family t-stats.
    8 multiple_testing   all four required:
                           - one-sided p of the OOS t <= the BH threshold over
                             the family (every scored candidate + this one)
                           - block bootstrap CI lower bound > 0 (block =
                             ceil(h/21) + 1 months)
                           - within-month permutation p < .05 (300 perms)
                           - null calibration: >= min_null_runs (3) null
                             searches, and the OOS t beats the max of every
                             null search's best
                         BY threshold and Bonferroni are reported.
  validate_candidate()
    Moves the status to under_validation. Builds the family from the DB
    (excluding null runs), the null maxima from null_experiments, and the
    trial count. Stores one validation_results row per stage (attempt n) plus
    one ledger row (sade_validation). On failure the status becomes
    validation_failed; on success it stays under_validation and logs
    holdout_unlocked.
  run_holdout()
    Refuses when:
      * any holdout row exists (one-shot)
      * the latest attempt has a failed required stage
      * the status is not under_validation
      * the actor is empty, system, engine or llm
    Otherwise holdout_test: IC on holdout_rows with the DISCOVERY-fitted
    direction, plus augmented vs base backtests from holdout_start to the last
    session. Pass = IC > 0 and augmented Sharpe >= base. Records the result
    and moves the status to validation_passed or validation_failed.
  Bulk validation (validation/batch.py)
    candidate_pool(): the Validation centre's pool (valid, not duplicate_of,
    not is_null, status interesting / novelty_archived / evaluated /
    under_validation / validation_failed / validation_passed), predictive
    descending, with n_attempts per candidate.
    select_batch(db, ds, n, skip_validated=True, max_corr=0.9) walks the pool
    in order and skips:
      * candidates with any validation attempt (if skip_validated)
      * near-duplicates: |Spearman ρ| over discovery_eval_rows() above
        max_corr with a candidate already chosen (None disables)
      * candidates that cannot be evaluated
    Each skip is returned with its reason.
    validate_batch() calls validate_candidate() for each id in turn. An
    exception becomes that row's error and the batch continues. Progress is
    reported over the whole batch. It never calls run_holdout. Trial counts
    are unchanged, because every scored candidate is already a trial.
    UI: Validation centre → "Bulk validation: top N by OOS t" (Preview /
    Validate batch; optional Run filter). CLI: sade-validate --top N
    [--run-id RUN] [--include-validated] [--max-corr X]; --max-corr 1 keeps
    near-duplicates. candidate_pool(db, run_id) limits the pool to one run.
  Candidate pickers (Candidate explorer, Validation centre)
    candidate_filters(): Run (all or one real run, with counts), search by
    candidate id / formula (explorer: also variables), Sort by (OOS t high→low
    or low→high, newest, oldest, novelty, simplest) and List size (50–20,000,
    default 500). Every candidate is reachable; the caption says when more
    match than are listed.
  Lifecycle
    paper_trading and approved_for_live_consideration need a named human and
    the right predecessor. They are registry states only: nothing wires them
    into the paper account.

27.7 Null experiments
  null_dataset(ds, kind, seed) returns a Dataset copy (variables shared and
  read-only):
    label_permutation  shuffle labels across eligible rows within each month
                       (the same permutation for all horizons); residual
                       labels recomputed
    block_shuffle      the same within calendar quarters
    circular_shift     rotate the date-ordered label vector by >= one year of
                       rows
    random_inputs      permute every variable within each month (labels
                       intact)
    synthetic_null / synthetic_planted   synthetic.build_synthetic
  run_null_experiment
    1. Runs DiscoveryEngine with is_null = True (rows flagged, excluded from
       all real views, trial counts and archives) and seed = cfg.seed + seed.
    2. summarize():
       - max predictive and share of t > 2
       - quantiles, n interesting
       - for the top 5: statistical-stage pass count (walk-forward, stability,
         cost, incrementality, BH, bootstrap, permutation)
    3. Stores a null_experiments row with its description and limitations,
       plus one ledger row (sade_null).
  compare_real_vs_null(): real search maxima vs null maxima (shown in the
  Validation centre).

27.8 Schema (migrations 3 and 4)
  discovery_runs        run_id, mode, status, control (run|pause|terminate),
                        is_null, null_kind, dataset hash and version,
                        config_json, seed, timestamps and heartbeat, counters,
                        pid, estimate_json, summary_json
  candidate_signals     one row per generated candidate:
                          - identity, lineage origin, hashes, sexpr, formula,
                            horizon, variables, operations, size and
                            complexity
                          - validity and duplicate_of
                          - the five objectives and headline metrics
                          - Pareto rank, niche, status, retirement_reason,
                            is_null, random_seed, timing
  expression_trees      candidate_id → tree_json (exact reconstruction)
  candidate_generations per-generation stats, survivors_json, stats_json
  candidate_mutations   child, parent, mutation_type
  candidate_crossovers  child, parent_a, parent_b, detail
  candidate_fingerprints candidate_id, dataset_hash, fingerprint_json, niche
  candidate_evaluations full metrics_json / objectives_json per scored
                        candidate
  novelty_archive       append-only archive rows (novelty | map_elites), niche
                        label, quality, novelty
  validation_results    candidate, attempt, stage, passed, required, reason,
                        details_json, ledger experiment_id
  null_experiments      kind, run_id, description, limitations, config,
                        summary
  discovery_events      status changes (with from/to), elite displacement,
                        run control, archive seeding, LLM explanations,
                        holdout unlock
  experiment_ledger     (shared) kinds sade_generation, sade_validation,
                        sade_holdout, sade_null.
                        ai_research.experiment_ledger.trial_count excludes
                        sade_* kinds; S-ADE counts its own trials per scored
                        candidate.
  deleted_discovery_runs  (migration 4) audit record per deleted run:
                        actor, reason, n_generated, n_scored, family_t_json
                        (OOS t of its scored candidates), excess_sharpes_json
                        (from its cost_stress validations), rows removed.
  Candidates are removed only by an explicit run deletion
  (registry/deletion.py):
    * refused for active runs, for runs with a holdout row or a candidate in
      paper_trading / approved_for_live_consideration, and without a named
      actor
    * one transaction deletes the run's rows from candidate_signals,
      expression_trees, candidate_fingerprints, candidate_evaluations,
      validation_results, novelty_archive, candidate_mutations,
      candidate_crossovers, candidate_generations and discovery_runs
    * kept: null_experiments (null maxima), discovery_events (plus a
      run_deleted event), the experiment ledger, persisted backtest runs
    * deleted runs are NOT counted: trial_counts() excludes them (it reports
      sade_scored_deleted separately for the UI), and validate_candidate()
      leaves their t-stats out of the BH family and their excess Sharpes
      out of the DSR prior Sharpes. Owner's decision, so that deleting
      near-identical formulas stops inflating the search size; it makes
      later validation easier. deleted_family_t() and
      deleted_excess_sharpes() can restore them if reversed.
  UI: Discovery history → "Delete a run".
  Status is a pointer whose history lives in discovery_events.

27.9 Operations
  * UI launch → runner.launch_background: inserts a queued run, then
    Popen([python, run.py, discover, --run-id, ...], start_new_session=True,
    log in logs/<run_id>.log).
  * The UI writes control; the engine polls it between generations.
  * stale_runs() flags runs whose pid is gone, and the UI offers "Mark as
    failed".
  * The dataset cache lives at data/cache/sade/dataset_<db>_<key>.pkl
    (git-ignored, self-written pickles only).
  * Short-lived DuckDB connections: one write transaction per generation.
  * Performance on the demo DB (17.5k events, 5.7k eligible):
      - about 15 ms per candidate (signal about 5 ms, 5-horizon fingerprint
        the rest)
      - 900 evaluations in 16 s
      - dataset build about 15 s, then cached
  * Spawned workers add about 2–3 s of start-up and only pay off when
    per-candidate cost is high.
  * estimate_cost() times 20 random candidates and extrapolates.

27.10 Design decisions
  * Event-level, not daily-level, evaluation. It matches how the strategy
    trades and keeps evaluation in milliseconds. Daily rolling windows enter
    as windowed variables (families ret_*, vol_*, ma_dist_*, iwm_*); window
    mutation moves between family members.
  * Multi-objective, not weighted. NSGA-II keeps trade-offs visible.
    Novelty enters twice: as an objective and as reserved survivor slots,
    because Pareto selection alone is dominated by predictive gains on noise.
  * The horizon is a gene, so the search can find short-horizon effects
    without assuming 60 days. Horizon choice adds to the trial count.
  * Rank-based ICs with learned direction make many rewrites equivalent; the
    dedup layers exploit that so search effort is not wasted.
  * The evaluator never sees the holdout, and the holdout needs a named human
    and runs once. Null searches calibrate the search as a whole, which the
    DSR or BH alone cannot.

27.11 Tests (tests/test_sade.py, 44)
  * grammar: generation, reproducibility, diversity
  * evaluation: arithmetic, safe division, lag, ts_mean, surprise
  * PIT: cs_rank, future-price perturbation of the real dataset
  * parser: round-trip, rejects code
  * variation: each mutation type, crossover limits including the
    SUE×Momentum example
  * dedup: structural, rank-equivalent, behavioural (negation)
  * simplifier and complexity limits
  * selection: NSGA-II sort and crowding, novelty slots
  * metrics: IC vs scipy, purge and embargo accounting, fingerprints
    direction-free, costs reduce returns, independence
  * novelty: kNN, archive insertion of unprofitable outliers, MAP-Elites
    displacement
  * engine: reproducibility and monotone elitism
  * benchmarks: planted recovery (top-10 rank corr with truth > 0.8), and a
    null search with no validated discovery
  * holdout: isolation trap, holdout-label invariance
  * statistics: BH/BY, DSR vs trials, null marginals
  * lifecycle gate
  * DB: persistence, reconstruction, cross-run dedup, ledger chain intact
  * workflow: validation and the one-shot human holdout
  * bulk validation: top-N order, validated / near-duplicate skips, errors
    do not stop the batch
  * validation-guided elitism: optional, validated elites survive, cache,
    selection_bias flag; validation_score ordering
  * run deletion: holdout / active / named-person guards, no orphans,
    deleted trials drop out of the count
  * UI: page render with runs

27.12 Known limitations and next steps
  See README "Stochastic Discovery → Limitations" and next-steps item 11. In
  short:
    * inner OOS months are reused by the search
    * overlap-adjusted (not HAC) t-stats
    * null p-value resolution is 1/(R+1)
    * the 2-year holdout is short
    * real data is survivor-biased
    * there is no daily-frequency evaluation
    * approved formulas are not wired into paper trading automatically
