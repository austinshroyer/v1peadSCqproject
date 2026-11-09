# PEAD Research Terminal

A local-first quantitative research, backtesting and paper-trading system for **Post-Earnings Announcement Drift
(PEAD) in US small-cap equities**. It runs on your Mac with free data (SEC EDGAR and Yahoo Finance) and a single
DuckDB file. It can optionally add **CapEdge's data** through Financial Modeling Prep, CapEdge's market-data
vendor ([details](#capedge--financial-modeling-prep)). It covers the whole loop from raw filings to a monitored
paper portfolio:

```
SEC EDGAR + Yahoo  →  DuckDB (raw → processed)  →  point-in-time earnings events
   →  SUE + EAR signals  →  composite ranking  →  universe + sizing + costs
   →  chronological backtest / walk-forward / stress tests
   →  paper trading (same code path)  →  risk controls  →  dashboard
   →  AI research lab (hypotheses, validation, append-only experiment ledger)
   →  stochastic discovery (genetic programming, novelty search, null-calibrated validation)
```

> **Research software, not investment advice.** Backtests on free historical data are biased (see
> [Data limitations](#data-limitations)). Paper trading is simulated, and no broker is connected.

---

## Contents

1. [Quick start](#quick-start)
2. [What you get](#what-you-get)
3. [Installation](#installation)
4. [Configuration](#configuration)
5. [Collecting initial data](#collecting-initial-data)
6. [Running backtests](#running-backtests)
7. [Walk-forward validation and acceptance criteria](#walk-forward-validation-and-acceptance-criteria)
8. [Paper trading](#paper-trading)
9. [Risk management](#risk-management)
10. [AI Research Lab](#ai-research-lab)
11. [CapEdge / Financial Modeling Prep](#capedge--financial-modeling-prep)
12. [Stochastic Discovery (S-ADE)](#stochastic-discovery-s-ade)
13. [Automation and scheduling](#automation-and-scheduling)
14. [The dashboard, page by page](#the-dashboard-page-by-page)
15. [Strategy methodology](#strategy-methodology)
16. [Point-in-time integrity](#point-in-time-integrity)
17. [Data limitations](#data-limitations)
18. [Testing](#testing)
19. [Command reference](#command-reference)
20. [Project layout](#project-layout)
21. [Incomplete features and recommended next steps](#incomplete-features-and-recommended-next-steps)
22. [Troubleshooting](#troubleshooting)

---

## Quick start

```bash
python3 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.txt
```
```bash
cp .env.example .env
```
```bash
python run.py
```

The first launch builds a **synthetic demo database** (about one minute), then opens the dashboard at
<http://localhost:8501>. Demo mode is marked throughout the interface, so you can explore every page before
collecting any real data.

To use real data, open **Settings & Data → Credentials**, enter an SEC User-Agent such as
`Jane Doe jane@yourdomain.com`, then click **Run initial collection** (or run `python run.py collect`).

---

## What you get

| Module | What works |
|---|---|
| **A. Data & database** | SEC Submissions, Company Facts, Frames and the daily form index; Yahoo daily OHLCV, adjusted close and splits; IWM/SPY benchmarks; 25+ DuckDB tables with versioned migrations; raw payloads kept on disk; idempotent upserts; data-quality and look-ahead checks |
| **B. PEAD engine** | Seasonal-random-walk SUE (point-in-time EPS history), 3-day IWM-adjusted EAR, rolling 90-day winsorise and z-score, composite or SUE-only or EAR-only, top-decile selection, investable-universe filters with point-in-time market cap |
| **C. Backtesting** | Chronological event-driven simulation, MOO entries and MOC exits, Corwin–Schultz plus square-root-impact costs, inverse-volatility sizing with position, ADV, sector, count and cash limits, 25+ metrics, gross vs net, annual and market-cap-bucket breakdowns, 1×/1.5×/2× cost stress, sensitivity, saved and compared runs |
| **C5. Validation** | Purged and embargoed walk-forward parameter selection, out-of-sample equity, trial counting, Deflated Sharpe Ratio, acceptance-criteria checklist |
| **D. Portfolio & risk** | Model target portfolio, drawdown-based size reduction and entry stop, 6-month-Sharpe pause, reconciliation halt, concentration, sector, exposure and volatility monitoring, every risk event logged with an explanation |
| **E. Paper trading** | Persistent DuckDB account, start/pause/resume/reset, simulated fills, catch-up after missed runs, exactly-once processing, ledger reconciliation, performance vs IWM. It uses **the same code as the backtester**, and a test asserts the two produce identical trades. |
| **F. AI research** | Hypothesis registry seeded with the plan's 15 feature families, 13 implemented point-in-time features (2 honestly marked unavailable), an 8-stage validation pipeline with a one-shot 2-year holdout, an append-only hash-chained experiment ledger, a lifecycle that requires human approval, and optional Claude-assisted generation and critique |
| **Vendor data** | Optional CapEdge/FMP source: consensus EPS and revenue surprise features, an EDGAR-vs-vendor date cross-check, forward-calendar snapshots for point-in-time exits, FMP sectors and ETF/ADR/fund flags, market-cap fallback, FMP prices with Yahoo fallback, and a delisted list. Budgeted for the free plan and resumable |
| **G. Stochastic discovery** | Genetic-programming search over 57 point-in-time variables × 53 typed operators: random expression trees, NSGA-II multi-objective selection (predictive, novelty, stability, simplicity, independence), novelty search + MAP-Elites archives, 9-stage validation with BH/FDR, block bootstrap, permutation tests, Deflated Sharpe over every trial, null-search calibration and a one-shot holdout; synthetic recovery benchmark; full lineage in DuckDB |
| **UI** | 9-page Streamlit research terminal with a dark theme by default and Plotly charts |
| **Ops** | `python run.py …` CLI, launchd/cron installer, lock file, step-level pipeline log, CI workflow, 117 automated tests |

---

## Installation

Requirements: macOS (Linux also works), Python ≥ 3.11 (tested on 3.14), about 2 GB of disk for a 1,000-company
universe.

```bash
python3 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.txt
```

`python run.py` re-launches itself inside `.venv` if you call it with a system Python that lacks the dependencies.

**Optional:** LightGBM needs OpenMP on macOS (`brew install libomp`). The MVP does not need LightGBM. It is included
for future ML-based signal combination, and nothing imports it at runtime.

---

## Configuration

### `.env` (secrets, git-ignored)

| Variable | Required | Purpose |
|---|---|---|
| `SEC_USER_AGENT` | for real data | SEC fair-access policy: a name plus contact email, e.g. `Jane Doe jane@domain.com` |
| `FMP_API_KEY` | optional | Financial Modeling Prep (CapEdge's data vendor): consensus estimates, forward earnings calendar, sectors, ETF/ADR/fund flags, market-cap history, optional prices |
| `ANTHROPIC_API_KEY` | optional | enables LLM hypothesis generation and critique in the AI Research Lab |
| `PEAD_LLM_MODEL` | optional | defaults to `claude-opus-5-5` |
| `PEAD_DATA_DIR`, `PEAD_DB_PATH`, `PEAD_DEMO_DB_PATH` | optional | relocate data and databases |
| `ALPACA_*`, `IBKR_*` | unused | reserved for a future broker adapter |

You can also set these from **Settings & Data → Credentials**, which writes the local `.env`.

### `config/app_settings.json` (non-secret, written by the Settings page)

Benchmark (`IWM`), extra benchmarks, price-history start (`2005-01-01`), candidate-universe size (`max_companies`,
default 400), screen buffer, always-include tickers, SEC request rate, default capital and cost assumptions, and
whether to download press-release text.

### Strategy parameters

Every parameter in `config/settings.py::StrategyConfig` can be edited on **Strategy Research → Configure & run**:
signal mode and weights, standardisation window, entry percentile, minimum EPS history, universe bounds, holding
period, capital, target and maximum holdings, position, ADV and sector caps, cost model (k, assumed spread,
commission, multiplier), risk overlays, an optional stop-loss variant, and the entry-price convention. Each backtest
stores its full configuration and a hash of it.

---

## Collecting initial data

```bash
python run.py collect --max-companies 400
```

What happens, logged step by step in `pipeline_runs`:

1. **Screen.** `company_tickers_exchange.json` lists every current SEC filer. Cover-page shares from the Frames API
   are multiplied by the last Yahoo close, and filers on US national exchanges between $25M and $3B market cap (the
   strategy band ± a 50% buffer, so historical drift is captured) become *candidates*. If there are more than
   `max_companies`, the system takes an evenly spaced sample across the market-cap range.
2. **SEC.** For each candidate it fetches the full filing history (Submissions API, with true UTC acceptance
   timestamps and 8-K item codes) and every XBRL fact version (Company Facts). At 8 requests per second this takes
   about 2 requests per company.
3. **Prices.** Yahoo daily bars from 2005, plus split events and the IWM/SPY benchmarks.
4. **Features.** DuckDB window SQL computes split-unadjusted prices, returns, ADV20, 60-day volatility and
   Corwin–Schultz spreads.
5. **Events.** One earnings event per company-quarter, with point-in-time timestamps.
6. **Validate, signals, universe snapshot.**

A 25-company test run took about 2 minutes. 400 companies take roughly 10–20 minutes. You can re-run the command at
any time because every step is idempotent. You can also start collection from **Settings & Data → Refresh controls**.

---

## Running backtests

**Dashboard:** Strategy Research → Configure & run → set parameters and dates → **Run backtest** → Results.

**CLI:**

```bash
python run.py backtest --start 2014-01-01 --mode composite
```
```bash
python run.py backtest --demo --mode sue_only
```

The Results tab shows:

- CAGR and Sharpe (net and gross), max drawdown, volatility, total and excess return, trade count, hit rate, average
  trade, holding period, positions and exposure, turnover, and costs.
- Charts: equity vs IWM with net and gross, drawdown with the risk-trigger lines, open positions, and annual returns
  with each year's share of profit.
- Breakdowns by market-cap bucket and by exit reason, the trade-return distribution, and a filterable, downloadable
  trade log.
- Data caveats: survivorship, approximate market caps, EPS sourcing, or a SYNTHETIC banner.

Other tabs: **Compare runs** (overlay up to 6), **Signal variants** (SUE-only vs EAR-only vs composite),
**Cost stress** (1×, 1.5×, 2×), **Sensitivity** (any parameter, with each value counted as a trial), and
**Walk-forward** and **Acceptance** (next section).

---

## Walk-forward validation and acceptance criteria

For each test year *Y*:

1. Training window = `[Y − train_years, Y − embargo)`. Every parameter combination in the grid (default: entry
   percentile ∈ {0.8, 0.9} × SUE weight ∈ {0.3, 0.5, 0.7}) is backtested **only** on that window.
2. Purge plus embargo = `holding_days + 5` sessions between the end of training and the start of the test, so no
   training trade's 60-day outcome overlaps the test year.
3. The best training configuration (by Sharpe) runs **once** on year *Y*, starting flat.
4. Test years are chained into an out-of-sample equity curve. Every training run counts toward the Deflated Sharpe
   Ratio.

The **Acceptance** tab checks the research thresholds:

| Criterion | Source |
|---|---|
| OOS net Sharpe ≥ 0.8 | walk-forward |
| Profitable at 2× costs | cost stress |
| No year > 30% of total profit | selected run's trades |
| Positive P&L in more than one market-cap bucket | selected run's trades |

Results are labelled as one of three classes: **historical backtest** (in-sample), **walk-forward out-of-sample**
(still survivor-biased on real data), and **paper forward test** (sessions after the paper account's creation date).
Only the last is a true forward test.

---

## Paper trading

**Dashboard → Paper Trading:**

- **Create account:** uses the current Strategy Research parameters and capital. A start date of *today* gives a true
  forward test. An earlier date replays history through the paper engine, which the UI labels as a replay. You can
  optionally pick a reference backtest to arm the Sharpe kill-switch.
- **Run now** processes every session since the last run: it fills yesterday's orders, marks to market, runs risk
  checks and decides the next orders. The daily scheduler does the same thing automatically.
- **Pause / Resume / Reset** (reset asks for confirmation and deletes the account's orders, fills and history).
- Tabs: open positions, pending orders, **simulated fills** (every row has `simulated = TRUE`), closed trades, and
  reconciliation status.

**CLI:**

```bash
python run.py paper --create
```
```bash
python run.py paper
```
```bash
python run.py paper --reset --start-date 2025-01-02
```

**Guarantees:**

- *Same logic as backtests.* Both call `core.simulation.process_session`. `tests/test_integration.py::test_paper_matches_backtest`
  asserts identical trade IDs and P&L.
- *Exactly once.* Each session is committed in one transaction, and `last_processed_date` advances only on commit.
  Re-running is a no-op, and a crash leaves the account at the last completed session.
- *Reconciled.* Before every run, cash and units are re-derived from the immutable fill ledger. A mismatch sets the
  account to **HALTED**.

---

## Risk management

| Trigger | Status | Action |
|---|---|---|
| Drawdown > 12% | `REDUCED` | new positions sized at 50% |
| Drawdown > 20% | `NO_NEW_ENTRIES` | no new entries; existing positions run off |
| 6-month Sharpe < reference backtest's 5th percentile | `PAUSED` | no new entries; flag for investigation |
| Reconciliation mismatch | `HALTED` | paper trading halted until resolved |

A trigger clears only after drawdown falls 2 percentage points below its threshold (hysteresis). Each transition is
written to `risk_events` with a plain-English explanation. The Risk page shows the kill-switch, the reason it fired,
limit utilisation (drawdown, position and sector caps, holdings, exposure), volatility, cash and sector charts, and
the event history. The same logic runs inside backtests.

---

## AI Research Lab

The AI layer is a **skeptical research assistant**. It does not deploy strategies.

- **Registry.** The 15 seeded hypotheses cover surprise quality, conditioning, release text, persistence and market
  reaction. Each records its name, definition, exact formula, data requirements, rationale, expected direction,
  holding period, validation method and date. You can add, edit or retire hypotheses.
- **Feature library.** 13 point-in-time features: revenue surprise, gross-margin change, accruals, OCF/earnings,
  SUE×size, SUE×volatility, positive-SUE streak, SUE momentum, volume spike, reaction intraday drift, and three
  press-release text features. *SUE × institutional ownership* and *short-interest change* are marked **not
  implementable**, because free point-in-time data does not exist. They are never fabricated.
- **Validation:**
  1. Purged walk-forward CV over 5 chronological folds with a 5-session embargo: rank IC and incremental IC
     (residual of returns on the composite).
  2. Embargo recorded.
  3. Trial count from the ledger.
  4. Deflated Sharpe of the augmented strategy (composite + candidate).
  5. Augmented strategy must be profitable at 2× costs.
  6. Fama–MacBeth incremental t-stat ≥ 2 (overlap-adjusted).
  7. |ρ| < 0.7 with SUE, EAR and the composite.
  8. **Final 2-year holdout:** locked until stages 1–7 pass, and can run only once per hypothesis.
- **Experiment ledger.** Append-only and SHA-256 hash-chained. The UI verifies the chain, and a test proves tampering
  is detected. Every backtest, variant, stress test, sensitivity value, walk-forward trial and validation is recorded.
- **Lifecycle:** proposed → in development → testing → failed or passed validation → paper trading → approved for
  live consideration → retired. Entering *paper trading* or *approved for live* requires a **named human approver**.
  "llm", "ai", "system" and blank names are rejected.
- **LLM (optional).** With `ANTHROPIC_API_KEY` set, Claude (default `claude-opus-5-5`, structured JSON output,
  server-side refusal fallback) proposes hypotheses constrained to the data and feature keys that exist, and can
  critique validation results. Proposals enter as `proposed` and go through the same deterministic tests.
- **Signal correlation** heatmap across SUE, EAR, the composite and the candidates.

---

## CapEdge / Financial Modeling Prep

[CapEdge](https://capedge.com) is a free web app for SEC filings, institutional holdings and company financials.
**It has no public API.** According to its
[data-sources page](https://help.capedge.com/capedge-data-sources/), its filings data comes from SEC EDGAR and its
market data from **Financial Modeling Prep (FMP)**. This system already reads EDGAR directly, so CapEdge support means
integrating FMP through your own API key. Scraping CapEdge's website is deliberately avoided.

**Setup:** get a free key at <https://site.financialmodelingprep.com> (250 calls/day). Add it on **Settings & Data →
Credentials** or as `FMP_API_KEY` in `.env`. Budget and price-source options are under **Settings & Data → Data
sources**, and status is on the **Sources (EDGAR / FMP / CapEdge)** tab.

What FMP adds, and how each piece is kept point-in-time:

| Data | Endpoint | Used for | Point-in-time treatment |
|---|---|---|---|
| Earnings history with consensus estimates | `/stable/earnings` | analyst EPS and revenue surprise; street-vs-GAAP gap (AI Lab features); EDGAR-vs-vendor date cross-check | every fetch is kept as a dated snapshot; historical consensus is vendor-reconstructed, so it is a **research feature only**, flagged |
| Forward earnings calendar | `/stable/earnings-calendar` (one call covers every ticker for 90 days) | pre-earnings exit date | a snapshot is used only if it was **fetched before the decision close**; a test injects future snapshots and asserts signals are unchanged |
| Company profile | `/stable/profile` | sector (`sector_source = auto`), ETF/ADR/fund exclusions | current-state, like the SEC metadata (disclosed) |
| Historical market cap | `/stable/historical-market-capitalization` | fallback when no SEC share count exists | approximate universe mode only; flagged `fmp_historical` |
| Prices and splits | `/stable/historical-price-eod/full`, `/dividend-adjusted`, `/splits` | alternative price source (`price_source = fmp`) | same feature pipeline; anything FMP cannot serve falls back to Yahoo |
| Delisted companies | `/stable/delisted-companies` | survivorship diagnostics | informational |
| Announcement dates | `/stable/earnings` | **opt-in** override when the vendor date is earlier than EDGAR's | set to the end of the vendor date (20:00 New York), which is conservative because FMP gives no reliable time of day |

**Budget and resumption.** Calls are counted per day in `api_usage`. A run stops cleanly at
`fmp_daily_call_budget` (default 240) and continues the next day with the companies it has not yet enriched or that
are stale. Each run uses one call for the calendar, about 5 calls weekly for the delisted list, and 3 calls per
company for earnings, profile and market cap. FMP prices cost 2–3 more calls per ticker per update; a paid plan is
recommended for that.

**Strategy switches** (Strategy Research → Configure, all part of the signal hash):

| Switch | Default |
|---|---|
| `sector_source` (auto / sec_sic / fmp) | auto |
| `exclude_fmp_flagged_types` | on |
| `use_fmp_calendar` | on |
| `mcap_fallback_fmp` | on |
| `use_fmp_announcement_dates` | off |

With no FMP data, every switch is a no-op, and results are identical to a system without FMP.

**Where it shows up:**
- Market & Earnings → **Vendor cross-check (FMP)**: date agreement, a breakdown by EDGAR classification, and SUE vs
  consensus surprise.
- The Upcoming tab shows the latest calendar snapshot.
- The event inspector shows the FMP fields.
- Backtest caveats count every FMP-derived input.
- Demo mode includes synthetic FMP-style rows, so all of this can be explored without a key.

**FMP limitations:**
- The free plan has limited coverage and about 5 years of history.
- Historical consensus estimates and market caps cannot be verified point-in-time.
- The `includeReportTimes` field names are not documented, so the collector detects them by pattern and stores raw
  values.
- FMP's terms require a licence to redistribute or publicly display its data. This app is for local use.

---

## Stochastic Discovery (S-ADE)

The **Stochastic Alpha Discovery Engine** searches for predictive relationships that nobody hypothesised. It builds
random mathematical formulas from the variables in the database, evolves the promising and the *unusual* ones with
genetic programming, and puts the survivors through a skeptical validation sequence. It is a research laboratory: it
never deploys a signal or places an order, and promotion beyond validation needs a named human approver.

Open it under **Research → Stochastic Discovery** (also linked from the AI Research Lab).

### How it works, in one picture

```
variables (57, all point-in-time)  +  operators (53, typed)
      → random expression trees (ramped half-and-half)
      → evaluate on the DISCOVERY period (the last 2 years are locked away)
      → objectives: predictive · novelty · stability · simplicity · independence
      → NSGA-II Pareto selection + reserved novelty slots + elites
      → subtree crossover + 10 typed mutation operators + immigrants
      → novelty archive + MAP-Elites niches (kept unless their run is deleted)
      → repeat; then validation centre → one-shot holdout → human decision
```

**Representation.** A candidate is a typed expression tree plus a *horizon gene* (5, 10, 20, 40 or 60 sessions), for
example `(mul rel_volume sue)@20`, which reads SUE × relative volume predicting 20-session returns. Trees are plain
data: they are never executed as Python code (no `eval`). They serialise to a canonical S-expression and to JSON, so
every stored candidate can be rebuilt and re-scored exactly.

**Observation unit.** One row per earnings event. Every variable is the value known at the event's decision close
(day 0+1), the same moment the PEAD strategy decides. The label is the forward IWM-excess return from the next open,
taken from the AI Research Lab's `forward_labels`.

**Variables.** 57 are registered (56 are available in the demo database), across earnings, announcement reaction, price action, volume, volatility, liquidity,
company and market regime. Only variables that exist in your database with at least 20 % coverage are used. Analyst
surprise appears only when FMP data is present. The **Registries** tab lists each variable's source, calculation,
lookback, coverage and date range.

**Operators.** 53 of them:
- arithmetic: safe division, bounded power, modulo
- nonlinear: signed log and square root, bounded exp, sigmoid, tanh, sign, square, reciprocal
- time-series over the company's own event history: lag, diff, %change, rolling mean, std, min, max, rank, z-score,
  skew, kurtosis, correlation and covariance, MA-ratio, volatility
- cross-sectional over a trailing 90-day window: rank, z-score, Gaussian rank, sector rank, size-tercile rank
- conditional: >, <, AND, OR, NOT, if-then-else, filters, top-quantile thresholds
- financial: own-history surprise, consistency, risk-adjusted, net of spread, market-relative, sector-relative

Adding an operator is one `register(...)` call in `stochastic_discovery/expressions/operators.py`.

### Discovery and fitness

Fitness is **five separate objectives**, never a single blended score:

| Objective | Definition |
|---|---|
| predictive | Walk-forward out-of-sample rank-IC t-statistic at the candidate's horizon. The signal's direction is fitted only on earlier months, with label-overlap purging and an embargo. |
| novelty | Mean distance to the 10 nearest behavioural fingerprints among the population, the archive of all past runs, and existing PEAD signals |
| stability | ½ × share of positive out-of-sample folds + ½ × share of positive years |
| simplicity | −(nodes + ½·depth + 2·conditionals + ½·distinct variables) |
| independence | 1 − max \|rank correlation\| with SUE, EAR and the PEAD composite |

Survivors are chosen by **NSGA-II** over the objectives you enable. A configurable share of the population
(**novelty weighting**) is reserved for the most novel candidates. Elites are always kept, and fresh random
**immigrants** keep diversity up.

Duplicates are never re-evaluated:
- **Structurally:** commutative ordering is canonicalised, the tree is simplified, and monotone transforms at the root
  are stripped.
- **Behaviourally:** an orientation-free hash of the signal's ranks is compared. A formula and its negative count as
  the same discovery.

The engine also reports a **parsimony pick**: the simplest candidate within 0.5 t of the best.

A candidate is marked **interesting** when all of these hold: OOS t ≥ 2, positive top-quintile return net of
estimated costs, stability ≥ 0.6, and positive incremental (composite-residual) OOS IC. Interesting means
"worth validating", not "works".

### Novelty search

Each candidate gets a 27-dimensional **behavioural fingerprint** describing what it *does*, not what its formula
looks like:
- correlations with SUE, EAR, the composite, size, volatility and momentum
- IC at each horizon
- IC in small, mid and large caps, in high- and low-volatility regimes, and in bull and bear regimes
- sector dispersion
- the shape of its quintile returns
- its distribution

Two archives keep unusual ideas alive even when they are unprofitable:
- **Novelty archive:** anything whose novelty exceeds an adaptive threshold.
- **MAP-Elites:** the best candidate in each of 243 behavioural niches. The axes are SUE dependence, volatility tilt,
  size profile, horizon profile and regime dependence.

Displaced elites keep their rows. The **Novelty archive** tab shows a behaviour map (a 2-D projection of the
fingerprints) and the niche grid. Each candidate is marked validated ✓, interesting ▲, novel ●, failed ✕, or
retired/redundant ■.

### Statistical validation (Validation centre)

Stages 1–8 use only the discovery period.

1. **Integrity:** coverage ≥ 50 %, not degenerate, finite.
2. **Preliminary:** in-sample \|IC t\| ≥ 2.
3. **Purged walk-forward:** 5 folds; at least 3 of 4 test folds positive and OOS t ≥ 2.
4. **Stability:** ≥ 60 % of years positive; no size tercile or regime with IC below −0.02; ≥ 50 % of sectors
   positive.
5. **Cost stress:** top-quintile return net of 2× costs > 0, **and**, at 2× costs in the existing `BacktestEngine`,
   the PEAD composite with the candidate added must beat the plain composite on total return. The test is what the
   candidate adds, so a base strategy that is unprofitable over the period does not fail every candidate.
6. **Correlation and incrementality:** max \|ρ\| with SUE, EAR and the composite < 0.7, and a Fama–MacBeth t ≥ 2 next
   to the composite.
7. **Deflated Sharpe ≥ 0.95** on the candidate's excess daily returns (augmented minus base backtest at 1× costs),
   deflated by **every** scored candidate plus every AI-Lab hypothesis trial.
8. **Multiple testing:** four checks, all required:
   - Benjamini–Hochberg (q = 10 %) across every scored candidate
   - a block-bootstrap 95 % CI of the OOS IC that excludes 0
   - a within-month permutation test with p < 0.05
   - **null calibration:** the candidate must beat the best formula from each of at least 3 null searches
9. **Holdout:** unlocked only when 1–8 pass. It runs **once**, must be authorised by a named person, and checks the
   final two years with the direction fixed in advance.

Every attempt is stored in `validation_results` and the hash-chained experiment ledger. Failures show the exact
reason for each stage.

**Bulk validation:** the Validation centre's "Bulk validation: top N by OOS t" panel (or `sade-validate --top N`)
runs stages 1–8 on the best N candidates one by one, then shows each result and a count of failures by stage.
- Candidates that already have a validation attempt are skipped by default.
- Near-duplicates are skipped by default: a candidate whose signal has |Spearman ρ| > 0.9 with one already in the
  batch is left out, so the N slots cover N different signals.
- An error on one candidate is recorded and the batch carries on.
- It never runs the holdout. Expect about 30 seconds per candidate on the demo data.
- Every scored candidate already counts as a trial, so validating more of them doesn't loosen the corrections.

**Deleting a run:** Discovery history → "Delete a run" permanently removes one run's candidates and everything
recorded about them (trees, evaluations, lineage, archive entries, validation results). It needs your name and a
confirmation tick.
- **Deleted runs stop counting as trials.** Their candidates leave the trial count, the Benjamini–Hochberg family
  and the Deflated Sharpe, so later validation gets easier. This is deliberate, so that deleting large batches of
  near-identical formulas stops inflating the search size. Delete runs because they are redundant or obsolete, not
  because their results disappointed: deleting failed searches until something passes is p-hacking.
- An audit record of each deleted run (who, why, how many scored candidates, their t-statistics) is kept in
  `deleted_discovery_runs`, and the Validation centre shows how many trials were dropped. Null-search results are
  kept.
- Refused for active runs, and for runs where a candidate has used the one-shot holdout or reached paper trading
  (retire those instead). Otherwise the same formula could be rediscovered and tested on the holdout again.
- The experiment ledger is append-only and is not changed; the deletion is logged in `discovery_events`.

**Null experiments** run the same engine on data with the signal destroyed:
- label permutation within month
- label shuffle within quarter
- circular shift of labels
- randomised inputs
- a synthetic dataset with no relationship

There is also a positive control: a synthetic dataset with a planted relationship. The Validation centre compares
the best formula each null search found with the best from real searches. **If real searches do not beat null
searches, nothing has been discovered.** Each null construction's limitations are listed beside it.

### Launching discovery runs

From the UI (**Configure & launch**):
1. Pick a mode:
   - **Exploratory:** broad and novelty-heavy.
   - **Evolutionary:** balanced, seeded from the archive.
   - **Validation:** no generation; it sends you to the Validation centre.
2. Adjust any setting, or keep the defaults.
3. Click **Estimate cost**, then **Launch**.

The run continues in a background process. **Live evolution** shows fitness, novelty and complexity distributions,
diversity, mutation and crossover statistics, and the best candidates, with **Pause / Resume / Terminate**.

**Validation-guided elitism (optional, off by default).** Tick it under **Configure & launch**, or pass
`--validation-selection` to `discover`. Every active generation it:
1. takes the top N candidates by OOS t (the "semi-elites", default 10);
2. runs validation stages 1–8 on each, using discovery data only (the holdout is never touched);
3. scores each by the number of required stages passed, with the walk-forward OOS t as a tie-break;
4. carries the best K (default 3) forward as that generation's elites, instead of the best OOS t.

Settings: N, K, how often it runs ("every N generations"), permutations per validation (default 100) and whether to
include the backtest stages. A candidate that stays among the semi-elites is validated only once. Without backtests
each validation takes about a second on the demo data; with backtests about 28 seconds. **Estimate cost** includes
the validation time.

Two cautions:
- Candidates from such a run were partly *selected* on stages 1–8, so passing them later is weaker evidence. Their
  formal validation shows an extra, non-required `selection_bias` line saying so. The one-shot holdout is the
  unbiased test for them.
- For a fair comparison, run null searches with the same setting (a checkbox beside **Launch null experiment**, or
  `discover-null --validation-selection`).

From the CLI:

```bash
python run.py discover --demo --sade-mode exploratory --pop 150 --gens 6 --seed 1
```
```bash
python run.py discover --sade-mode evolutionary --pop 120 --gens 15 --workers 3
```
```bash
python run.py discover-null --demo --null-kind label_permutation --runs 3 --pop 60 --gens 4
```
```bash
python run.py discover --demo --pop 120 --gens 15 --validation-selection --vs-n 10 --vs-keep 3
```
```bash
python run.py sade-estimate --demo --pop 200 --gens 20
```
```bash
python run.py sade-validate --demo --candidate <candidate_id> --actor "Jane Doe"
```
```bash
python run.py sade-validate --demo --top 10 --actor "Jane Doe"
```
```bash
python run.py sade-holdout --demo --candidate <candidate_id> --actor "Jane Doe"
```
```bash
python run.py sade-benchmark --seed 3 --pop 80 --gens 10
```

On the demo database (17,503 events), one candidate takes about 15 ms. A 100 × 8 evolutionary run took 16 s.
The discovery dataset is built once per data version (about 15 s) and cached under `data/cache/sade/`. Worker processes
(`--workers`) return identical results; they only pay off when per-candidate cost is high, for example on large real
datasets.

### Interpreting results

- **OOS t (predictive)** is selection-biased: thousands of formulas were screened on the same months. Treat it as a
  ranking device, not as significance. The *Scored (trials)* counter is the search size that every correction uses.
- **Novel ≠ good.** Archived candidates are kept *because* they behave differently.
- **Compare with the nulls.** If the best real OOS t is within the range of the null searches' best, the search has
  found luck.
- **Prefer the parsimony pick.** A 20-node formula that beats a 3-node one by 0.2 t is probably fitting noise.
- **Explanation report:** each candidate in the Validation centre has a factual report covering:
  - formula and variables
  - the relationship and the periods where it holds
  - relation to existing signals, and novelty
  - statistical limitations

  It assumes **no** economic rationale. With `ANTHROPIC_API_KEY` set, Claude can add an interpretation, which is
  labelled SPECULATIVE. The LLM cannot change validation results or statuses.

### What happened when we ran it

These figures come from the build session.
- **Synthetic benchmark** (`sade-benchmark`, seed 3, 80 × 10):
  - With a planted SUE × RelVolume relationship, the top-10 candidates included a formula with rank correlation
    **0.92** to the hidden signal. The best candidate's OOS t was 6.84, against 6.78 for the true formula: a little
    extra fitting, which is why the simplicity objective and parsimony pick exist.
  - On the matching no-signal dataset the best OOS t was 2.60, and **0 of the top 5 passed** the statistical stages.
- **Demo database:** the best real-search OOS t was 3.04, while three label-permutation null searches reached 2.98,
  2.80 and 3.20. **The engine correctly finds nothing beyond search luck in the demo data**, whose only real effect
  is the injected PEAD drift that SUE and EAR already capture. The top candidate failed validation on cost stress,
  the Deflated Sharpe and multiple testing.

### Limitations

- The observation unit is the earnings event. Time-series operators move in events (about quarters), and daily
  windows enter only through windowed variables such as `ret_20d` and `vol_60d`.
- Inner walk-forward OOS months are reused across the whole search. Only the validation stages and the holdout
  correct for this.
- Fama–MacBeth and IC t-statistics use an overlap adjustment rather than full Newey–West.
- BH assumes independence or positive dependence; the stricter BY threshold is also reported.
- Null calibration with R null searches can show at most p ≈ 1/(R+1).
- A two-year holdout is short: a failed holdout is informative, but a passed one is weak evidence.
- Real-data results inherit Yahoo's survivorship bias.
- Statuses `paper_trading` and `approved_for_live_consideration` are registry records. Wiring an approved formula into
  the paper account is a deliberate manual step.

---

## Automation and scheduling

```bash
python run.py daily
```

The steps are `sec → fmp → prices → features → events → validate → signals → universe → paper`. The `fmp` step
is skipped unless an FMP key is set. Each step is logged to
`pipeline_runs`, and a failing step does not abort the independent steps after it. New filings are detected from
EDGAR's daily form index, so only companies with new 8-K, 10-Q or 10-K filings are re-downloaded. A lock file stops
overlapping runs. Re-runs and missed days are safe.

Install a weekday 18:30 local job with launchd (it runs after wake if the Mac was asleep):

```bash
scripts/install_schedule.sh
```

Or print a crontab line instead:

```bash
scripts/install_schedule.sh --cron
```

Logs go to `logs/daily_pipeline.log`, `logs/pead.jsonl` (structured JSON) and the `system_logs` table, all visible on
Settings & Data → Logs. `.github/workflows/tests.yml` runs the test suite in CI. The data pipeline itself stays local
because the database lives on your Mac.

---

## The dashboard, page by page

| Page | Contents |
|---|---|
| **Overview** | Equity, daily P&L, total return, drawdown, Sharpe, positions, cash, exposure, IWM comparison, system health (account, risk, data checks, last updates, pipeline steps), equity and drawdown charts, recent fills and risk events |
| **Market & Earnings** | Recent and new-qualifying announcements; projected upcoming earnings; composite rankings for the current window; the investable universe; an **event inspector** (full point-in-time timeline, SUE arithmetic, every reported EPS version, SEC source link); SUE, EAR and composite distributions. Filters for ticker, sector, market cap and lookback |
| **Portfolio** | Current positions (target vs actual weight, entry and current price, unrealised P&L, holding period, expected exit), sector exposure, pending orders, the **model target portfolio** under today's signals, and a position inspector (original signal JSON, source event, price chart) |
| **Paper Trading** | Controls, KPIs, equity vs IWM, daily P&L, positions, pending orders, simulated fills, trade history, reconciliation |
| **Risk Management** | Kill-switch and explanation, limit-utilisation table, drawdown vs triggers, volatility and exposure, sector exposure, risk-event history |
| **Strategy Research** | Parameters, backtests, results, comparisons, variants, cost stress, sensitivity, walk-forward, acceptance |
| **AI Research Lab** | Status counts, registry, review and test (edit, validate, holdout, lifecycle, LLM critique), new hypotheses (manual or LLM), experiment ledger, correlation, retired |
| **Stochastic Discovery** | Dashboard, configure & launch (cost estimate), live evolution monitor (pause/resume/terminate), candidate explorer (filter by run, search by id or formula, sort by OOS t either way, newest, novelty or simplicity, adjustable list size; formula, expression tree, objectives, IC by year/horizon/size/regime, lineage, comparison, human lifecycle actions), novelty archive map + MAP-Elites grid, validation centre (same run / search / sort / list-size picker, bulk validation by run, stages, holdout, correlation matrix, explanation report, null experiments), discovery history (lineage graph, survival), variable and operator registries |
| **Settings & Data** | Credentials, data-source settings, collection and refresh controls (real and demo), schedule, integrity checks, table counts, pipeline and system logs, known limitations |

Use the sidebar **Data source** toggle to switch between DEMO and REAL. They use separate database files, so demo data
can never contaminate real data. The theme is dark by default; Streamlit's ⋮ → Settings menu switches to light, and
the charts switch palettes with it.

---

## Strategy methodology

### Universe

US-listed common stocks filing 10-Qs: ADRs and foreign private issuers, SPACs (SIC 6770) and funds/ETFs/trusts are
excluded. Market cap must be $50M–$2B (point-in-time), raw price ≥ $3, and 20-day average dollar volume ≥ $500k. All
filters are evaluated at the close when the signal becomes observable.

### SUE

Standardised unexpected earnings, using a seasonal random walk with drift:

```
E[EPS_q] = EPS_{q−4} + mean(ΔEPS_{q−8..q−1}),      ΔEPS_j = EPS_j − EPS_{j−4}
SUE_q    = (EPS_q − E[EPS_q]) / σ(ΔEPS_{q−8..q−1})
```

- The history is the EPS **as known strictly before the announcement**. A sweep over XBRL versions ordered by filing
  time means later restatements are invisible.
- At least 6 of the last 8 YoY changes are required (configurable).
- σ is floored at $0.01 to avoid division by zero, and the floor is flagged.
- SUE is winsorised at the trailing window's 1st and 99th percentiles. The raw value is kept for audit.
- Diluted EPS is used unless its coverage is under 70% of basic EPS.

### EAR

Earnings announcement return:

```
EAR = Σ_{d=−1}^{+1} (r_i,d − r_IWM,d)
```

Returns are total returns. Day0 is the first session on or after the local (New York) announcement date, so an
after-close release on day T has its reaction day T+1 inside the window. EAR is observable only at the close of
day0+1.

### Composite

For each observable date D, the window is every qualifying announcement observable in (D − 90 days, D]. SUE and EAR
are winsorised and z-scored against that window:

```
Score = 0.5·z(SUE) + 0.5·z(EAR)
```

The percentile rank is taken against the window's composites, and an event is bought if rank ≥ 0.90. SUE-only and
EAR-only modes use one z-score. `standardize(..., extra={col: weight})` adds research features to the composite (the
hook for multi-signal and IC-weighted composites).

### Entry and exit

| Situation | Entry |
|---|---|
| Composite or EAR modes | open of day0+2 (decided after the close of day0+1) |
| SUE-only | open after the first close at or after `available_time` |
| SUE-only, pre-market release (optional) | same-day open |

Exit is at the close of whichever comes first:

1. 60 sessions after entry.
2. The session before the *projected* next announcement (last year's same-quarter date + 364 days).
3. A portfolio risk action.

If a new announcement is observed earlier than projected, the position is sold at the next open. An optional
stop-loss exists only as an experimental variant. The strategy is long-only, and positions are not rebalanced between
entry and exit.

### Execution and costs

Entries are market-on-open and scheduled exits market-on-close. Cost in basis points:

```
cost_bps = ½·Spread_CS + k·σ_daily·√(Q/ADV20)   (× multiplier)  + commission
```

Spread_CS is the 20-day Corwin–Schultz estimate. When it cannot be estimated, the explicit assumed spread is used and
flagged.

### Sizing

```
w_i = min(4%, (σ_ref/σ_i) / target_holdings) × risk multiplier
```

σ_i is the stock's 60-day volatility and σ_ref is the median 60-day volatility of qualifying announcements in the
trailing window. Each order is capped at 5% of ADV20, sector exposure at 25%, holdings at 40, and there is no
leverage. With fewer than about 15 qualifying names, the remainder stays in cash.

---

## Point-in-time integrity

Every observation carries `event_time` and `available_time`:

| Data | `available_time` |
|---|---|
| Earnings events | EDGAR acceptance timestamp (UTC), with the local New York time preserved |
| XBRL facts | acceptance time of the filing they came from |
| Share counts | the day after filing |
| Prices | the close of their date |

Enforcement:

- *Calendar rules* in `core/calendar.py`: BMO, DURING, AMC or non-session timing (DST-aware) and the derived
  observable and entry sessions.
- *Strategy guard:* `PEADStrategy.decide` only considers signals with `observable_date ≤ today's close` and raises if
  a candidate's entry date is beyond the next session.
- *Database checks:* announcement before period end, announcement after its source report, entry session opening
  before availability, signal observable before availability.
- *Tests:*
  - restatements injected with a 2099 filing date must not change any SUE;
  - standardisation on truncated data must equal standardisation on full data;
  - extending a backtest's end date must not change any earlier equity value;
  - EAR is recomputed by hand;
  - entry opens are later than availability for every signal.

---

## Data limitations

Full list: [docs/LIMITATIONS.md](docs/LIMITATIONS.md), also shown in the app. The most important ones:

- **Survivorship bias.** Yahoo only covers currently listed tickers, so historical results are optimistic. Forward
  universe snapshots fix this going forward.
- **History.** Small-cap XBRL starts around 2011, so usable SUE starts around 2013–2014. The 2005 research target is
  not reachable with free data.
- **EPS for 8-K-dated events** comes from the first-filed 10-Q/10-K (flagged). **Q4 EPS** is derived as FY − 9M.
- **No institutional ownership or short interest.** These are not fabricated. **Analyst consensus** is available only
  through the optional FMP integration, and its history is vendor-reconstructed.
- **Security type and sector** are current, not point-in-time. Sectors are SIC-derived.
- **Spreads** are estimates. **Next-earnings dates** are projected.

---

## Testing

```bash
python run.py test
```

123 tests, no network, about 3 minutes. They cover:

- SUE arithmetic, history requirements, the zero-dispersion floor, and exclusion of the current quarter.
- XBRL quarterisation (derived Q4, and no use of YTD values filed later).
- Point-in-time restatements and 52/53-week quarters.
- 8-K matching, including a late 8-K belonging to the prior quarter.
- DST-aware timing and AMC, BMO and weekend entry rules.
- NYSE holidays, the cost formula, the explicit spread assumption, and cost multipliers.
- Inverse-volatility sizing with position, ADV, sector, count and cash limits.
- Drawdown triggers with hysteresis, the Sharpe pause, the reconciliation halt, and the drawdown metric.
- Partial-intraday-bar removal.
- EAR recomputation, look-ahead (entry after availability; entry after the EAR window), restatement injection,
  standardisation leakage, and backtest causality.
- Accounting identities, cost-stress monotonicity, and idempotent upserts and event rebuilds.
- Paper idempotency, reconciliation, paper == backtest, and a mismatch halting paper trading.
- Walk-forward separation, ledger tamper detection, the human-approval gate, and refusal of unavailable features.
- Every dashboard page rendering.
- FMP: parsers against documented payloads, a mocked HTTP client (error messages, call budget, key never leaked),
  resumable budgeted enrichment, calendar-snapshot point-in-time rules (including a future-snapshot injection),
  the vendor-date override, the market-cap fallback, and the source registry.
- Stochastic discovery (`tests/test_sade.py`, 44 tests):
  - Genetic programming: typed generation, reproducibility, every mutation operator, crossover limits, parser
    round-trips that reject code, simplification, and structural plus behavioural duplicate detection.
  - Selection and novelty: NSGA-II sorting and crowding, novelty slots, kNN novelty, archive and MAP-Elites
    displacement.
  - Metrics: IC against scipy, walk-forward purging and embargo, and direction-free fingerprints.
  - Point-in-time integrity:
    - time-series and cross-sectional operators are point-in-time
    - variables are unchanged when future prices are altered
    - no label columns are visible to the grammar
    - the holdout is never touched (enforced with an exception trap), and holdout labels cannot change discovery
  - Statistics: BH and BY, DSR penalising trials, and null constructions preserving marginals.
  - Benchmark: the synthetic benchmark recovers the planted relationship, and a null search produces no validated
    discovery.
  - Database: persistence, exact reconstruction, cross-run duplicate reuse, and an intact ledger hash chain.
  - Workflow: validation, and the one-shot, human-authorised holdout.
  - Bulk validation: top-N order, skipping validated candidates and near-duplicates, and a batch that
    continues past an error.
  - Validation-guided elitism: off by default, validated elites carried forward, no re-validation of survivors,
    and the `selection_bias` flag on formal validation.
  - Run deletion: guards (holdout used, active run, named person), no orphaned rows, and the deleted run's trials
    dropping out of the count.
  - Lifecycle: the human-approval gate.
  - UI: the page renders with live runs.

The fixture is a deterministic 70-company synthetic database built through the real ingestion code.

---

## Command reference

| Command | Purpose |
|---|---|
| `python run.py` | launch the dashboard (builds the demo database on first launch) |
| `python run.py demo [--companies N]` | rebuild the synthetic demo database |
| `python run.py init` | create or migrate the real database |
| `python run.py collect [--max-companies N]` | initial SEC + Yahoo collection |
| `python run.py daily [--demo] [--steps a,b]` | daily pipeline |
| `python run.py backtest [--demo] [--start] [--end] [--mode]` | CLI backtest (saved to the database) |
| `python run.py walkforward [--demo]` | walk-forward validation |
| `python run.py paper [--demo] [--create \| --reset] [--start-date]` | create, reset or run the paper account |
| `python run.py check [--demo]` | data-integrity checks |
| `python run.py discover [--demo] [--sade-mode exploratory\|evolutionary] [--pop] [--gens] [--seed] [--workers] [--max-minutes]` | stochastic discovery run |
| `python run.py discover ... --validation-selection [--vs-n 10] [--vs-keep 3] [--vs-every 1] [--vs-backtests]` | with validation-guided elitism (also accepted by `discover-null`) |
| `python run.py discover-null [--demo] --null-kind K [--runs N]` | null experiments (label_permutation, block_shuffle, circular_shift, random_inputs, synthetic_null, synthetic_planted) |
| `python run.py sade-estimate [--demo] [--pop] [--gens]` | cost estimate before a run |
| `python run.py sade-validate [--demo] --candidate ID --actor NAME` | validation stages 1–8 |
| `python run.py sade-validate [--demo] --top N [--run-id RUN] [--include-validated] [--max-corr 0.9] --actor NAME` | stages 1–8 on the top N by OOS t, one by one (holdout not run) |
| `python run.py sade-holdout [--demo] --candidate ID --actor NAME` | one-shot holdout (after stages 1–8 pass) |
| `python run.py sade-benchmark [--seed] [--pop] [--gens]` | synthetic recovery / false-discovery benchmark |
| `python run.py test` | test suite |

---

## Project layout

```
run.py                     CLI entry point
config/settings.py         StrategyConfig + AppSettings (.env, app_settings.json)
collectors/                SEC client (rate limit, retries, raw cache), SEC parsers, Yahoo prices, benchmarks,
                           FMP client + collector (CapEdge's vendor), data-source registry (sources.py)
core/                      database+migrations, calendar/timing, earnings (XBRL → quarters → events, SUE),
                           features (DuckDB SQL), signals, universe, market panel, portfolio sizing, risk,
                           simulation (shared strategy + execution + accounting), validation checks, logging
backtesting/               engine, costs, execution notes, metrics, validation (walk-forward, DSR, stress, acceptance)
paper_trading/             engine (persistent account), orders, reconciliation, simulator / broker interface
ai_research/               hypotheses + lifecycle, feature library, validation pipeline, ledger, LLM generator, text
stochastic_discovery/      S-ADE: expressions/ (operators, trees, grammar, parser, evaluator, simplifier),
                           engine/ (evolution loop, variation, selection, parallel), evaluation/ (metrics,
                           candidate evaluator), novelty/ (fingerprint kNN, archive + MAP-Elites), fitness/
                           (NSGA-II), validation/ (stats, pipeline, null experiments), integration/ (PIT dataset,
                           variable registry, backtest + LLM adapters, synthetic benchmark), registry/ (store,
                           lifecycle), runner.py, benchmark.py
pipeline/                  shared ingestion, initial collection, daily job
demo/synthetic.py          deterministic synthetic market + SEC-shaped payloads
app/                       Streamlit app: main.py, pages/, components/
tests/                     unit + integration + UI tests
scripts/                   launchd/cron installer, daily wrapper
docs/LIMITATIONS.md        data limitations (also shown in-app)
data/                      database/, raw/, processed/  (git-ignored contents)
tchreadme.txt              technical deep-dive
```

`tchreadme.txt` explains every module, table, data flow and design decision in detail.

---

## Incomplete features and recommended next steps

What the MVP deliberately leaves for later:

1. **Survivorship-free history.** Add a paid or academic source with delisted securities (CRSP, Norgate, Sharadar),
   or reconstruct delistings from EDGAR (Form 25, 15-12B) plus archived prices.
2. **Announcement timestamps.** Parse press-release wire times, or ingest a vendor earnings calendar with BMO/AMC
   flags. Use scheduled dates for the pre-earnings exit instead of projections.
3. **Point-in-time consensus history.** FMP consensus is integrated, but historical values are vendor-reconstructed.
   Daily snapshots collected from now on will become a true point-in-time estimate history.
4. **13F institutional ownership** parsing (enables the SUE × IO hypothesis) and **short interest** (FINRA
   bi-monthly files).
5. **Statistics:** Newey–West or HAC errors in Fama–MacBeth, combinatorial purged CV (CPCV), bootstrap confidence
   intervals for Sharpe, and IC-weighted composites with quarterly re-estimation (the `extra` hook is ready).
6. **Execution:** intraday or VWAP fills, partial fills, borrow-aware shorting for a long/short variant, and broker
   adapters (Alpaca/IBKR) behind the `BrokerAdapter` protocol in `paper_trading/simulator.py`, reconciled against the
   same ledger.
7. **Performance:** walk-forward runs about 60 backtests serially. Parallelise folds with `concurrent.futures` and
   cache market panels.
8. **Richer text features:** the full Loughran–McDonald dictionary, guidance extraction with an LLM (point-in-time by
   construction because text is fetched at 8-K time).
9. **Alerts:** email or push notifications on risk-status changes and pipeline failures.
10. **Sector data:** GICS-like classification from a vendor instead of SIC.
11. **Stochastic discovery:**
    - Daily-frequency evaluation, so rolling operators can run on daily series and not only on event sequences.
    - Combinatorial purged CV for the inner selection folds.
    - Newey–West errors on IC series.
    - A Gumbel/extreme-value fit to the null-search maxima, for finer p-values than 1/(R+1).
    - Lexicase or ε-dominance selection.
    - Wiring human-approved formulas into the paper account as an `extra` composite component.
    - A distributed work queue behind `BatchEvaluator` (it already ships JSON work items).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `SEC_USER_AGENT is not configured` | set it in `.env` or on Settings → Credentials (name + email) |
| SEC 403 / 429 | lower requests per second on Settings → Data sources; the client already backs off |
| "Could not open DuckDB … lock" | another process is writing (for example a pipeline run); connections retry for about 30 s. Wait for the run to finish |
| Yahoo "possibly delisted" for a ticker | Yahoo has no data for it; it is counted as a failed download and flagged by the `stale_prices` check |
| Walk-forward is slow | reduce the grid or the training years; it runs about (grid size × years) backtests |
| LightGBM import error on macOS | `brew install libomp` (optional; the MVP does not use LightGBM) |
| `FMP refused … (HTTP 401/402/403)` | invalid key, or the endpoint or symbol is outside your plan; the company is skipped and retried after `fmp_refresh_days` |
| `FMP daily call budget … reached` | expected on the free plan; the next run continues where it stopped |
| Stochastic discovery run shows "Process not alive" | the background process died (for example the machine slept or was rebooted). Click **Mark as failed** on Live evolution and launch a new run; finished generations are kept |
| Every candidate fails "multiple_testing" with "only 0 null searches" | run at least 3 null experiments (Validation centre or `python run.py discover-null --runs 3`) |
| Discovery dataset rebuilds every time | it is cached per data version; any data refresh invalidates it (expected) |
| Wrong data showing | check the sidebar **Data source** toggle (DEMO vs REAL) |
