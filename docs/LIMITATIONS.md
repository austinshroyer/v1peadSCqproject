### Data limitations and known issues

**Survivorship bias (historical backtests).** Yahoo Finance only serves *currently listed* tickers. Small caps that were
acquired, went bankrupt or delisted before you started collecting are missing entirely, so historical backtests on
real data are biased upward. Every real-data backtest is labelled with this caveat. From the day you start the daily
pipeline, `universe_snapshots` records the universe each day, so *forward* data is survivorship-free.

**History depth.** Smaller reporting companies were phased into XBRL in fiscal periods after June 2011. SUE needs 6–8
prior year-over-year EPS changes, so the first usable SUE signals for most small caps appear around 2013–2014. The
research target of "2005 onward" is not achievable with free XBRL data; prices are downloaded from 2005 regardless.

**Announcement timestamps.** `available_time` is the EDGAR acceptance time of the 8-K Item 2.02 (or the 10-Q/10-K if no
earnings 8-K exists). Press releases often cross the newswire minutes earlier, so our timestamp is *conservative*
(never early). Companies that announce only by press release without an 8-K are dated by their periodic report.

**EPS source.** Press releases are not XBRL-tagged, so the EPS attached to an 8-K-dated event is the *first-filed*
10-Q/10-K value for that quarter (usually filed days to weeks later). This assumes the announced EPS equals the
first-filed EPS (true in the vast majority of cases). Flagged `eps_from_periodic_report`.

**Q4 EPS** is usually only reported as a fiscal-year figure; Q4 is derived as FY − 9M YTD (flagged
`eps_derived_from_ytd`). EPS is not strictly additive when share counts change, so derived Q4 EPS is approximate.

**Analyst estimates.** SUE uses a seasonal random walk with drift (time-series expectation). Consensus estimates are
available only through the optional Financial Modeling Prep integration (CapEdge's data vendor). Their *history* is
vendor-reconstructed and cannot be verified point-in-time, so consensus surprise is a research feature, not part of the
base strategy. Forward calendar snapshots are point-in-time from the day they are stored.

**CapEdge** has no public API; its filings data is SEC EDGAR (integrated directly) and its market data is FMP
(integrated through your own key). FMP's free plan has limited coverage, ~5 years of history and 250 calls/day.

**Market cap.** Computed point-in-time from cover-page shares outstanding (dei) × split-unadjusted price, adjusted for
splits between the share-count date and the decision date. Events with no prior share count use the earliest
later-reported count in *approximate* universe mode (flagged), or are excluded in *strict* mode.

**Security type** (ADR / SPAC / fund) comes from *current* SEC metadata (SIC code, filer forms), not point-in-time.

**Sectors** are derived from SEC SIC codes (approximate, not GICS), or from FMP profiles when available
(`sector_source = auto`). Both are current classifications, not point-in-time.

**Spreads** are Corwin–Schultz high/low estimates (no free quote data). Missing estimates use the explicit
`default_spread_bps` assumption and fills are tagged `spread_source = assumed`.

**Next-earnings dates** for the pre-announcement exit are *projected* from each company's own announcement one year
earlier (+364 days); no external earnings calendar is used. If an announcement arrives earlier than projected, the
position is exited at the next open after it is observed (`new_earnings_observed`).

**Dividends** are captured through Yahoo's adjusted close (total-return marking); share counts in paper trading are
indicative.

**Vendor data quality.** Yahoo prices occasionally contain errors; `extreme_returns` and other integrity checks flag
them but do not alter data.

**Statistical approximations.** Fama–MacBeth t-statistics in hypothesis validation are not Newey–West adjusted (an
overlap-adjusted t is used); the Deflated Sharpe Ratio falls back to the estimator variance when fewer than two
recorded trials exist; walk-forward parameter selection uses a small grid.

**Paper trading** is an internal simulator. Fills are modelled at the open/close with the cost model; there is no
broker, no partial fills, no short selling, no intraday execution.

**Demo mode** uses synthetic data with an *injected* post-earnings drift. It demonstrates the machinery; its
performance numbers mean nothing about real markets.

**Stochastic discovery (S-ADE).**
- Every formula it reports was selected from many tried on the same discovery period, so its in-sample and inner
  out-of-sample statistics are biased upward. Only the validation centre adjusts for this, using:
  - Benjamini–Hochberg across every scored candidate
  - a Deflated Sharpe over all trials
  - null-search calibration
  - the one-shot two-year holdout
- With R null searches, the null-calibration p-value cannot fall below about 1/(R+1).
- IC t-statistics use an overlap adjustment, not a full Newey–West correction.
- Time-series operators move in earnings events (about quarters); daily windows enter only as windowed variables.
- An "approved" status is a registry record. Formulas are not wired into paper trading automatically.
