"""Processed per-day price features, computed inside DuckDB with window functions.

All windows are *trailing* (ROWS BETWEEN n PRECEDING AND CURRENT ROW), so a
feature dated t only uses data up to and including the close of t.

Columns
-------
raw_close      split-UNadjusted close = close × exp(split_cum_log)
split_cum_log  Σ ln(split ratio) for splits with ex-date AFTER t
adj_factor     adj_close / close (dividend adjustment, used to convert
               execution prices into total-return units)
ret            adj_close_t / adj_close_{t−1} − 1
dollar_volume  close × volume (split-invariant)
adv20          20-session mean dollar volume
vol60          60-session stdev of daily returns (min 20 obs)
cs_spread      Corwin–Schultz (2012) two-day high/low spread estimate,
               with the overnight-return adjustment, negatives set to 0
cs_spread20    20-session mean of cs_spread (min 5 obs)
"""
from __future__ import annotations

from pathlib import Path

from core.database import connect
from core.logging_utils import get_logger

log = get_logger(__name__)

FEATURES_SQL = r"""
CREATE OR REPLACE TABLE price_features AS
WITH sp AS (
    SELECT ticker, date, SUM(LN(value)) AS lnr
    FROM corporate_actions WHERE action = 'split' AND value > 0 GROUP BY ticker, date
),
p AS (
    SELECT d.*, COALESCE(sp.lnr, 0.0) AS lnr
    FROM {src} d LEFT JOIN sp USING (ticker, date)
    WHERE d.close > 0
),
p2 AS (
    SELECT *,
      COALESCE(SUM(lnr) OVER (PARTITION BY ticker ORDER BY date ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING), 0.0)
          AS split_cum_log,
      LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date) AS prev_adj,
      LAG(close) OVER (PARTITION BY ticker ORDER BY date) AS prev_close,
      LAG(high) OVER (PARTITION BY ticker ORDER BY date) AS prev_high,
      LAG(low) OVER (PARTITION BY ticker ORDER BY date) AS prev_low
    FROM p
),
cs0 AS (
    SELECT *,
      -- overnight adjustment (Corwin & Schultz 2012, sec. II.C)
      CASE WHEN low > prev_close THEN high - (low - prev_close)
           WHEN high < prev_close THEN high + (prev_close - high) ELSE high END AS h_adj,
      CASE WHEN low > prev_close THEN prev_close
           WHEN high < prev_close THEN prev_close ELSE low END AS l_adj
    FROM p2
),
cs1 AS (
    SELECT *,
      CASE WHEN prev_high > 0 AND prev_low > 0 AND h_adj > 0 AND l_adj > 0 AND prev_high >= prev_low AND h_adj >= l_adj
           THEN POWER(LN(prev_high / prev_low), 2) + POWER(LN(h_adj / l_adj), 2) END AS cs_beta,
      CASE WHEN prev_high > 0 AND prev_low > 0 AND h_adj > 0 AND l_adj > 0
           THEN POWER(LN(GREATEST(prev_high, h_adj) / LEAST(prev_low, l_adj)), 2) END AS cs_gamma
    FROM cs0
),
cs2 AS (
    SELECT *,
      (SQRT(2 * cs_beta) - SQRT(cs_beta)) / (3 - 2 * SQRT(2)) - SQRT(cs_gamma / (3 - 2 * SQRT(2))) AS cs_alpha
    FROM cs1
),
f AS (
    SELECT ticker, date, open, high, low, close, adj_close, volume,
      close * EXP(split_cum_log) AS raw_close,
      split_cum_log,
      CASE WHEN close > 0 THEN adj_close / close END AS adj_factor,
      CASE WHEN prev_adj > 0 THEN adj_close / prev_adj - 1 END AS ret,
      close * volume AS dollar_volume,
      CASE WHEN cs_alpha IS NULL THEN NULL
           ELSE GREATEST(0.0, 2 * (EXP(cs_alpha) - 1) / (1 + EXP(cs_alpha))) END AS cs_spread
    FROM cs2
)
SELECT f.*,
  AVG(dollar_volume) OVER w20 AS adv20,
  CASE WHEN COUNT(ret) OVER w60 >= 20 THEN STDDEV_SAMP(ret) OVER w60 END AS vol60,
  cs_spread AS cs_spread_dup,
  CASE WHEN COUNT(cs_spread) OVER w20 >= 5 THEN AVG(cs_spread) OVER w20 END AS cs_spread20
FROM f
WINDOW w20 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
       w60 AS (PARTITION BY ticker ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW)
"""


def rebuild_price_features(db_path: Path) -> int:
    with connect(db_path) as con:
        con.execute(FEATURES_SQL.format(src="daily_prices"))
        con.execute("ALTER TABLE price_features DROP COLUMN cs_spread_dup")
        n = con.execute("SELECT COUNT(*) FROM price_features").fetchone()[0]
    log.info("price_features rebuilt: %d rows", n)
    return int(n)
