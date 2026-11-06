"""Execution assumptions (re-exported from the shared simulation core).

Fill model used by BOTH backtests and paper trading:

* Entries are market-on-open (MOO) orders at the session after the signal
  became observable (or a (O+H+L+C)/4 VWAP proxy if ``entry_price_mode =
  'vwap_proxy'``).
* Scheduled exits are market-on-close (MOC) orders; event-driven exits (new
  earnings observed, optional stop-loss) are MOO the next session.
* Each fill pays the cost model in ``backtesting.costs`` (½ Corwin–Schultz
  spread + square-root impact, × cost multiplier).
* Order size is capped at 5% of ADV20 at decision time.
* A security with no bar on the execution session does not fill: buys expire,
  sells are retried next session; positions whose data ends are closed at the
  last available close (``data_ended``).
* No partial fills, no short sales, no leverage.
"""
from core.simulation import Fill, Order, simulate_fill  # noqa: F401
