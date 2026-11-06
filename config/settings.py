"""Application and strategy configuration.

Two layers:

* ``AppSettings`` – environment/installation settings (paths, SEC User-Agent,
  API keys, data-collection limits, schedule). Secrets come only from the
  environment / ``.env``; non-secret settings may be persisted to
  ``config/app_settings.json`` from the Settings page.
* ``StrategyConfig`` – every tunable parameter of the PEAD strategy, the
  cost model, sizing and risk overlays. It is a plain dataclass that
  serialises to JSON so that every backtest / experiment records exactly the
  configuration it ran with (and a stable hash of it).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
APP_SETTINGS_PATH = PROJECT_ROOT / "config" / "app_settings.json"

if load_dotenv is not None and ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=False)


# --------------------------------------------------------------------------
# Strategy configuration
# --------------------------------------------------------------------------
@dataclass
class StrategyConfig:
    """All PEAD strategy parameters. Defaults follow the research plan."""

    # --- signal construction -------------------------------------------
    signal_mode: str = "composite"  # composite | sue_only | ear_only
    sue_weight: float = 0.5
    ear_weight: float = 0.5
    standardization_window_days: int = 90  # rolling calendar-day window
    min_window_obs: int = 20  # min qualifying announcements in window to z-score
    winsor_lower: float = 0.01
    winsor_upper: float = 0.99
    entry_percentile: float = 0.90  # top decile
    min_eps_observations: int = 6  # min prior YoY EPS changes used for drift/sigma (window 8)
    sue_lookback_quarters: int = 8
    sue_sigma_floor: float = 0.01  # $/share floor on dispersion to avoid div-by-zero
    ear_benchmark: str = "IWM"

    # --- universe --------------------------------------------------------
    min_market_cap: float = 50e6
    max_market_cap: float = 2e9
    min_price: float = 3.0
    min_adv_dollars: float = 500_000.0
    universe_mode: str = "approximate"  # strict | approximate

    # --- vendor data (Financial Modeling Prep, CapEdge's market-data vendor) ---
    sector_source: str = "auto"  # auto (FMP if present, else SEC SIC) | sec_sic | fmp
    exclude_fmp_flagged_types: bool = True  # also exclude names FMP flags as ETF / ADR / fund
    use_fmp_calendar: bool = True  # forward-calendar snapshots (PIT) for the pre-earnings exit
    mcap_fallback_fmp: bool = True  # approximate mode: FMP historical market cap before later share counts
    use_fmp_announcement_dates: bool = False  # opt-in: earlier vendor date (end of day) overrides EDGAR time

    # --- timing ------------------------------------------------------------
    holding_days: int = 60  # trading days after entry
    exit_before_next_earnings: bool = True
    earnings_exit_buffer_days: int = 1  # sessions before projected next announcement
    max_entry_delay_days: int = 1  # sessions an entry may be late (paper-trading catch-up)
    bmo_same_day_entry: bool = False  # SUE-only: allow open of T for pre-market releases
    entry_price_mode: str = "open"  # open | vwap_proxy  (exits always MOC)
    stop_loss_pct: float | None = None  # experimental variant only (e.g. 0.25)

    # --- sizing --------------------------------------------------------------
    initial_capital: float = 1_000_000.0
    target_holdings: int = 30
    max_holdings: int = 40
    min_holdings_hint: int = 15  # informational: below this the book holds cash
    max_position_weight: float = 0.04
    max_adv_participation: float = 0.05
    max_sector_weight: float = 0.25
    vol_lookback_days: int = 60
    min_position_dollars: float = 1_000.0

    # --- transaction costs ---------------------------------------------------
    impact_k: float = 1.0
    default_spread_bps: float = 60.0  # used ONLY when Corwin-Schultz cannot be estimated
    commission_per_share: float = 0.0
    cost_multiplier: float = 1.0

    # --- risk overlays -------------------------------------------------------
    dd_reduce_threshold: float = 0.12
    dd_reduce_factor: float = 0.5
    dd_stop_threshold: float = 0.20
    dd_recovery_buffer: float = 0.02  # hysteresis: a trigger clears only once DD < threshold − buffer
    sharpe_pause_lookback_days: int = 126
    enable_risk_overlays: bool = True

    # --- metrics ------------------------------------------------------------
    risk_free_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    def config_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]

    def signal_hash(self) -> str:
        """Hash of only the parameters that affect signal values (not sizing)."""
        keys = [
            "signal_mode", "sue_weight", "ear_weight", "standardization_window_days",
            "min_window_obs", "winsor_lower", "winsor_upper", "min_eps_observations",
            "sue_lookback_quarters", "sue_sigma_floor", "ear_benchmark", "min_market_cap",
            "max_market_cap", "min_price", "min_adv_dollars", "universe_mode", "sector_source",
            "exclude_fmp_flagged_types", "use_fmp_calendar", "mcap_fallback_fmp", "use_fmp_announcement_dates",
        ]
        d = {k: getattr(self, k) for k in keys}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "StrategyConfig":
        d = d or {}
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def replace(self, **kw: Any) -> "StrategyConfig":
        d = self.to_dict()
        d.update(kw)
        return StrategyConfig.from_dict(d)

    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.signal_mode not in ("composite", "sue_only", "ear_only"):
            errs.append("signal_mode must be composite, sue_only or ear_only")
        if not 0 < self.entry_percentile < 1:
            errs.append("entry_percentile must be in (0, 1)")
        if self.min_market_cap >= self.max_market_cap:
            errs.append("min_market_cap must be < max_market_cap")
        if self.sector_source not in ("auto", "sec_sic", "fmp"):
            errs.append("sector_source must be auto, sec_sic or fmp")
        if self.universe_mode not in ("strict", "approximate"):
            errs.append("universe_mode must be strict or approximate")
        if self.max_holdings < 1 or self.target_holdings < 1:
            errs.append("holdings targets must be positive")
        if not 0 < self.max_position_weight <= 1:
            errs.append("max_position_weight must be in (0, 1]")
        if self.signal_mode == "composite" and (self.sue_weight + self.ear_weight) <= 0:
            errs.append("composite weights must sum to a positive number")
        return errs


# --------------------------------------------------------------------------
# Application settings
# --------------------------------------------------------------------------
@dataclass
class AppSettings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("PEAD_DATA_DIR", PROJECT_ROOT / "data")))
    db_path: Path | None = None
    demo_db_path: Path | None = None
    sec_user_agent: str = field(default_factory=lambda: os.getenv("SEC_USER_AGENT", "").strip())
    anthropic_api_key_set: bool = field(default_factory=lambda: bool(os.getenv("ANTHROPIC_API_KEY")))
    fmp_api_key_set: bool = field(default_factory=lambda: bool(os.getenv("FMP_API_KEY")))
    llm_model: str = field(default_factory=lambda: os.getenv("PEAD_LLM_MODEL", "claude-opus-5-5"))
    log_level: str = field(default_factory=lambda: os.getenv("PEAD_LOG_LEVEL", "INFO"))

    # data collection (non-secret, persisted to app_settings.json)
    benchmark: str = "IWM"
    extra_benchmarks: list[str] = field(default_factory=lambda: ["SPY"])
    price_history_start: str = "2005-01-01"
    max_companies: int = 400
    candidate_mcap_buffer: float = 0.5  # screen [min*(1-b), max*(1+b)] to allow drift
    seed_tickers: list[str] = field(default_factory=list)
    sec_requests_per_second: float = 8.0
    companyfacts_refresh_days: int = 7
    fetch_press_release_text: bool = False
    fmp_enabled: bool = True  # used only when FMP_API_KEY is set
    fmp_daily_call_budget: int = 240  # free plan = 250/day; raise for paid plans
    fmp_calls_per_minute: int = 250
    fmp_refresh_days: int = 7
    fmp_fetch_delisted: bool = True
    price_source: str = "yahoo"  # yahoo | fmp
    schedule_time_local: str = "18:30"  # after US close; used by scripts/install_schedule.sh
    paper_account_id: str = "default"
    initial_capital: float = 1_000_000.0
    default_spread_bps: float = 60.0
    impact_k: float = 1.0

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        if self.db_path is None:
            self.db_path = Path(os.getenv("PEAD_DB_PATH", self.data_dir / "database" / "pead.duckdb"))
        if self.demo_db_path is None:
            self.demo_db_path = Path(os.getenv("PEAD_DEMO_DB_PATH", self.data_dir / "database" / "demo.duckdb"))
        self.db_path = Path(self.db_path)
        self.demo_db_path = Path(self.demo_db_path)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def log_dir(self) -> Path:
        return PROJECT_ROOT / "logs"

    def fmp_active(self) -> bool:
        return bool(self.fmp_enabled and os.getenv("FMP_API_KEY"))

    def sec_user_agent_valid(self) -> bool:
        ua = self.sec_user_agent
        return bool(ua) and "@" in ua and "example.com" not in ua.lower()

    PERSISTED_KEYS = (
        "benchmark", "extra_benchmarks", "price_history_start", "max_companies",
        "candidate_mcap_buffer", "seed_tickers", "sec_requests_per_second",
        "companyfacts_refresh_days", "fetch_press_release_text", "schedule_time_local",
        "paper_account_id", "initial_capital", "default_spread_bps", "impact_k", "fmp_enabled",
        "fmp_daily_call_budget", "fmp_calls_per_minute", "fmp_refresh_days", "fmp_fetch_delisted", "price_source",
    )

    def persisted_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.PERSISTED_KEYS}

    def save(self, path: Path = APP_SETTINGS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.persisted_dict(), indent=2, default=str))


def load_settings(path: Path = APP_SETTINGS_PATH) -> AppSettings:
    s = AppSettings()
    if path.exists():
        try:
            data = json.loads(path.read_text())
            for k in AppSettings.PERSISTED_KEYS:
                if k in data:
                    setattr(s, k, data[k])
        except Exception:  # corrupt settings file → defaults, never crash
            pass
    return s


def default_strategy_config(settings: AppSettings | None = None) -> StrategyConfig:
    s = settings or load_settings()
    return StrategyConfig(
        initial_capital=float(s.initial_capital),
        default_spread_bps=float(s.default_spread_bps),
        impact_k=float(s.impact_k),
        ear_benchmark=s.benchmark,
    )


def update_env_file(key: str, value: str, path: Path = ENV_PATH) -> None:
    """Write/replace a single KEY=value line in the local (gitignored) .env file."""
    lines: list[str] = path.read_text().splitlines() if path.exists() else []
    out, found = [], False
    for line in lines:
        if line.split("=", 1)[0].strip() == key:
            out.append(f"{key}={value}")
            found = True
        else:
            out.append(line)
    if not found:
        out.append(f"{key}={value}")
    path.write_text("\n".join(out) + "\n")
    os.environ[key] = value
