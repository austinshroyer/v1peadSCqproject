"""Session state: data mode (DEMO vs REAL), database path, cached loaders."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from config.settings import AppSettings, StrategyConfig, default_strategy_config, load_settings
from core.database import connect, get_meta, init_db, query_df


def settings() -> AppSettings:
    if "settings" not in st.session_state:
        st.session_state.settings = load_settings()
    return st.session_state.settings


def real_has_data() -> bool:
    s = settings()
    if not s.db_path.exists():
        return False
    try:
        with connect(s.db_path, read_only=True) as con:
            return con.execute("SELECT COUNT(*) FROM daily_prices").fetchone()[0] > 0
    except Exception:
        return False


def data_mode() -> str:
    if "data_mode" not in st.session_state:
        st.session_state.data_mode = "REAL" if real_has_data() else "DEMO"
    return st.session_state.data_mode


def db_path() -> Path:
    s = settings()
    p = s.demo_db_path if data_mode() == "DEMO" else s.db_path
    if "db_init" not in st.session_state or st.session_state.db_init != str(p):
        init_db(p)
        st.session_state.db_init = str(p)
    return p


def strategy_cfg() -> StrategyConfig:
    key = f"cfg_{data_mode()}"
    if key not in st.session_state:
        st.session_state[key] = default_strategy_config(settings())
    return st.session_state[key]


def set_strategy_cfg(cfg: StrategyConfig) -> None:
    st.session_state[f"cfg_{data_mode()}"] = cfg


def meta(key: str, default=None):
    try:
        with connect(db_path(), read_only=True) as con:
            return get_meta(con, key, default)
    except Exception:
        return default


def data_version() -> str:
    return meta("data_version", "0") or "0"


@st.cache_data(show_spinner=False, ttl=600)
def _cached_query(db: str, sql: str, params: tuple, version: str) -> pd.DataFrame:
    return query_df(Path(db), sql, list(params))


def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Cached read query keyed by data version (invalidated on every data rebuild)."""
    return _cached_query(str(db_path()), sql, params, data_version())


def q_live(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Uncached read (for paper-trading / risk tables that change on every run)."""
    return query_df(db_path(), sql, list(params))


@st.cache_data(show_spinner="Computing PEAD signals…", ttl=3600, max_entries=8)
def _signals(db: str, cfg_json: str, version: str) -> pd.DataFrame:
    from core.signals import build_signals

    return build_signals(Path(db), StrategyConfig.from_dict(json.loads(cfg_json)))


def signals(cfg: StrategyConfig | None = None) -> pd.DataFrame:
    cfg = cfg or strategy_cfg()
    return _signals(str(db_path()), cfg.to_json(), data_version())


def clear_caches() -> None:
    st.cache_data.clear()
