"""UI smoke test: every dashboard page executes without exceptions on demo data."""
from __future__ import annotations

from pathlib import Path

import pytest

PAGES = Path(__file__).resolve().parents[1] / "app" / "pages"


@pytest.mark.parametrize("page", sorted(p.name for p in PAGES.glob("*.py")))
def test_page_renders(page, demo_db, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app.components.state as state
    from config.settings import AppSettings

    s = AppSettings(demo_db_path=demo_db, db_path=demo_db.parent / "real_empty.duckdb")
    at = AppTest.from_file(str(PAGES / page), default_timeout=300)
    at.session_state["data_mode"] = "DEMO"
    at.session_state["settings"] = s
    at.run()
    assert not at.exception, [e.value for e in at.exception]
