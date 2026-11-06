"""SEC EDGAR collector.

Sources (all free, no API key, User-Agent required):

* ``company_tickers_exchange.json`` – current ticker ↔ CIK ↔ exchange map.
* Submissions API ``/submissions/CIK##########.json`` (+ paginated history
  files) – filing index with **acceptanceDateTime** (true UTC timestamps),
  8-K item codes (Item 2.02 = Results of Operations), SIC codes, filer type.
* Company Facts API ``/api/xbrl/companyfacts/CIK##########.json`` – every
  XBRL fact the company has filed, including each restated version, with the
  accession and filing date it came from (enables point-in-time histories).
* Frames API – one value per company for a period (used only for the cheap
  current market-cap screen).
* Daily form index – detects which CIKs filed something new since the last
  run, so daily updates touch only those companies.

All raw payloads are stored gzip-compressed under ``data/raw/sec`` and
registered in ``raw_downloads``. Parsing is done by pure functions so it can
be unit-tested without network access.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from collectors.http import SECClient, utcnow_naive
from core.database import connect, upsert_df
from core.earnings import METRIC_TAGS, quarterize_facts
from core.logging_utils import get_logger
from core.universe import classify_company, sic_to_sector

log = get_logger(__name__)

SEC_BASE = "https://data.sec.gov"
WWW_BASE = "https://www.sec.gov"
LISTED_EXCHANGES = {"Nasdaq", "NYSE", "NYSE American", "NYSE MKT", "NYSE Arca", "CBOE", "BATS"}
PERIODIC_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "10-QT", "10-KT/A"}


def cik10(cik: int | str) -> str:
    return str(int(cik)).zfill(10)


# --------------------------------------------------------------------------
# Pure parsers
# --------------------------------------------------------------------------
def parse_company_tickers_exchange(payload: dict[str, Any]) -> pd.DataFrame:
    fields = payload.get("fields", ["cik", "name", "ticker", "exchange"])
    df = pd.DataFrame(payload.get("data", []), columns=fields)
    df = df.rename(columns={"cik": "cik", "name": "name", "ticker": "ticker", "exchange": "exchange"})
    df["cik"] = df["cik"].astype("int64")
    df["ticker"] = df["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False)
    return df


def _filings_block_to_df(block: dict[str, list]) -> pd.DataFrame:
    if not block or not block.get("accessionNumber"):
        return pd.DataFrame()
    n = len(block["accessionNumber"])
    def col(k, default=None):
        v = block.get(k)
        return v if v is not None and len(v) == n else [default] * n
    df = pd.DataFrame({
        "accession": col("accessionNumber"),
        "form": col("form"),
        "filing_date": col("filingDate"),
        "acceptance_raw": col("acceptanceDateTime"),
        "report_date": col("reportDate"),
        "items": col("items", ""),
        "primary_document": col("primaryDocument", ""),
        "is_xbrl": col("isXBRL", 0),
    })
    return df


def parse_submissions(payload: dict[str, Any], extra_blocks: Iterable[dict] = ()) -> tuple[dict, pd.DataFrame]:
    """Return (company record, filings DataFrame) from a submissions JSON."""
    cik = int(payload["cik"])
    frames = [_filings_block_to_df(payload.get("filings", {}).get("recent", {}))]
    for b in extra_blocks:
        frames.append(_filings_block_to_df(b))
    filings = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(
        not f.empty for f in frames) else pd.DataFrame(columns=["accession"])
    if not filings.empty:
        filings["cik"] = cik
        filings["filing_date"] = pd.to_datetime(filings["filing_date"], errors="coerce").dt.date
        filings["report_date"] = pd.to_datetime(filings["report_date"], errors="coerce").dt.date
        # acceptanceDateTime is ISO-8601 UTC ("...Z"); keep as naive UTC
        acc = pd.to_datetime(filings["acceptance_raw"], errors="coerce", utc=True)
        filings["acceptance_utc"] = acc.dt.tz_convert("UTC").dt.tz_localize(None)
        filings["is_xbrl"] = filings["is_xbrl"].fillna(0).astype(int).astype(bool)
        filings["items"] = filings["items"].fillna("").astype(str)
        filings = filings.drop(columns=["acceptance_raw"]).drop_duplicates("accession")
    forms = set(filings["form"].dropna().unique()) if not filings.empty else set()
    sic = payload.get("sic")
    try:
        sic_int = int(sic) if sic not in (None, "") else None
    except ValueError:
        sic_int = None
    tickers = payload.get("tickers") or []
    exchanges = payload.get("exchanges") or []
    company = {
        "cik": cik,
        "name": payload.get("name"),
        "ticker": (tickers[0] if tickers else None),
        "exchange": (exchanges[0] if exchanges else None),
        "sic": sic_int,
        "sic_description": payload.get("sicDescription"),
        "entity_type": payload.get("entityType"),
        "filer_category": payload.get("category"),
        "fiscal_year_end": payload.get("fiscalYearEnd"),
        "state_of_incorporation": payload.get("stateOfIncorporation"),
        "sector": sic_to_sector(sic_int),
    }
    company.update(classify_company(company, forms))
    return company, filings


def parse_companyfacts(payload: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (quarterly_financials rows, shares_outstanding rows).

    Every reported version of every period is kept; consumers choose the
    version that was public at a given time (point-in-time).
    """
    cik = int(payload.get("cik"))
    facts = payload.get("facts", {})
    out = []
    for metric, tag_list in METRIC_TAGS.items():
        per_metric = []
        for priority, (taxonomy, tag, unit) in enumerate(tag_list):
            node = facts.get(taxonomy, {}).get(tag)
            if not node:
                continue
            rows = node.get("units", {}).get(unit)
            if not rows:
                continue
            df = pd.DataFrame(rows)
            if df.empty or "form" not in df:
                continue
            df = df[df["form"].isin(PERIODIC_FORMS)]
            if df.empty:
                continue
            q = quarterize_facts(df, instant=(metric == "total_assets"))
            if q.empty:
                continue
            q["metric"] = metric
            q["tag"] = tag
            q["unit"] = unit
            q["tag_priority"] = priority
            per_metric.append(q)
        if per_metric:
            m = pd.concat(per_metric, ignore_index=True)
            # one value per (period_end, accession): best-priority tag, direct before derived
            m = m.sort_values(["period_end", "accession", "tag_priority", "derived"])
            m = m.drop_duplicates(["period_end", "accession"], keep="first")
            out.append(m)
    qf = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if not qf.empty:
        qf["cik"] = cik
        qf = qf.drop(columns=["tag_priority"])

    shares_rows = []
    dei = facts.get("dei", {}).get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", [])
    for r in dei:
        shares_rows.append({
            "cik": cik, "as_of_date": r.get("end"), "shares": r.get("val"), "accession": r.get("accn"),
            "form": r.get("form"), "filed_date": r.get("filed"), "source_tag": "dei:EntityCommonStockSharesOutstanding",
        })
    shares = pd.DataFrame(shares_rows)
    if not shares.empty:
        shares["as_of_date"] = pd.to_datetime(shares["as_of_date"], errors="coerce").dt.date
        shares["filed_date"] = pd.to_datetime(shares["filed_date"], errors="coerce").dt.date
        # multiple share classes are reported separately on the cover page → sum per filing/date
        shares = (shares.groupby(["cik", "as_of_date", "accession", "form", "filed_date", "source_tag"], as_index=False)
                  ["shares"].sum())
        shares = shares[shares["shares"] > 0]
    return qf, shares


def parse_daily_form_index(text: str) -> pd.DataFrame:
    """Parse an EDGAR daily form.YYYYMMDD.idx file → (form, cik, date_filed, filename)."""
    rows = []
    started = False
    for line in text.splitlines():
        if line.startswith("-----"):
            started = True
            continue
        if not started or not line.strip():
            continue
        m = re.match(r"^(\S+(?:\s\S+)?)\s{2,}(.+?)\s{2,}(\d+)\s+(\d{8})\s+(\S+)", line)
        if m:
            rows.append({"form": m.group(1).strip(), "cik": int(m.group(3)),
                         "date_filed": datetime.strptime(m.group(4), "%Y%m%d").date(), "filename": m.group(5)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Collector
# --------------------------------------------------------------------------
class SECCollector:
    def __init__(self, db_path: Path, client: SECClient) -> None:
        self.db_path = Path(db_path)
        self.client = client

    # ---- registry -------------------------------------------------------
    def _register_raw(self, con, source: str, key: str, status: str = "ok") -> None:
        p = self.client.raw_path(key)
        con.execute(
            "INSERT OR REPLACE INTO raw_downloads (source, resource_key, path, fetched_at, sha256, bytes, status) "
            "VALUES (?, ?, ?, ?, NULL, ?, ?)",
            [source, key, str(p), utcnow_naive(), p.stat().st_size if p.exists() else None, status],
        )

    # ---- company list --------------------------------------------------
    def refresh_company_list(self) -> pd.DataFrame:
        payload = self.client.get_json(f"{WWW_BASE}/files/company_tickers_exchange.json",
                                       cache_key="company_tickers_exchange")
        df = parse_company_tickers_exchange(payload)
        df = df.drop_duplicates("cik", keep="first")  # first ticker listed = primary class
        with connect(self.db_path) as con:
            self._register_raw(con, "sec", "company_tickers_exchange")
            existing = con.execute("SELECT cik FROM companies").df()
            new = df[~df["cik"].isin(existing["cik"])] if not existing.empty else df
            if not new.empty:
                upsert_df(con, "companies", new[["cik", "ticker", "name", "exchange"]], ["cik"])
            # refresh ticker/exchange for existing (tickers change)
            con.register("_tk", df[["cik", "ticker", "exchange", "name"]])
            con.execute("""UPDATE companies SET ticker = _tk.ticker, exchange = _tk.exchange
                           FROM _tk WHERE companies.cik = _tk.cik""")
            con.unregister("_tk")
        log.info("company list refreshed: %d tickers", len(df))
        return df

    # ---- cheap market-cap screen --------------------------------------
    def latest_shares_frame(self, as_of: date | None = None) -> pd.DataFrame:
        """dei shares outstanding for all filers from the most recent complete frames."""
        as_of = as_of or date.today()
        frames = []
        y, q = as_of.year, (as_of.month - 1) // 3 + 1
        for _ in range(3):  # last three calendar quarters (instant frames)
            q -= 1
            if q == 0:
                y, q = y - 1, 4
            url = f"{SEC_BASE}/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json"
            try:
                data = self.client.get_json(url, cache_key=f"frames/dei_shares_CY{y}Q{q}I")
                df = pd.DataFrame(data.get("data", []))
                if not df.empty:
                    df["frame_end"] = pd.to_datetime(df["end"])
                    frames.append(df[["cik", "val", "frame_end"]])
            except Exception as e:
                log.warning("frames request failed %s: %s", url, e)
        if not frames:
            return pd.DataFrame(columns=["cik", "shares"])
        all_ = pd.concat(frames).sort_values("frame_end").drop_duplicates("cik", keep="last")
        return all_.rename(columns={"val": "shares"})[["cik", "shares"]]

    # ---- submissions ----------------------------------------------------
    def fetch_submissions(self, cik: int) -> tuple[dict, pd.DataFrame]:
        key = f"submissions/CIK{cik10(cik)}"
        payload = self.client.get_json(f"{SEC_BASE}/submissions/CIK{cik10(cik)}.json", cache_key=key)
        extra = []
        for f in payload.get("filings", {}).get("files", []) or []:
            name = f.get("name")
            if not name:
                continue
            try:
                extra.append(self.client.get_json(f"{SEC_BASE}/submissions/{name}",
                                                  cache_key=f"submissions/{name.replace('.json', '')}"))
            except Exception as e:
                log.warning("submissions history file failed %s: %s", name, e)
        company, filings = parse_submissions(payload, extra)
        with connect(self.db_path) as con:
            self._register_raw(con, "sec", key)
            company["submissions_fetched_at"] = utcnow_naive()
            cdf = pd.DataFrame([company])
            # keep candidate flag / screen cap if present
            prev = con.execute("SELECT is_candidate, screen_market_cap, companyfacts_fetched_at FROM companies WHERE cik = ?",
                               [cik]).fetchone()
            if prev:
                cdf["is_candidate"], cdf["screen_market_cap"], cdf["companyfacts_fetched_at"] = prev
            upsert_df(con, "companies", cdf, ["cik"])
            if not filings.empty:
                upsert_df(con, "sec_filings", filings, ["cik", "accession"])
        return company, filings

    # ---- company facts --------------------------------------------------
    def fetch_companyfacts(self, cik: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        key = f"companyfacts/CIK{cik10(cik)}"
        try:
            payload = self.client.get_json(f"{SEC_BASE}/api/xbrl/companyfacts/CIK{cik10(cik)}.json", cache_key=key)
        except Exception as e:
            log.warning("companyfacts unavailable for %s: %s", cik, e)
            return pd.DataFrame(), pd.DataFrame()
        qf, shares = parse_companyfacts(payload)
        self.store_companyfacts(cik, qf, shares)
        with connect(self.db_path) as con:
            self._register_raw(con, "sec", key)
        return qf, shares

    def store_companyfacts(self, cik: int, qf: pd.DataFrame, shares: pd.DataFrame) -> None:
        with connect(self.db_path) as con:
            if not qf.empty:
                acc = con.execute("SELECT accession, acceptance_utc FROM sec_filings WHERE cik = ?", [cik]).df()
                qf = qf.merge(acc, on="accession", how="left")
                fallback = pd.to_datetime(qf["filed_date"]) + pd.Timedelta(hours=29)  # end of filed day ET, in UTC
                qf["available_time"] = qf["acceptance_utc"].fillna(fallback)
                qf = qf.drop(columns=["acceptance_utc"])
                upsert_df(con, "quarterly_financials", qf, ["cik", "metric", "period_end", "accession"])
            if not shares.empty:
                upsert_df(con, "shares_outstanding", shares, ["cik", "as_of_date", "accession"])
            con.execute("UPDATE companies SET companyfacts_fetched_at = ? WHERE cik = ?", [utcnow_naive(), cik])

    # ---- incremental detection -----------------------------------------
    def ciks_with_new_filings(self, since: date, until: date | None = None,
                              forms: tuple[str, ...] = ("8-K", "10-Q", "10-K", "10-Q/A", "10-K/A")) -> set[int]:
        until = until or date.today()
        ciks: set[int] = set()
        d = since
        while d <= until:
            if d.weekday() < 5:
                q = (d.month - 1) // 3 + 1
                url = f"{WWW_BASE}/Archives/edgar/daily-index/{d.year}/QTR{q}/form.{d:%Y%m%d}.idx"
                try:
                    text = self.client.get_text(url, cache_key=f"daily-index/form.{d:%Y%m%d}")
                    idx = parse_daily_form_index(text)
                    if not idx.empty:
                        ciks |= set(idx[idx["form"].isin(forms)]["cik"].astype(int))
                except Exception as e:  # holidays / not yet published → 404
                    log.debug("daily index unavailable %s: %s", d, e)
            d += timedelta(days=1)
        return ciks


def exhibit_url_for(cik: int, accession: str, primary_document: str | None) -> str:
    acc = accession.replace("-", "")
    doc = primary_document or ""
    return f"{WWW_BASE}/Archives/edgar/data/{int(cik)}/{acc}/{doc}"


def filing_index_url(cik: int, accession: str) -> str:
    return f"{WWW_BASE}/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/index.json"
