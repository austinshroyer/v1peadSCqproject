"""Press-release (8-K Exhibit 99.1) text download and simple lexicon features.

Optional and approximate: a small hand-built finance lexicon (inspired by, but
far smaller than, Loughran–McDonald) and regex guidance detection. Results are
stored in ``press_release_text``. Text is fetched from EDGAR at the 8-K's
acceptance time, so it is point-in-time by construction.
"""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from collectors.http import SECClient
from collectors.sec_collector import filing_index_url
from core.database import connect
from core.logging_utils import get_logger

log = get_logger(__name__)

POSITIVE = {"record", "strong", "growth", "increased", "exceeded", "improved", "improvement", "momentum", "robust",
            "accelerat", "outperform", "expansion", "profitable", "gain", "gains", "beat", "raised", "upside",
            "favorable", "successful", "achieved", "highest"}
NEGATIVE = {"decline", "declined", "decrease", "decreased", "weak", "weakness", "loss", "losses", "challenging",
            "headwind", "headwinds", "impairment", "lower", "shortfall", "adverse", "difficult", "deteriorat",
            "restructuring", "missed", "downturn", "unfavorable", "softness"}
UNCERTAIN = {"may", "might", "could", "uncertain", "uncertainty", "approximately", "believe", "anticipate",
             "possible", "possibly", "risk", "risks", "depend", "depends", "volatile", "unpredictable", "fluctuat"}
RAISE = re.compile(r"\b(rais(e|es|ed|ing)|increas(e|es|ed|ing)|improv(e|es|ed|ing)|lift(s|ed)?)\b[^.]{0,60}\b(guidance|outlook|forecast)", re.I)
LOWER = re.compile(r"\b(lower(s|ed|ing)?|reduc(e|es|ed|ing)|cut(s)?|withdr(aw|ew|awn))\b[^.]{0,60}\b(guidance|outlook|forecast)", re.I)


def html_to_text(s: str) -> str:
    s = re.sub(r"(?is)<(script|style).*?</\1>", " ", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def score_text(text: str) -> dict:
    words = re.findall(r"[a-z]+", text.lower())
    n = max(1, len(words))

    def count(lex):
        return sum(1 for w in words if any(w.startswith(x) for x in lex))

    pos, neg, unc = count(POSITIVE), count(NEGATIVE), count(UNCERTAIN)
    g = (1.0 if RAISE.search(text) else 0.0) - (1.0 if LOWER.search(text) else 0.0)
    return {"tone": (pos - neg) / (pos + neg + 1), "uncertainty": unc / n, "guidance_score": g, "n_words": n}


def fetch_press_releases(db_path: Path, client: SECClient, limit: int = 200) -> int:
    with connect(db_path, read_only=True) as con:
        ev = con.execute("""SELECT e.event_id, e.cik, e.accession FROM earnings_events e
                            WHERE e.classification = '8K_ITEM_2.02'
                              AND e.event_id NOT IN (SELECT event_id FROM press_release_text)
                            ORDER BY e.available_time_utc DESC LIMIT ?""", [limit]).df()
    n = 0
    for r in ev.itertuples():
        try:
            idx = client.get_json(filing_index_url(r.cik, r.accession))
            items = idx.get("directory", {}).get("item", [])
            names = [i["name"] for i in items if i["name"].lower().endswith((".htm", ".html", ".txt"))]
            ex = [nm for nm in names if re.search(r"ex[-_]?99", nm, re.I)] or names
            if not ex:
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{int(r.cik)}/{r.accession.replace('-', '')}/{ex[0]}"
            text = html_to_text(client.get_text(url, cache_key=f"exhibits/{r.accession}"))
            sc = score_text(text)
            with connect(db_path) as con:
                con.execute("INSERT OR REPLACE INTO press_release_text VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            [r.event_id, url, datetime.now(timezone.utc).replace(tzinfo=None), len(text), sc["tone"],
                             sc["uncertainty"], sc["guidance_score"], text[:1500]])
            n += 1
        except Exception as e:
            log.warning("press release fetch failed for %s: %s", r.event_id, e)
    return n
