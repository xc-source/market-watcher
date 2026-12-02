"""Market data and news fetching.

Prices: Yahoo Finance via yfinance (no key; quotes can lag a few minutes).
        If FINNHUB_API_KEY is set, the latest price comes from Finnhub /quote
        instead, which is real-time on the free tier for US stocks.
News:   Yahoo Finance RSS per ticker, plus Finnhub company news when a key is set.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import feedparser
import pandas as pd
import requests

log = logging.getLogger("watcher.data")
ET = "America/New_York"


def _split(df: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    if df is None or df.empty:
        return out
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = set(df.columns.get_level_values(0))
        for t in tickers:
            if t in lvl0:
                sub = df[t].dropna(how="all")
                if not sub.empty:
                    out[t] = sub
    elif len(tickers) == 1:
        out[tickers[0]] = df.dropna(how="all")
    return out


def daily_bars(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    df = yf.download(tickers, period="1y", interval="1d", group_by="ticker",
                     auto_adjust=False, progress=False, threads=True)
    out = _split(df, tickers)
    today = pd.Timestamp.now(tz=ET).normalize().tz_localize(None)
    for t, d in out.items():
        idx = pd.DatetimeIndex(d.index)
        if idx.tz is not None:
            idx = idx.tz_convert(ET).tz_localize(None)
        d.index = idx
        out[t] = d[d.index < today]  # keep completed sessions only
    return out


def intraday_bars(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    df = yf.download(tickers, period="1d", interval="5m", group_by="ticker",
                     auto_adjust=False, prepost=False, progress=False, threads=True)
    out = _split(df, tickers)
    for t, d in out.items():
        idx = pd.DatetimeIndex(d.index)
        d.index = idx.tz_convert(ET) if idx.tz is not None else idx.tz_localize(ET)
    return out


def finnhub_quote(ticker: str, key: str) -> float | None:
    try:
        r = requests.get("https://finnhub.io/api/v1/quote",
                         params={"symbol": ticker, "token": key}, timeout=10)
        r.raise_for_status()
        c = r.json().get("c")
        return float(c) if c else None
    except Exception as e:  # noqa: BLE001
        log.warning("finnhub quote %s failed: %s", ticker, e)
        return None


def latest_prices(tickers: list[str], intraday: dict[str, pd.DataFrame]) -> dict[str, float]:
    key = os.environ.get("FINNHUB_API_KEY")
    out = {}
    for t in tickers:
        p = None
        if key and not t.startswith("^"):
            p = finnhub_quote(t.replace("-", "."), key)
        if p is None and t in intraday and not intraday[t].empty:
            p = float(intraday[t]["Close"].dropna().iloc[-1])
        if p is not None:
            out[t] = p
    return out


def yahoo_news(ticker: str) -> list[dict]:
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0 market-watcher"})
        r.raise_for_status()
        feed = feedparser.parse(r.content)
    except Exception as e:  # noqa: BLE001
        log.warning("yahoo rss %s failed: %s", ticker, e)
        return []
    items = []
    for e in feed.entries:
        try:
            pub = parsedate_to_datetime(e.get("published", ""))
        except Exception:  # noqa: BLE001
            continue
        items.append({"title": e.get("title", "").strip(), "link": e.get("link", ""),
                      "published": pub.astimezone(timezone.utc), "source": "Yahoo RSS"})
    return items


def finnhub_news(ticker: str, key: str) -> list[dict]:
    today = datetime.now(timezone.utc).date()
    try:
        r = requests.get("https://finnhub.io/api/v1/company-news",
                         params={"symbol": ticker.replace("-", "."), "from": str(today - timedelta(days=1)),
                                 "to": str(today), "token": key}, timeout=10)
        r.raise_for_status()
        rows = r.json()
    except Exception as e:  # noqa: BLE001
        log.warning("finnhub news %s failed: %s", ticker, e)
        return []
    return [{"title": x.get("headline", "").strip(), "link": x.get("url", ""),
             "published": datetime.fromtimestamp(x.get("datetime", 0), tz=timezone.utc),
             "source": x.get("source", "Finnhub")} for x in rows if x.get("headline")]


def recent_news(ticker: str, lookback_minutes: int) -> list[dict]:
    items = yahoo_news(ticker)
    key = os.environ.get("FINNHUB_API_KEY")
    if key:
        items += finnhub_news(ticker, key)
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=lookback_minutes)
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x["published"], reverse=True):
        k = it["title"].lower()
        if it["published"] >= cutoff and k and k not in seen:
            seen.add(k)
            out.append(it)
    return out
