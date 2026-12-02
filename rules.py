"""Alert rules. Pure functions over pandas data so they are easy to test.

intraday: DataFrame of 5-minute bars for TODAY's regular session, columns
          Open/High/Low/Close/Volume, DatetimeIndex (ET).
daily:    DataFrame of daily bars, column Close, oldest first, the last row is
          the latest COMPLETED session (not today).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

HIGH, MEDIUM, LOW = 1, 2, 3  # priority: lower = more urgent


@dataclass
class Alert:
    ticker: str
    kind: str
    priority: int
    message: str
    key: str = ""             # de-duplication key (one alert per key per day)
    urgent: bool = False      # bypasses the firing cooldown
    data: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.key:
            self.key = f"{self.ticker}:{self.kind}"


def pct(a: float, b: float) -> float:
    return (a / b - 1.0) * 100.0


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn
    out = 100 - 100 / (1 + rs)
    return out.where(dn != 0, 100.0)


# ---------- position rules ----------

def stop_target(ticker: str, side: str, last: float, stop: float | None,
                target: float | None, entry: float) -> list[Alert]:
    out = []
    side = side.upper()
    pl = pct(last, entry) * (1 if side == "BUY" else -1)
    if stop is not None:
        hit = last <= stop if side == "BUY" else last >= stop
        if hit:
            out.append(Alert(ticker, "stop_hit", HIGH,
                             f"{ticker} {side} STOP hit: last {last:.2f} vs stop {stop:.2f} "
                             f"(entry {entry:.2f}, P/L {pl:+.1f}%)", urgent=True))
    if target is not None:
        hit = last >= target if side == "BUY" else last <= target
        if hit:
            out.append(Alert(ticker, "target_hit", HIGH,
                             f"{ticker} {side} TARGET hit: last {last:.2f} vs target {target:.2f} "
                             f"(entry {entry:.2f}, P/L {pl:+.1f}%)", urgent=True))
    return out


# ---------- price / chart rules ----------

def fast_move(ticker: str, intraday: pd.DataFrame, minutes: int, thr: float,
              held: bool) -> list[Alert]:
    if intraday is None or len(intraday) < 2:
        return []
    last_t = intraday.index[-1]
    window = intraday[intraday.index >= last_t - pd.Timedelta(minutes=minutes)]
    if len(window) < 2:
        return []
    ref = float(window["Open"].iloc[0])
    last = float(window["Close"].iloc[-1])
    move = pct(last, ref)
    if abs(move) < thr:
        return []
    direction = "up" if move > 0 else "down"
    return [Alert(ticker, f"fast_move_{direction}", HIGH if held else MEDIUM,
                  f"{ticker} {move:+.1f}% in ~{minutes} min ({ref:.2f} -> {last:.2f})",
                  data={"move_pct": round(move, 2)})]


def day_move(ticker: str, last: float, prev_close: float | None, thr: float,
             held: bool) -> list[Alert]:
    if not prev_close:
        return []
    move = pct(last, prev_close)
    if abs(move) < thr:
        return []
    # escalate the key every 5% so a 5% and then 10% move both alert
    bucket = int(abs(move) // thr)
    direction = "up" if move > 0 else "down"
    return [Alert(ticker, f"day_move_{direction}", HIGH if held else MEDIUM,
                  f"{ticker} {move:+.1f}% on the day (prev close {prev_close:.2f}, last {last:.2f})",
                  key=f"{ticker}:day_move_{direction}:{bucket}",
                  data={"move_pct": round(move, 2)})]


def volume_spike(ticker: str, intraday: pd.DataFrame, mult: float,
                 held: bool) -> list[Alert]:
    if intraday is None or len(intraday) < 7:
        return []
    vol = intraday["Volume"].astype(float)
    base = vol.iloc[1:-1].mean()  # skip the opening bar, which is always heavy
    last_v = float(vol.iloc[-1])
    if base <= 0 or last_v < mult * base:
        return []
    chg = pct(float(intraday["Close"].iloc[-1]), float(intraday["Open"].iloc[-1]))
    return [Alert(ticker, "volume_spike", MEDIUM if held else LOW,
                  f"{ticker} volume spike: last 5-min bar {last_v:,.0f} = {last_v / base:.1f}x "
                  f"today's average; bar move {chg:+.1f}%",
                  data={"ratio": round(last_v / base, 1)})]


def ma_cross(ticker: str, daily: pd.DataFrame, last: float, held: bool) -> list[Alert]:
    """Price crossing the 50- or 200-day SMA vs the previous close."""
    if daily is None or len(daily) < 50:
        return []
    close = daily["Close"].astype(float)
    prev = float(close.iloc[-1])
    out = []
    for n in (50, 200):
        if len(close) < n:
            continue
        sma = float(close.iloc[-n:].mean())
        if prev < sma <= last:
            out.append(Alert(ticker, f"cross_above_sma{n}", MEDIUM if held else LOW,
                             f"{ticker} crossed ABOVE its {n}-day average ({sma:.2f}); last {last:.2f}"))
        elif prev > sma >= last:
            out.append(Alert(ticker, f"cross_below_sma{n}", MEDIUM if held else LOW,
                             f"{ticker} crossed BELOW its {n}-day average ({sma:.2f}); last {last:.2f}"))
    return out


def rsi_extreme(ticker: str, daily: pd.DataFrame, last: float, hi: float, lo: float,
                held: bool) -> list[Alert]:
    if daily is None or len(daily) < 30:
        return []
    close = daily["Close"].astype(float)
    prev_rsi = float(rsi(close).iloc[-1])
    now_rsi = float(rsi(pd.concat([close, pd.Series([last])], ignore_index=True)).iloc[-1])
    if prev_rsi < hi <= now_rsi:
        return [Alert(ticker, "rsi_overbought", MEDIUM if held else LOW,
                      f"{ticker} RSI(14) crossed above {hi:.0f} (now ~{now_rsi:.0f})")]
    if prev_rsi > lo >= now_rsi:
        return [Alert(ticker, "rsi_oversold", MEDIUM if held else LOW,
                      f"{ticker} RSI(14) crossed below {lo:.0f} (now ~{now_rsi:.0f})")]
    return []


# ---------- market-wide ----------

def market_move(bench: str, last: float, prev_close: float | None, thr: float) -> list[Alert]:
    if not prev_close:
        return []
    move = pct(last, prev_close)
    if abs(move) < thr:
        return []
    bucket = int(abs(move) // thr)
    direction = "up" if move > 0 else "down"
    return [Alert(bench, f"market_{direction}", MEDIUM,
                  f"Market: {bench} {move:+.1f}% vs previous close",
                  key=f"{bench}:market_{direction}:{bucket}")]


def vix_level(sym: str, last: float, level: float) -> list[Alert]:
    if last < level:
        return []
    return [Alert(sym, "vix_high", MEDIUM, f"VIX at {last:.1f} (>= {level:.0f})")]


# ---------- news ----------

def news_alerts(ticker: str, items: list[dict], thr: float, held: bool) -> list[Alert]:
    """items: dicts with title, link, published (aware datetime), score, method, keywords."""
    out = []
    for it in items:
        strong = abs(it["score"]) >= thr
        if not (strong or (held and it["keywords"])):
            continue
        tone = "positive" if it["score"] > 0 else "negative" if it["score"] < 0 else "neutral"
        kw = f" [keywords: {', '.join(it['keywords'])}]" if it["keywords"] else ""
        out.append(Alert(ticker, "news", HIGH if held and strong else MEDIUM if held else LOW,
                         f"{ticker} news ({tone} {it['score']:+.2f} {it['method']}): "
                         f"{it['title']}{kw} <{it['link']}>",
                         key=f"{ticker}:news:{it['link'] or it['title']}"))
    return out
