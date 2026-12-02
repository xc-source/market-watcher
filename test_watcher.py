from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from watcher import main as wm
from watcher import rules, sentiment

ET = "America/New_York"


def intraday(prices, vols=None, start="2026-12-02 09:30"):
    idx = pd.date_range(start, periods=len(prices), freq="5min", tz=ET)
    p = pd.Series(prices, index=idx, dtype=float)
    return pd.DataFrame({"Open": p.shift(1).fillna(p.iloc[0]), "High": p, "Low": p,
                         "Close": p, "Volume": vols or [1000] * len(prices)}, index=idx)


def daily(closes):
    idx = pd.bdate_range(end="2026-12-01", periods=len(closes))
    return pd.DataFrame({"Close": closes}, index=idx)


def test_stop_long_and_short():
    a = rules.stop_target("X", "BUY", 56.0, 57.01, 71.27, 61.97)
    assert [x.kind for x in a] == ["stop_hit"] and a[0].urgent
    a = rules.stop_target("X", "SELL", 160.0, 155.58, 122.45, 144.06)
    assert [x.kind for x in a] == ["stop_hit"]
    a = rules.stop_target("X", "SELL", 120.0, 155.58, 122.45, 144.06)
    assert [x.kind for x in a] == ["target_hit"]
    assert rules.stop_target("X", "BUY", 62.0, 57.01, 71.27, 61.97) == []


def test_fast_move():
    df = intraday([100, 100, 100, 101, 102, 104])
    a = rules.fast_move("X", df, 15, 3.0, held=True)
    assert a and a[0].kind == "fast_move_up" and a[0].priority == rules.HIGH
    assert rules.fast_move("X", intraday([100, 100.5, 101]), 15, 3.0, True) == []


def test_day_move_buckets():
    a = rules.day_move("X", 94.0, 100.0, 5.0, held=False)
    b = rules.day_move("X", 89.0, 100.0, 5.0, held=False)
    assert a[0].key != b[0].key  # 5% and 10% drops both alert


def test_volume_spike():
    df = intraday([10] * 10, vols=[5000] + [1000] * 8 + [6000])
    a = rules.volume_spike("X", df, 4.0, held=False)
    assert a and a[0].priority == rules.LOW


def test_ma_cross_and_rsi():
    closes = list(np.linspace(100, 80, 220))  # downtrend, price under SMAs
    # SMA50 ~82.3, SMA200 ~90.9: a jump to 88 crosses only the 50-day
    a = rules.ma_cross("X", daily(closes), 88.0, held=True)
    assert {x.kind for x in a} == {"cross_above_sma50"}
    a = rules.ma_cross("X", daily(closes), 95.0, held=True)
    assert {x.kind for x in a} == {"cross_above_sma50", "cross_above_sma200"}
    up = list(np.linspace(50, 70, 40)) + [70 + i * 0.01 for i in range(5)]
    r = rules.rsi(pd.Series(up))
    assert r.iloc[-1] > 70


def test_sentiment_lexicon():
    s = sentiment.lexicon_score("Marvell beats estimates, raises guidance")
    assert s > 0
    assert sentiment.lexicon_score("Shares plunge after SEC probe, analyst downgrade") < 0
    assert "sec" in sentiment.event_keywords("Company receives SEC subpoena")


def test_news_alert_only_when_strong_or_held_keyword():
    item = {"title": "Microchip receives guidance update", "link": "u", "score": 0.0,
            "method": "lexicon", "keywords": ["guidance"],
            "published": datetime.now(timezone.utc)}
    assert rules.news_alerts("MCHP", [item], 0.5, held=True)
    assert rules.news_alerts("MCHP", [item], 0.5, held=False) == []


def test_end_to_end_dry_run(monkeypatch, tmp_path):
    now = datetime(2026, 12, 2, 11, 0, tzinfo=wm.ET)
    cfg = {"positions": [{"ticker": "MCHP", "side": "BUY", "entry": 61.97, "stop": 57.01, "target": 71.27}],
           "watchlist": ["NVDA"], "market": {"benchmark": "SPY", "volatility": "^VIX"},
           "thresholds": {"fast_move_pct": 3, "fast_move_minutes": 15, "day_move_pct": 5,
                          "volume_spike_x": 4, "market_move_pct": 1.5, "vix_level": 25,
                          "rsi_high": 75, "rsi_low": 25, "news_sentiment_abs": 0.5,
                          "news_lookback_minutes": 60},
           "firing": {"cooldown_minutes": 20, "max_fires_per_day": 10}}
    bars = {"MCHP": intraday([64, 63, 61, 58, 56.5]), "NVDA": intraday([156, 156, 157]),
            "SPY": intraday([739, 738, 737]), "^VIX": intraday([19, 19.5, 20])}
    days = {t: daily([64.42 if t == "MCHP" else 100.0] * 220) for t in bars}
    days["SPY"] = daily([739.05] * 220)
    monkeypatch.setattr(wm.data, "intraday_bars", lambda t: bars)
    monkeypatch.setattr(wm.data, "daily_bars", lambda t: days)
    monkeypatch.setattr(wm.data, "recent_news", lambda t, m: [])
    monkeypatch.setattr(wm.data, "latest_prices",
                        lambda t, i: {k: float(v["Close"].iloc[-1]) for k, v in i.items()})
    alerts, snap = wm.collect(cfg, now)
    kinds = {a.kind for a in alerts}
    assert "stop_hit" in kinds and "fast_move_down" in kinds and "day_move_down" in kinds
    text = wm.build_payload(alerts, snap, cfg)
    assert "STOP hit" in text and text.index("[HIGH]") < len(text)


def test_main_dedup_and_cooldown(monkeypatch, tmp_path):
    fired = []
    monkeypatch.setattr(wm, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(wm, "fire", lambda text, dry_run=False: fired.append(text) or {"ok": 1})
    clock = [datetime(2026, 12, 2, 11, 0, tzinfo=wm.ET)]

    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0]
    monkeypatch.setattr(wm, "datetime", FakeDT)
    a_med = rules.Alert("NVDA", "fast_move_up", rules.MEDIUM, "NVDA +3%")
    a_med2 = rules.Alert("CRM", "news", rules.MEDIUM, "CRM news", key="CRM:news:x")
    a_stop = rules.Alert("MCHP", "stop_hit", rules.HIGH, "stop", urgent=True)
    batches = [[a_med], [a_med, a_med2], [a_med, a_med2, a_stop]]
    snap = {"time_et": "t", "prices": {}, "prev_close": {}}
    monkeypatch.setattr(wm, "collect", lambda cfg, now: (batches.pop(0), snap))
    monkeypatch.setattr("sys.argv", ["x", "--config", "watchlist.yaml"])
    wm.main()                                   # fires (NVDA)
    clock[0] += timedelta(minutes=10); wm.main()  # CRM new but cooldown -> no fire
    clock[0] += timedelta(minutes=1); wm.main()   # stop is urgent -> fires CRM + stop
    assert len(fired) == 2
    assert "NVDA" not in fired[1] and "CRM" in fired[1] and "stop" in fired[1]
