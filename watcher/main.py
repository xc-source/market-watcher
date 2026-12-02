"""Market watcher: check prices, charts and news; wake Claude when something happens.

Usage:
  python -m watcher.main            # normal run (skips outside US market hours)
  python -m watcher.main --force    # run even if the market is closed
  python -m watcher.main --dry-run  # never call the API, just print the payload
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from . import data, rules, sentiment
from .firing import fire
from .rules import HIGH, MEDIUM

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "state" / "state.json"
log = logging.getLogger("watcher")


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:  # noqa: BLE001
        return {}


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1, default=str))


def market_open(now: datetime) -> bool:
    return now.weekday() < 5 and dtime(9, 30) <= now.time() <= dtime(16, 5)


def collect(cfg: dict, now: datetime) -> tuple[list[rules.Alert], dict]:
    th = cfg["thresholds"]
    positions = cfg.get("positions") or []
    held = {p["ticker"].upper() for p in positions}
    watch = [t.upper() for t in (cfg.get("watchlist") or []) if t.upper() not in held]
    bench, vix = cfg["market"]["benchmark"], cfg["market"]["volatility"]
    tickers = sorted(held) + watch + [bench, vix]

    intra = data.intraday_bars(tickers)
    if bench not in intra or intra[bench].empty or intra[bench].index[-1].date() != now.date():
        return [], {"closed": True}
    daily = data.daily_bars(tickers)
    last = data.latest_prices(tickers, intra)
    prev = {t: float(d["Close"].iloc[-1]) for t, d in daily.items() if len(d)}

    alerts: list[rules.Alert] = []
    for p in positions:
        t = p["ticker"].upper()
        if t in last:
            alerts += rules.stop_target(t, p.get("side", "BUY"), last[t], p.get("stop"),
                                        p.get("target"), float(p["entry"]))
    for t in sorted(held) + watch:
        is_held = t in held
        if t not in last:
            log.warning("no price for %s", t)
            continue
        alerts += rules.fast_move(t, intra.get(t), th["fast_move_minutes"], th["fast_move_pct"], is_held)
        alerts += rules.day_move(t, last[t], prev.get(t), th["day_move_pct"], is_held)
        alerts += rules.volume_spike(t, intra.get(t), th["volume_spike_x"], is_held)
        alerts += rules.ma_cross(t, daily.get(t), last[t], is_held)
        alerts += rules.rsi_extreme(t, daily.get(t), last[t], th["rsi_high"], th["rsi_low"], is_held)
        news = []
        for it in data.recent_news(t, th["news_lookback_minutes"]):
            s, method = sentiment.score(it["title"])
            news.append({**it, "score": s, "method": method,
                         "keywords": sentiment.event_keywords(it["title"])})
        alerts += rules.news_alerts(t, news, th["news_sentiment_abs"], is_held)
    if bench in last:
        alerts += rules.market_move(bench, last[bench], prev.get(bench), th["market_move_pct"])
    if vix in last:
        alerts += rules.vix_level(vix, last[vix], th["vix_level"])

    snap = {"time_et": now.strftime("%Y-%m-%d %H:%M ET"),
            "prices": {t: round(v, 2) for t, v in last.items()},
            "prev_close": {t: round(v, 2) for t, v in prev.items()}}
    return alerts, snap


def build_payload(alerts: list[rules.Alert], snap: dict, cfg: dict) -> str:
    lines = [f"MARKET WATCHER ALERT — {snap['time_et']}",
             "Source: GitHub Actions watcher (Yahoo Finance prices may lag a few minutes; "
             "verify before trading).", "", "ALERTS (most urgent first):"]
    for a in sorted(alerts, key=lambda a: a.priority):
        tag = {1: "HIGH", 2: "MED", 3: "LOW"}[a.priority]
        lines.append(f"- [{tag}] {a.message}")
    lines += ["", "OPEN POSITIONS (from watchlist.yaml):"]
    for p in cfg.get("positions") or []:
        t = p["ticker"].upper()
        px = snap["prices"].get(t)
        pl = ""
        if px:
            sgn = 1 if p.get("side", "BUY").upper() == "BUY" else -1
            pl = f", last {px}, P/L {sgn * rules.pct(px, float(p['entry'])):+.1f}%"
        lines.append(f"- {p.get('side', 'BUY')} {t} entry {p['entry']} stop {p.get('stop')} "
                     f"target {p.get('target')}{pl}")
    b = cfg["market"]["benchmark"]
    if b in snap["prices"] and b in snap["prev_close"]:
        lines.append(f"- {b} {snap['prices'][b]} ({rules.pct(snap['prices'][b], snap['prev_close'][b]):+.2f}% today)")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=str(ROOT / "watchlist.yaml"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    now = datetime.now(ET)
    if not args.force and not market_open(now):
        log.info("market closed (%s); nothing to do", now.strftime("%a %H:%M ET"))
        return 0
    cfg = yaml.safe_load(Path(args.config).read_text())
    st = load_state()
    today = now.strftime("%Y-%m-%d")
    if st.get("date") != today:
        st = {"date": today, "sent": [], "fires": [], "last_fire": None}

    alerts, snap = collect(cfg, now)
    if snap.get("closed"):
        log.info("no session data for today (holiday?); nothing to do")
        return 0
    new = [a for a in alerts if a.key not in st["sent"]]
    log.info("%d alerts, %d new", len(alerts), len(new))
    summary = [f"### Watcher {snap['time_et']}", f"{len(alerts)} alerts, {len(new)} new"]
    summary += [f"- {a.message}" for a in sorted(new, key=lambda a: a.priority)]

    fc = cfg["firing"]
    should = any(a.priority <= MEDIUM for a in new)
    urgent = any(a.urgent for a in new)
    if should and len(st["fires"]) >= fc["max_fires_per_day"]:
        log.warning("daily fire cap reached; not waking Claude")
        should = False
    if should and not urgent and st["last_fire"]:
        mins = (now - datetime.fromisoformat(st["last_fire"])).total_seconds() / 60
        if mins < fc["cooldown_minutes"]:
            log.info("cooldown (%.0f min since last fire); will re-check next run", mins)
            should = False

    if should:
        res = fire(build_payload(new, snap, cfg), dry_run=args.dry_run)
        summary.append(f"**Fired:** {json.dumps(res)}")
        if not res.get("error"):
            st["sent"] += [a.key for a in new]
            st["fires"].append({"at": now.isoformat(), "alerts": [a.key for a in new],
                                "session": res.get("claude_code_session_url")})
            st["last_fire"] = now.isoformat()
    save_state(st)
    step = os.environ.get("GITHUB_STEP_SUMMARY")
    if step:
        with open(step, "a") as f:
            f.write("\n".join(summary) + "\n")
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
