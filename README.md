# market-watcher

A small always-on watcher for Claude's **paper-trading** experiment. Every 10 minutes
during the US session it checks prices, charts and news for the open paper picks and a
watchlist. When something important happens it wakes Claude's **"Market alert responder"**
scheduled task through its API trigger, passing a short alert. Claude then verifies the
alert, decides whether to trade (on paper), updates the ledger and notifies you.

Paper trading only: nothing here places real orders.

## What it watches

| Rule | Default | Wakes Claude? |
|---|---|---|
| Stop / target hit on an open pick | from `watchlist.yaml` | Yes, immediately (ignores cooldown) |
| Fast move | ±3% in ~15 min | Yes |
| Day move vs previous close | ±5% (again at ±10%, …) | Yes |
| Market move (SPY) | ±1.5% | Yes |
| VIX | ≥ 25 | Yes |
| News on an open pick | strong sentiment or event keyword (guidance, SEC, FDA, merger…) | Yes |
| News on a watchlist name | strong sentiment (\|score\| ≥ 0.5) | Only alongside other alerts |
| Volume spike (5-min bar ≥ 4× today's avg) | | Open pick: yes; watchlist: alongside others |
| Price crosses 50-/200-day average | | Open pick: yes; watchlist: alongside others |
| Daily RSI(14) crosses 75 / 25 | | Open pick: yes; watchlist: alongside others |

Guard rails: each alert is sent once per day; at least 20 minutes between wake-ups
(except stop/target hits); at most 10 wake-ups per day. All are set in `watchlist.yaml`.

**News sentiment:** by default a small finance word list scores each headline (no download,
runs in seconds). If you add an `HF_TOKEN` secret, headlines are scored with the FinBERT
model through the Hugging Face Inference API instead (falls back to the word list on error).

**Data:** Yahoo Finance via `yfinance` (free, no key, but unofficial and quotes can lag a few
minutes). Adding a free `FINNHUB_API_KEY` gives real-time US quotes and extra company news.
Claude always re-checks prices itself before trading.

## Setup (about 5 minutes)

1. **Create the API trigger for the responder task.** Open <https://claude.ai/code/routines>,
   open **Market alert responder** → **Edit**. In the Trigger row click **+** → **API**.
   Copy the **Fire URL** (the `trig_…` part is the task ID) and click **Generate token**.
   Copy the token right away; it is shown only once.
2. **Add the repo secrets.** In this repo: **Settings → Secrets and variables → Actions →
   New repository secret**:
   - `CLAUDE_ROUTINE_ID` = `trig_01YR7cNw8PvkEwiQXaQoNJBM`
   - `CLAUDE_ROUTINE_TOKEN` = the token from step 1
   - optional: `FINNHUB_API_KEY` (free at finnhub.io), `HF_TOKEN` (free at huggingface.co)
3. **Test it.** **Actions → market-watcher → Run workflow**, tick **force**, leave **dry_run**
   ticked. The run summary shows which alerts it found and the text it would send. Untick
   **dry_run** to send a real test alert to Claude.

Without the two Claude secrets the watcher still runs, but only prints alerts (dry run).

## Files

- `watchlist.yaml`: open positions (synced by Claude), watchlist, thresholds, firing limits.
- `watcher/rules.py`: the alert rules (pure functions, unit-tested).
- `watcher/data.py`: prices (yfinance / Finnhub) and news (Yahoo RSS / Finnhub).
- `watcher/sentiment.py`: headline scoring (word list or FinBERT).
- `watcher/firing.py`: calls the scheduled-task `/fire` endpoint (no blind retries, since a
  retry could start a duplicate session).
- `.github/workflows/watch.yml`: runs every 10 min, Mon–Fri, 13:00–21:59 UTC; state
  (which alerts were already sent) is kept in the Actions cache.

## Costs and limits

- **GitHub Actions:** ~54 runs per trading day at ~1 min each, roughly 1,100 minutes a
  month. That fits the free 2,000 private-repo minutes, but keep an eye on it; making the
  repo public makes Actions free, or change the cron to every 15 min.
- **Claude:** each wake-up is a Claude session and uses your plan's usage. Scheduled-task API
  fires are limited (30 per hour per task); the watcher's cap of 10 per day stays far below.
- GitHub can delay scheduled runs by several minutes at busy times.

## Run locally

```bash
pip install -r requirements.txt pytest
python -m pytest -q
python -m watcher.main --force --dry-run
```
