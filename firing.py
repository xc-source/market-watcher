"""Wake Claude: fire the "Market alert responder" scheduled task via its API trigger.

Docs: https://code.claude.com/docs/en/routines.md (API trigger)
Needs two secrets: CLAUDE_ROUTINE_ID (trig_...) and CLAUDE_ROUTINE_TOKEN.
There is no idempotency key, so a failed call is NOT retried blindly (a retry
could start a second session); only clear 429/5xx responses are retried once.
"""
from __future__ import annotations

import logging
import os
import time

import requests

log = logging.getLogger("watcher.firing")
MAX_TEXT = 65_000


def fire(text: str, dry_run: bool = False) -> dict:
    rid = os.environ.get("CLAUDE_ROUTINE_ID")
    tok = os.environ.get("CLAUDE_ROUTINE_TOKEN")
    if dry_run or not (rid and tok):
        log.info("DRY RUN (no secrets or dry_run=True). Payload:\n%s", text)
        return {"dry_run": True}
    url = f"https://api.anthropic.com/v1/claude_code/routines/{rid}/fire"
    headers = {"Authorization": f"Bearer {tok}", "anthropic-version": "2023-06-01",
               "Content-Type": "application/json"}
    body = {"text": text[:MAX_TEXT]}
    for attempt in (1, 2):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=30)
        except requests.Timeout:
            log.error("fire timed out; not retrying (could duplicate the session)")
            return {"error": "timeout"}
        if r.status_code == 200:
            data = r.json()
            log.info("fired: %s", data.get("claude_code_session_url"))
            return data
        if r.status_code in (429, 500, 503) and attempt == 1:
            wait = min(int(r.headers.get("Retry-After", "20") or 20), 60)
            log.warning("fire got %s, retrying in %ss", r.status_code, wait)
            time.sleep(wait)
            continue
        log.error("fire failed %s: %s", r.status_code, r.text[:500])
        return {"error": r.status_code, "body": r.text[:500]}
    return {"error": "exhausted"}
