"""Headline sentiment scoring.

Default: a small finance lexicon (in the spirit of Loughran-McDonald) plus
event keywords, so it runs anywhere with no model download.
Optional: if HF_TOKEN is set, score with the FinBERT model (ProsusAI/finbert)
through the Hugging Face Inference API, falling back to the lexicon on error.
"""
from __future__ import annotations

import os
import re

import requests

POSITIVE = {
    "beat", "beats", "tops", "surge", "surges", "soar", "soars", "jump", "jumps",
    "rally", "rallies", "raise", "raises", "raised", "upgrade", "upgrades",
    "upgraded", "record", "strong", "outperform", "buyback", "approval",
    "approved", "wins", "win", "awarded", "contract", "partnership", "expands",
    "growth", "profit", "bullish", "overweight", "accelerates", "boost",
}
NEGATIVE = {
    "miss", "misses", "missed", "plunge", "plunges", "sink", "sinks", "drop",
    "drops", "fall", "falls", "slump", "slumps", "cut", "cuts", "lowers",
    "lowered", "downgrade", "downgrades", "downgraded", "weak", "warning",
    "warns", "lawsuit", "sues", "probe", "investigation", "subpoena", "recall",
    "fraud", "bankruptcy", "default", "layoffs", "halt", "halted", "delay",
    "delayed", "bearish", "underweight", "loss", "losses", "dilution", "resigns",
}
# Event words that matter regardless of tone (flagged, not scored).
EVENT_KEYWORDS = {
    "guidance", "sec", "fda", "doj", "ftc", "antitrust", "merger", "acquire",
    "acquisition", "takeover", "spin-off", "spinoff", "offering", "ceo",
    "export", "tariff", "sanction", "halt", "earnings", "short seller",
}

_WORD = re.compile(r"[a-z][a-z\-']*")


def lexicon_score(text: str) -> float:
    words = _WORD.findall(text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def event_keywords(text: str) -> list[str]:
    low = text.lower()
    return sorted(k for k in EVENT_KEYWORDS if re.search(rf"\b{re.escape(k)}\b", low))


def finbert_score(text: str, token: str, timeout: float = 15.0) -> float | None:
    url = "https://api-inference.huggingface.co/models/ProsusAI/finbert"
    try:
        r = requests.post(url, headers={"Authorization": f"Bearer {token}"},
                          json={"inputs": text[:500]}, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        rows = data[0] if data and isinstance(data[0], list) else data
        probs = {d["label"].lower(): float(d["score"]) for d in rows}
        return probs.get("positive", 0.0) - probs.get("negative", 0.0)
    except Exception:
        return None


def score(text: str) -> tuple[float, str]:
    """Return (score in [-1, 1], method)."""
    token = os.environ.get("HF_TOKEN")
    if token:
        s = finbert_score(text, token)
        if s is not None:
            return s, "finbert"
    return lexicon_score(text), "lexicon"
