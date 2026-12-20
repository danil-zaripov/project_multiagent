"""Shared live-client request window and persistent daily token reservations."""

import logging
import math
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

progress = logging.getLogger("project_multiagent.progress")


class DailyBudgetExhausted(RuntimeError):
    """The next request would exceed the configured daily token allowance."""


class RetryableRequest(RuntimeError):
    retryable = True


def estimate_prompt_tokens(messages):
    """Approximate JSON-heavy prompts using two UTF-8 bytes per token and framing overhead."""
    byte_count = sum(len(message["content"].encode("utf-8")) for message in messages)
    return math.ceil(byte_count / 2) + 32


class BudgetedClient:
    def __init__(self, client, ledger, *, requests=None, window=60, daily_tokens=2_000_000,
                 reset_hour_utc=0, clock=time.time, sleep=time.sleep):
        if requests is None:
            configured_rpm = getattr(getattr(client, "cfg", None), "rpm", 0)
            if configured_rpm < 0:
                raise ValueError("LLM_RPM must be zero or a positive integer.")
            requests = configured_rpm or 9
        if requests < 1:
            raise ValueError("The shared request limit must be positive.")
        self.client = client
        self.ledger = Path(ledger)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.requests, self.window, self.daily_tokens = requests, window, daily_tokens
        self.reset_hour_utc, self.clock, self.sleep = reset_hour_utc, clock, sleep
        with closing(self.connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (at REAL, day TEXT, tokens INTEGER)")

    def connect(self):
        return sqlite3.connect(self.ledger, timeout=30)

    def reserve(self, tokens):
        while True:
            now = self.clock()
            day = (datetime.fromtimestamp(now, timezone.utc) - timedelta(hours=self.reset_hour_utc)).date().isoformat()
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                recent = db.execute("SELECT at FROM usage WHERE at > ? ORDER BY at",
                                    (now - self.window,)).fetchall()
                used = db.execute("SELECT COALESCE(SUM(tokens), 0) FROM usage WHERE day = ?", (day,)).fetchone()[0]
                if used + tokens > self.daily_tokens:
                    raise DailyBudgetExhausted("daily token budget exhausted")
                if len(recent) < self.requests:
                    return db.execute("INSERT INTO usage VALUES (?, ?, ?)", (now, day, tokens)).lastrowid
                delay = recent[-self.requests][0] + self.window - now
            progress.info("    Waiting %.1fs for the shared request limit", delay)
            self.sleep(max(.001, delay))

    def wait(self, delay):
        self.sleep(delay)

    def chat(self, messages, *, max_tokens):
        estimated = estimate_prompt_tokens(messages)
        request = self.reserve(estimated + max_tokens)
        try:
            reply = self.client.chat(messages, max_tokens=max_tokens)
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            if status in {408, 429, 500, 502, 503, 504} or isinstance(exc, TimeoutError):
                delay = getattr(response, "headers", {}).get("Retry-After")
                if delay and delay.replace(".", "", 1).isdigit():
                    self.sleep(float(delay))
                raise RetryableRequest("transient provider failure") from exc
            raise
        with closing(self.connect()) as db, db:
            db.execute("UPDATE usage SET tokens = ? WHERE rowid = ?", (reply.usage.total_tokens, request))
        return reply
