from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

from fastapi import HTTPException, status

from app.config import get_settings


@dataclass
class UsageTracker:
    """
    Tracks token usage per user per day, in-memory.

    In production this belongs in Redis (INCR with a daily-expiring key)
    or a Postgres table, so it survives restarts and works across multiple
    app instances. Interface is intentionally tiny so swapping the backing
    store later is a one-file change.
    """

    _usage: dict[tuple[str, date], int] = field(default_factory=lambda: defaultdict(int))

    def record(self, user_id: str, total_tokens: int) -> int:
        key = (user_id, date.today())
        self._usage[key] += total_tokens
        return self._usage[key]

    def get_today_usage(self, user_id: str) -> int:
        return self._usage.get((user_id, date.today()), 0)

    def check_budget(self, user_id: str) -> None:
        settings = get_settings()
        used = self.get_today_usage(user_id)
        if used >= settings.daily_token_budget_per_user:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Daily token budget exceeded ({used}/"
                    f"{settings.daily_token_budget_per_user} tokens used today)."
                ),
            )


_tracker = UsageTracker()


def get_usage_tracker() -> UsageTracker:
    return _tracker
