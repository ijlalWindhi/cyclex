from __future__ import annotations

import re
from typing import Optional, Iterable
from datetime import datetime
from zoneinfo import ZoneInfo

from app.utils.logger import get_logger

JAKARTA = ZoneInfo("Asia/Jakarta")
logger = get_logger(__name__)

# Common incoming datetime string patterns we tolerate in format_time_for_display
# (Ordered by specificity)
_TIME_PATTERNS: Iterable[str] = (
    "%Y-%m-%d %H:%M:%S.%f %z",  # e.g., 2025-09-18 20:30:18.182 +0700
    "%Y-%m-%d %H:%M:%S %z",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
)


def parse_timestamp_info(timestamp_str: str) -> Optional[datetime]:
    """
    Purpose: Parse a compact 'timestamp_info' string and extract a datetime.
    Expected example: 'Aug 02 2024 05:40:00'
    Returns:
      - naive datetime on success (kept to preserve previous behavior)
      - None on failure
    """
    if not timestamp_str:
        return None

    try:
        cleaned = re.sub(r"\s+", " ", timestamp_str.strip())
        # Month (3 letters), DD, YYYY, HH:MM:SS (tolerant on spaces)
        m = re.search(
            r"([A-Za-z]{3})\s+(\d{1,2})\s+(\d{4})\s+(\d{1,2}):(\d{1,2}):(\d{1,2})",
            cleaned,
        )
        if not m:
            return None

        month_str, day, year, hour, minute, second = m.groups()
        month_map = {
            "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
            "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
        }
        month = month_map.get(month_str[:3].upper())
        if not month:
            return None

        return datetime(
            year=int(year),
            month=month,
            day=int(day),
            hour=int(hour),
            minute=int(minute),
            second=int(second),
        )
    except (ValueError, AttributeError) as exc:
        logger.debug("parse_timestamp_info failed for %r: %s", timestamp_str, exc)
        return None


def format_timestamp_for_display(timestamp_str: str) -> Optional[str]:
    """
    Purpose: Convert `timestamp_info` string to 'DD-MM-YYYY HH:MM'.
    Behavior:
      - On success: returns formatted string.
      - On failure: returns the original input string (kept for compatibility).
    """
    dt = parse_timestamp_info(timestamp_str)
    if dt:
        return dt.strftime("%d-%m-%Y %H:%M")
    return timestamp_str


def format_time_for_display(value, *, fmt: str = "%d-%m-%Y %H:%M") -> str:
    """
    Purpose: Format a datetime (or datetime-like string) for display in Jakarta time.
    Args:
      value: datetime or string. If string, tries multiple common patterns.
      fmt: strftime format (default: dd-mm-yyyy hh:mm). Use %M for minutes, %S for seconds.
    Behavior:
      - If `value` is naive (no tz), assume Asia/Jakarta.
      - Converts to Asia/Jakarta timezone before formatting.
      - If parsing a string fails, return the original string.
    """
    if isinstance(value, datetime):
        dt = value
    else:
        s = str(value).strip()
        dt = None
        for pattern in _TIME_PATTERNS:
            try:
                dt = datetime.strptime(s, pattern)
                break
            except ValueError:
                continue
        if dt is None:
            # Best-effort: leave as-is rather than raising
            return s

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=JAKARTA)

    dt_local = dt.astimezone(JAKARTA)
    return dt_local.strftime(fmt)


def format_size(size_in_bytes: int) -> str:
    """
    Purpose: Produce a human-readable file size string.
    Examples: '532 B', '1.2 KB', '10.5 MB', '2.0 GB'
    """
    if size_in_bytes < 1024:
        return f"{size_in_bytes} B"

    size_kb = size_in_bytes / 1024
    if size_kb < 1024:
        return f"{size_kb:.1f} KB"

    size_mb = size_kb / 1024
    if size_mb < 1024:
        return f"{size_mb:.1f} MB"

    size_gb = size_mb / 1024
    return f"{size_gb:.1f} GB"
