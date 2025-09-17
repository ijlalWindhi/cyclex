from __future__ import annotations

import re
from typing import Optional
from datetime import datetime

def parse_timestamp_info(timestamp_str: str) -> Optional[datetime]:
    """
    Parse timestamp_info string to extract date components.
    Expected format: 'Aug 02 2024 05:40:00'
    Returns datetime object or None if parsing fails.
    """
    if not timestamp_str:
        return None

    try:
        cleaned_str = re.sub(r'\s+', ' ', timestamp_str.strip())
        pattern = r'([A-Za-z]{3})\s+(\d{1,2})\s+(\d{4})\s+(\d{1,2}):(\d{1,2}):(\d{1,2})'
        match = re.search(pattern, cleaned_str)

        if match:
            month_str, day, year, hour, minute, second = match.groups()
            month_map = {
                'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
            }
            month = month_map.get(month_str[:3].capitalize())
            if month:
                return datetime(
                    year=int(year),
                    month=month,
                    day=int(day),
                    hour=int(hour),
                    minute=int(minute),
                    second=int(second)
                )
    except (ValueError, AttributeError):
        return None

    return None

def format_timestamp_for_display(timestamp_str: str) -> Optional[str]:
    """
    Format timestamp_info → 'DD-MM-YYYY HH:MM'
    """
    parsed_dt = parse_timestamp_info(timestamp_str)
    if parsed_dt:
        return parsed_dt.strftime("%d-%m-%Y %H:%M")
    return timestamp_str

def format_size(size_in_bytes: int) -> str:
    """
    Human-readable file size.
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
