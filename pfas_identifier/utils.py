"""Utility functions for the PFAS identifier."""

from __future__ import annotations

import re
from typing import List, Optional


def clean_compound_name(name: str) -> str:
    """Normalize a compound name for display and matching.

    Args:
        name: Raw compound name.

    Returns:
        Cleaned name.
    """
    name = name.strip()
    name = re.sub(r"_+", " ", name)
    return name


def format_ppm_list(ppm_values: List[float], decimals: int = 1) -> str:
    """Format a list of ppm values for display.

    Args:
        ppm_values: Chemical shift values.
        decimals: Number of decimal places.

    Returns:
        Formatted string like "-81.5, -119.3, -122.3".
    """
    return ", ".join(f"{p:.{decimals}f}" for p in ppm_values)


def format_score_bar(score: float, width: int = 20) -> str:
    """Create a text-based progress bar for a score.

    Args:
        score: Value between 0.0 and 1.0.
        width: Width of the bar in characters.

    Returns:
        Bar string like "[################....] 45%".
    """
    filled = int(score * width)
    bar = "#" * filled + "." * (width - filled)
    return f"[{bar}] {score * 100:.0f}%"
