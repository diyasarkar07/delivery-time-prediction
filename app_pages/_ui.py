"""Small shared presentation helpers used by the DTPS pages."""

from __future__ import annotations

from datetime import datetime

import streamlit as st


def page_header(title: str, description: str) -> None:
    """Render a consistent page title plus one-line purpose statement."""
    st.title(title)
    st.caption(description)


def format_utc(timestamp: str) -> str:
    """Format an ISO-8601 UTC timestamp for readability."""
    if not timestamp:
        return "unknown"
    try:
        parsed = datetime.fromisoformat(str(timestamp))
    except ValueError:
        return str(timestamp)
    return parsed.strftime("%d %b %Y, %H:%M:%S UTC")


def chart_error(message: str) -> None:
    """Show a contained error panel so the rest of the page stays usable."""
    st.error(f"This visualisation could not be rendered. {message}")


LIMITATION_NOTICE = (
    "This estimate comes from a one-feature statistical model. It uses "
    "straight-line distance only and does not account for traffic, weather, "
    "vehicle type, order preparation time or road routing. It is an academic "
    "estimate, not a guaranteed real-world delivery ETA."
)
