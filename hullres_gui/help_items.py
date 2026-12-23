"""Backward-compatible facade re-exporting card help data from :mod:`hullres_gui.help_data`."""

from __future__ import annotations

from .help_data import (
    CARD_TOPIC,
    ITEMS,
    RESULTS_STUDY_CARD_TOPIC,
    RESULTS_STUDY_ITEMS,
    RUN_CARD_TOPIC,
    RUN_ITEMS,
    SETUP_CARD_TOPIC,
    SETUP_ITEMS,
)

__all__ = [
    "CARD_TOPIC",
    "ITEMS",
    "SETUP_CARD_TOPIC",
    "SETUP_ITEMS",
    "RUN_CARD_TOPIC",
    "RUN_ITEMS",
    "RESULTS_STUDY_CARD_TOPIC",
    "RESULTS_STUDY_ITEMS",
]
