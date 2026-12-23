"""Help content for the '?' button of every card, split by workflow area."""

from __future__ import annotations

from .blade_cards import BLADE_CARD_TOPIC, BLADE_ITEMS
from .results_study_cards import RESULTS_STUDY_CARD_TOPIC, RESULTS_STUDY_ITEMS
from .run_cards import RUN_CARD_TOPIC, RUN_ITEMS
from .setup_cards import SETUP_CARD_TOPIC, SETUP_ITEMS

CARD_TOPIC: dict[str, str] = {
    **SETUP_CARD_TOPIC,
    **RUN_CARD_TOPIC,
    **RESULTS_STUDY_CARD_TOPIC,
    **BLADE_CARD_TOPIC,
}

ITEMS: dict[str, list[tuple[str, str, str]]] = {
    **SETUP_ITEMS,
    **RUN_ITEMS,
    **RESULTS_STUDY_ITEMS,
    **BLADE_ITEMS,
}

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
