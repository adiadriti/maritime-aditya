#!/usr/bin/env python3
"""Canonical v0.39.0 Client Showcase Pitch Deck builder (100% Light Studio, Customer-Benefit Focus)."""
from __future__ import annotations

import argparse
from pathlib import Path

from tools.build_v038_client_showcase_deck import WDB, build

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pptx")
    ap.add_argument("--out", type=Path, default=WDB / "Adriti_Maritime_Studio_v0.39.0_Client_Showcase")
    build(ap.parse_args().out)
