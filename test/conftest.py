"""Shared pytest options and a headless matplotlib backend for every test process."""

import os

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--record",
        action="store_true",
        help="Rewrite the golden pipeline contract instead of verifying it.",
    )
