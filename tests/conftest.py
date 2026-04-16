"""Shared pytest fixtures for pipeline2 tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make `src` importable as a package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ontology import load_ontology


@pytest.fixture(scope="session")
def ontology() -> dict:
    """Load the project ontology once per session."""
    return load_ontology()
