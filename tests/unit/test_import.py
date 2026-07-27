"""Smoke test: the package installs and exposes its version."""

import forest_acoustics


def test_import_and_version() -> None:
    assert forest_acoustics.__version__ == "0.1.0"
