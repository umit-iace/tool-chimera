"""
Test configuration.

Tests marked with ``@pytest.mark.slow`` (long running reduction tests,
benchmarks, ...) are skipped by default and only executed if pytest is called
with ``--runslow`` (as done by the CI).
"""
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False,
        help="also run the tests marked as slow",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: long running test, only executed with --runslow"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="slow test, run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
