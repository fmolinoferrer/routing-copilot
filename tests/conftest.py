import pytest


def pytest_addoption(parser):
    parser.addoption("--llm", action="store_true",
                     help="also run tests that call the real language model (costs API credits)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--llm"):
        return
    skip = pytest.mark.skip(reason="calls the real model; run with --llm")
    for item in items:
        if "llm" in item.keywords:
            item.add_marker(skip)
