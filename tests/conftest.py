"""Skip optional simulator tests when their dependencies are unavailable."""
import importlib.util

import pytest


def pytest_collection_modifyitems(items):
    available = all(importlib.util.find_spec(name) is not None for name in ("metaworld", "mujoco"))
    if not available:
        skip = pytest.mark.skip(reason="sim extras are not installed")
        for item in items:
            if "sim" in item.keywords:
                item.add_marker(skip)
