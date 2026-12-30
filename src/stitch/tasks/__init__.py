"""One module per environment; `base` describes what they have in common."""
from importlib import import_module


def make_task(config, library, training):
    """training=True adds shaping and curriculum; evaluation uses the plain task."""
    return import_module(f".{config.env}", __name__).Task(config, library, training)
