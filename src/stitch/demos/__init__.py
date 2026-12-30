"""Read the demonstrations of an environment into the common format of `format.Demos`."""
from importlib import import_module


def load_demos(config):
    """Load the data set of `config.env`; the environment's packages are imported only here."""
    return import_module(f".{config.env}", __name__).load(config.demos)
