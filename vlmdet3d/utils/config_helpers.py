"""Helpers used by training config files.

Defined in a stable importable module (not inside the config .py itself) so
that any function references captured into ``gpc.config`` remain picklable
when checkpoints serialize the full config via ``torch.save``.
"""
import os


def env_bool(name, default=False):
    """Parse a 'true'/'false' env var to bool. Empty/missing -> ``default``."""
    raw = os.environ.get(name, '').strip().lower()
    if raw == '':
        return default
    return raw in ('1', 'true', 'yes', 'y', 'on')


def env_float_tuple(name, default):
    """Parse a comma-separated environment variable into a non-empty float tuple."""
    raw = os.environ.get(name, default)
    values = tuple(float(item.strip()) for item in raw.split(',') if item.strip())
    if not values:
        raise ValueError(f"{name} must contain at least one numeric value")
    return values
