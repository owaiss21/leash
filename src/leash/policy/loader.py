"""Load and validate policy files."""

from __future__ import annotations

from pathlib import Path

from leash.config import ConfigError, load_model
from leash.policy.schema import Policy


def load_policy(path: Path) -> Policy:
    """Load ``path`` into a :class:`Policy`, raising :class:`ConfigError` with readable errors."""
    try:
        return load_model(Policy, path)
    except ConfigError as exc:
        raise ConfigError(f"invalid policy file\n{exc}") from exc
