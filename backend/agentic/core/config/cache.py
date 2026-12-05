"""Configuration file loading and mtime caching."""

import logging
import os
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")

_config_cache: Optional[dict] = None
_config_mtime: Optional[float] = None


def clear_config_cache() -> None:
    """Invalidate cached config (tests or hot reload)."""
    global _config_cache, _config_mtime
    _config_cache = None
    _config_mtime = None


def load_config() -> dict:
    """
    Load and parse the config.yaml file.

    Returns:
        Dictionary containing parsed YAML configuration, or empty dict if file not found
    """
    global _config_cache, _config_mtime
    import agentic.core.config as _cfg

    if not _cfg.os.path.exists(CONFIG_PATH):
        logger.error(f"Configuration file not found at {CONFIG_PATH}. Using default empty configuration.")
        raise FileNotFoundError("Configuration file not found")

    try:
        mtime = _cfg.os.path.getmtime(CONFIG_PATH)
    except OSError as e:
        logger.error(f"Failed to stat config.yaml: {e}")
        raise RuntimeError("Failed to load configuration") from e

    if _config_cache is not None and _config_mtime == mtime:
        return _config_cache

    logger.debug("Loading configuration from %s", CONFIG_PATH)
    try:
        with _cfg.open(CONFIG_PATH, "r", encoding="utf-8") as f:
            parsed = yaml.safe_load(f) or {}
    except Exception as e:
        logger.error(f"Failed to parse config.yaml: {e}")
        raise RuntimeError("Failed to load configuration") from e

    _config_cache = parsed
    _config_mtime = mtime
    return _config_cache
