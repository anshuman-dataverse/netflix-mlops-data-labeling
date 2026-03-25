"""
config.py — Configuration loader for the Netflix Data Labeling Lab
Author: Anshuman Singh
Purpose: Centralised configuration management using YAML
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Project root is two levels up from this file (src/config.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load project configuration from a YAML file.

    Parameters
    ----------
    config_path : str, optional
        Path to the config file. Defaults to ``config.yaml`` at the project root.

    Returns
    -------
    dict
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", config_path)
    return cfg


def resolve_path(relative_path: str) -> Path:
    """
    Resolve a path relative to the project root.

    Parameters
    ----------
    relative_path : str
        Path string relative to the project root directory.

    Returns
    -------
    pathlib.Path
        Absolute resolved path.
    """
    return (PROJECT_ROOT / relative_path).resolve()


def setup_logging(cfg: Optional[Dict[str, Any]] = None) -> None:
    """
    Configure the root logger using settings from the config dictionary.

    Parameters
    ----------
    cfg : dict, optional
        Full configuration dictionary. If *None*, uses sensible defaults.
    """
    log_cfg = (cfg or {}).get("logging", {})
    level = log_cfg.get("level", "INFO")
    fmt = log_cfg.get("format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    log_file = log_cfg.get("log_file")

    handlers = [logging.StreamHandler()]

    if log_file:
        log_path = resolve_path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_path)))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        handlers=handlers,
        force=True,
    )
    logging.getLogger(__name__).info("Logging configured — level=%s", level)
