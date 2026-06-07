"""Read project configuration from config.ini."""

from configparser import ConfigParser
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.ini"


def load_config(path: Optional[Path] = None) -> ConfigParser:
    resolved = path or CONFIG_PATH
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    parser = ConfigParser()
    parser.read(resolved, encoding="utf-8")
    return parser
