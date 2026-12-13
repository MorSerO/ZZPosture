"""Paths and constants."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POINTS = 69


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
