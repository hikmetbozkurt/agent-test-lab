"""Versioned input splits for the observation study."""

from hashlib import sha256
import json
from pathlib import Path

PATH = Path(__file__).with_suffix(".json")


def read_protocol():
    raw = PATH.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()
