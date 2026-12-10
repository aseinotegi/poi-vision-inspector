"""The file of recorded answers the replay provider plays back."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_answers(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
