from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional


class DebugRecorder:
    """
    Lightweight debug recorder for pipeline customization.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._events: List[Dict[str, Any]] = []

    def _add(self, level: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        if not self.enabled:
            return
        self._events.append(
            {
                "time": datetime.utcnow().isoformat() + "Z",
                "level": level,
                "message": message,
                "data": data or {},
            }
        )

    def info(self, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        self._add("INFO", message, data)

    def warn(self, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        self._add("WARN", message, data)

    def error(self, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        self._add("ERROR", message, data)

    def snapshot(self, name: str, payload: Dict[str, Any]) -> None:
        self._add("SNAPSHOT", name, payload)

    def to_dict(self) -> Dict[str, Any]:
        return {"events": list(self._events)}

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

