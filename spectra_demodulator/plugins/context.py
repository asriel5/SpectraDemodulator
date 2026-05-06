from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class PipelineContext:
    """
    Shared context for custom demodulators.

    This object is passed to user-defined programs so they can:
    - access input data (spectra/labels/meta/wavelength)
    - read pipeline configuration
    - record debug information
    - return artifacts (features/predictions/model/etc.)
    """

    spectra: Any
    labels: Any
    meta: Optional[list] = None
    wavelength: Any = None
    config: Dict[str, Any] = field(default_factory=dict)
    debug: Any = None
    artifacts: Dict[str, Any] = field(default_factory=dict)

    def set_artifact(self, key: str, value: Any) -> None:
        self.artifacts[key] = value

    def get_artifact(self, key: str, default: Any = None) -> Any:
        return self.artifacts.get(key, default)

