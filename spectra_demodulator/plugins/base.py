from __future__ import annotations

from typing import Any, Dict, Optional

from .context import PipelineContext
from .debug import DebugRecorder


class CustomDemodulator:
    """
    Base interface for user-defined demodulation programs.
    """

    name = "custom_demodulator"
    version = "0.1"
    description = "User-defined demodulation adapter."

    def __init__(self, params: Optional[Dict[str, Any]] = None, debug: Optional[DebugRecorder] = None):
        self.params = params or {}
        self.debug = debug or DebugRecorder(enabled=False)

    def identify(self, context: PipelineContext) -> Dict[str, Any]:
        """
        Return compatibility information.
        """
        return {"compatible": True, "reason": "No constraints."}

    def guide(self) -> str:
        """
        Return guidance for integrating this demodulator.
        """
        return "Implement run(context) and return artifacts."

    def run(self, context: PipelineContext) -> Dict[str, Any]:
        """
        Execute custom demodulation. Override in subclasses.
        """
        raise NotImplementedError("CustomDemodulator.run must be implemented by user.")

    def debug_info(self) -> Dict[str, Any]:
        return {"name": self.name, "version": self.version, "params": self.params}


class FunctionDemodulator(CustomDemodulator):
    """
    Adapter for a user-supplied function.
    """

    def __init__(self, func, params: Optional[Dict[str, Any]] = None, debug: Optional[DebugRecorder] = None):
        super().__init__(params=params, debug=debug)
        self.func = func
        self.name = getattr(func, "__name__", "custom_function")

    def run(self, context: PipelineContext) -> Dict[str, Any]:
        return self.func(context)

