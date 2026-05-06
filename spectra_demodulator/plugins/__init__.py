from .base import CustomDemodulator, FunctionDemodulator
from .context import PipelineContext
from .debug import DebugRecorder
from .registry import get_demodulator, list_demodulators, register_demodulator
from .samples import ExampleLinearDemodulator
from .guide import build_basic_guide, default_capabilities, format_capabilities, guide_package
from .validators import (
    auto_cast_float,
    check_monotonic,
    check_nan_inf,
    ensure_1d,
    ensure_2d,
    enforce_finite,
    safe_slice,
    summarize_array,
    validate_inputs,
    validate_shapes,
    validate_wavelength,
)

__all__ = [
    "CustomDemodulator",
    "FunctionDemodulator",
    "PipelineContext",
    "DebugRecorder",
    "register_demodulator",
    "get_demodulator",
    "list_demodulators",
    "ExampleLinearDemodulator",
    "build_basic_guide",
    "default_capabilities",
    "format_capabilities",
    "guide_package",
    "auto_cast_float",
    "check_monotonic",
    "check_nan_inf",
    "ensure_1d",
    "ensure_2d",
    "enforce_finite",
    "safe_slice",
    "summarize_array",
    "validate_inputs",
    "validate_shapes",
    "validate_wavelength",
]
