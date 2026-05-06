from __future__ import annotations

import numpy as np

from .base import CustomDemodulator
from .registry import register_demodulator


@register_demodulator("example_linear_demod")
class ExampleLinearDemodulator(CustomDemodulator):
    """
    Example custom demodulator:
    - simple linear fit on mean spectrum
    - demonstrates how to return artifacts
    """

    name = "example_linear_demod"
    version = "0.1"
    description = "Example: linear fit on mean intensity."

    def identify(self, context):
        if context.spectra is None:
            return {"compatible": False, "reason": "spectra is None"}
        return {"compatible": True, "reason": "spectra available"}

    def guide(self) -> str:
        return (
            "将 spectra 视为二维数组 (n_samples, n_points)，"
            "计算均值后进行线性拟合，输出 predictions 与 metrics。"
        )

    def run(self, context):
        spectra = np.asarray(context.spectra)
        labels = np.asarray(context.labels)
        if spectra.ndim == 1:
            spectra = spectra.reshape(-1, 1)
        mean_feature = np.mean(spectra, axis=1)
        x = mean_feature.reshape(-1, 1)
        coef = np.linalg.lstsq(x, labels, rcond=None)[0]
        preds = (x @ coef).reshape(-1)
        mse = float(np.mean((preds - labels) ** 2))
        context.debug.info("custom demodulation finished", {"mse": mse})
        return {
            "features": mean_feature.reshape(-1, 1),
            "predictions": preds,
            "model": {"coef": coef.tolist()},
            "metrics": {"mse": mse},
        }

