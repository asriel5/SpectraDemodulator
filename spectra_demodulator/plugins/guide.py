from __future__ import annotations

from typing import Dict, List


def build_basic_guide() -> str:
    steps = [
        "1) 准备 spectra/labels，确保样本数一致。",
        "2) 实现 CustomDemodulator.run(context) 或传入函数。",
        "3) 返回 predictions/metrics 等关键结果。",
        "4) 通过 run_offline_pipeline 接入并调试。",
    ]
    return "\n".join(steps)


def format_capabilities(items: List[str]) -> str:
    return "支持能力：\n" + "\n".join(f"- {item}" for item in items)


def default_capabilities() -> List[str]:
    return [
        "兼容性识别（identify）",
        "接入指引（guide）",
        "调试记录（DebugRecorder）",
        "结果回传（features/predictions/metrics）",
    ]


def guide_package() -> Dict[str, str]:
    return {
        "title": "自定义解调接入指南",
        "steps": build_basic_guide(),
        "capabilities": format_capabilities(default_capabilities()),
    }

