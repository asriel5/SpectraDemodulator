# SpectraDemodulator

<div align="center">

[![Version](https://img.shields.io/badge/version-alpha--0.1.0-orange.svg)](https://github.com/asrielyang/SpectraDemodulator)
[![PyPI version](https://img.shields.io/pypi/v/spectra-demodulator.svg)](https://pypi.org/project/spectra-demodulator)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)

**面向 TFBG 等复杂光纤光谱的统一离线解调工具箱**

[English Documentation](README.md)

</div>

---

## 📖 项目简介

SpectraDemodulator 是一个强大的 Python 工具包，专门用于复杂光纤光谱数据的解调和分析，特别适用于倾斜光纤布拉格光栅（TFBG）及类似的光学传感应用。它提供了从数据加载到性能评估的完整处理流程。

### 主要功能

- 🔄 **灵活的 IO**：兼容多种仪器格式（OSA、OVA、IMON 等）
- 🔍 **双模式特征提取**：支持传统光谱分析和机器学习方法
- 📊 **智能映射**：多种模型选项的特征到标签回归
- 📈 **全面的指标**：灵敏度、品质因数（FOM）、稳定性分析等
- 📋 **可复现流程**：端到端离线处理，结果一致
- 📑 **自动报告**：可视化和性能报告生成
- 🔌 **插件系统**：可扩展架构，支持自定义解调方法

---

## 🚀 安装

### 本地安装（开发模式）

```bash
cd SpectraDemodulator
pip install -e .
```

### 依赖要求

- Python 3.8+
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- Matplotlib >= 3.4.0
- Pandas >= 1.3.0
- Scikit-learn >= 0.24.0

---

## ⚡ 快速开始

```python
from pathlib import Path
from spectra_demodulator import load_dataset, numeric_key, normalize_key, run_offline_pipeline

root = Path(__file__).resolve().parents[1]
data_root = root / "Data" / "原始光谱"
label_file = root / "Data" / "label.csv"

spectra, labels, meta, missing, wavelength = load_dataset(
    spectra_root=str(data_root),
    label_file=str(label_file),
    label_file_col="namew",
    label_col="label",
    key_mode="stem",
    key_func=lambda k: numeric_key(k, decimals=6),
    key_normalizer=normalize_key,
    fuzzy=True,
    file_mode="single",
    return_wavelength=True,
)

result = run_offline_pipeline(
    spectra,
    labels,
    preprocess_chain=[
        {"method": "clean", "params": {"nan_value": 0.0}},
        {"method": "normalize", "params": {"norm_method": "minmax"}},
    ],
    feature_method="traditional",
    traditional_feature_configs=[
        {
            "name": "spr_index",
            "method": "spr_envelope",
            "params": {"range_spec": {"start": 1500, "end": 3000, "unit": "index"}},
            "select": "index",
        }
    ],
    model_type="linear",
    report_output=str(root / "SpectraDemodulator" / "examples" / "report_out"),
    report_output_csv=str(root / "SpectraDemodulator" / "examples" / "report_out" / "features_report.csv"),
    meta=meta,
    wavelength=wavelength,
)
```

---

## 📚 文档

详细文档位于 `docs/` 目录：

- [IO 指南](docs/io_guide.md) - 数据加载与标签映射
- [Pipeline 指南](docs/pipeline_guide.md) - 端到端处理工作流
- [报告指南](docs/reports_guide.md) - 可视化与报告生成

## 💡 示例

查看 `examples/` 目录下的示例脚本：

- `io_flexible_demo.py` - 灵活的 IO 操作
- `traditional_pipeline_demo.py` - 传统特征提取流程
- `ml_pipeline_demo.py` - 基于机器学习的特征提取
- Jupyter 笔记本用于交互式探索

---

## 🏗️ 项目结构

```
SpectraDemodulator/
├── spectra_demodulator/
│   ├── io/              # 灵活的 IO 和标签映射
│   ├── preprocessing/   # 平滑、滤波、裁剪、归一化
│   ├── demodulation/    # 传统 + ML 特征、映射模型
│   ├── metrics/         # 灵敏度、FOM、稳定性计算
│   ├── pipeline/        # 端到端离线流程
│   ├── visualization/   # 报告生成和绘图
│   ├── analysis/        # 性能分析
│   ├── plugins/         # 可扩展的插件系统
│   └── utils/           # 工具函数
├── examples/            # 示例脚本和笔记本
├── docs/                # 文档
└── tests/               # 单元测试
```

---

## 🤝 贡献

欢迎贡献！请随时提交 Pull Request。

### 开发环境设置

```bash
pip install -e ".[dev]"
pytest
```

---

## 📄 许可证

本项目采用 MIT 许可证 - 详情请参阅 [LICENSE](LICENSE) 文件。

---

## 👤 作者

**Shenqi Yang** - [asrielyang](https://github.com/asrielyang)

邮箱：yangshenqi@mail.dlut.edu.cn

---

## 📊 引用

如果您在研究中使用此包，请考虑引用它。

---

## 🔮 未来展望

我们正在积极扩展 SpectraDemodulator，以支持更多先进的光谱解调任务。即将推出的功能包括：

- 🚀 **OFDR 解调**：光频域反射计分析，用于分布式传感
- 📡 **OTDR 解调**：光时域反射计，用于光纤表征和故障检测
- 🎯 **更多光谱类型**：支持更多光纤传感配置
- 🔧 **增强的预处理**：先进的降噪和基线校正算法
- 🤖 **深度学习集成**：用于特征提取的最先进神经网络模型

敬请关注更新，欢迎提交功能请求！
