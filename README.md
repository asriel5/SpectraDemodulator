# SpectraDemodulator

<div align="center">

[![Version](https://img.shields.io/badge/version-alpha--0.1.0-orange.svg)](https://github.com/asrielyang/SpectraDemodulator)
[![PyPI version](https://img.shields.io/pypi/v/spectra-demodulator.svg)](https://pypi.org/project/spectra-demodulator)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)

**Unified offline demodulation toolkit for complex fiber spectra (TFBG, OSA/OVA/IMON, etc.)**

[中文文档](README_CN.md)

</div>

---

## 📖 Overview

SpectraDemodulator is a powerful Python toolkit designed for demodulating and analyzing complex fiber spectral data, particularly for Tilted Fiber Bragg Gratings (TFBG) and similar optical sensing applications. It provides a comprehensive pipeline from data loading to performance evaluation.

### Key Features

- 🔄 **Flexible IO**: Seamless compatibility with multiple instrument formats (OSA, OVA, IMON, etc.)
- 🔍 **Dual Feature Extraction**: Both traditional spectral analysis and machine learning-based methods
- 📊 **Intelligent Mapping**: Feature-to-label regression with multiple model options
- 📈 **Comprehensive Metrics**: Sensitivity, Figure of Merit (FOM), stability analysis, and more
- 📋 **Reproducible Pipeline**: End-to-end offline processing for consistent results
- 📑 **Auto-generated Reports**: Visualization and performance report generation
- 🔌 **Plugin System**: Extensible architecture for custom demodulation methods

---

## 🚀 Installation

### Local Installation (Development)

```bash
cd SpectraDemodulator
pip install -e .
```

### Requirements

- Python 3.8+
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- Matplotlib >= 3.4.0
- Pandas >= 1.3.0
- Scikit-learn >= 0.24.0

---

## ⚡ Quick Start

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

## 📚 Documentation

Detailed documentation is available in the `docs/` directory:

- [IO Guide](docs/io_guide.md) - Data loading and label mapping
- [Pipeline Guide](docs/pipeline_guide.md) - End-to-end processing workflow
- [Reports Guide](docs/reports_guide.md) - Visualization and report generation

## 💡 Examples

Check out the example scripts in `examples/`:

- `io_flexible_demo.py` - Flexible IO operations
- `traditional_pipeline_demo.py` - Traditional feature extraction pipeline
- `ml_pipeline_demo.py` - Machine learning-based feature extraction
- Jupyter notebooks for interactive exploration

---

## 🏗️ Package Structure

```
SpectraDemodulator/
├── spectra_demodulator/
│   ├── io/              # Flexible IO and label mapping
│   ├── preprocessing/   # Smoothing, filtering, cropping, normalization
│   ├── demodulation/    # Traditional + ML features, mapping models
│   ├── metrics/         # Sensitivity, FOM, stability calculations
│   ├── pipeline/        # End-to-end offline pipeline
│   ├── visualization/   # Report generation and plotting
│   ├── analysis/        # Performance analysis
│   ├── plugins/         # Extensible plugin system
│   └── utils/           # Utility functions
├── examples/            # Example scripts and notebooks
├── docs/                # Documentation
└── tests/               # Unit tests
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup

```bash
pip install -e ".[dev]"
pytest
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Shenqi Yang** - [asrielyang](https://github.com/asrielyang)

Email: yangshenqi@mail.dlut.edu.cn

---

## 📊 Citing

If you use this package in your research, please consider citing it.

---

## 🔮 Future Plans

We are actively working on expanding SpectraDemodulator to support more advanced spectral demodulation tasks. Upcoming features include:

- 🚀 **OFDR Demodulation**: Optical Frequency Domain Reflectometry analysis for distributed sensing
- 📡 **OTDR Demodulation**: Optical Time Domain Reflectometry for fiber characterization and fault detection
- 🎯 **Additional Spectral Types**: Support for more fiber optic sensing configurations
- 🔧 **Enhanced Preprocessing**: Advanced noise reduction and baseline correction algorithms
- 🤖 **Deep Learning Integration**: State-of-the-art neural network models for feature extraction

Stay tuned for updates and feel free to submit feature requests!
