from pathlib import Path

from setuptools import find_packages, setup


setup(
    name="SpectraDemodulator",
    version="0.2.6",
    description="A Python package for comb-like spectral data demodulation and analysis",
    author="Shenqi Yang",
    author_email="yangshenqi@mail.dlut.edu.cn",
    url="https://github.com/asrielyang",
    long_description=Path("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "pandas>=1.3.0",
        "scikit-learn>=0.24.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)
