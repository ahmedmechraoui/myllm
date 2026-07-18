"""
Setup script for the `myllm` package.

Install in editable mode from the project root:
    pip install -e .

The actual package lives in ``myllm/`` so the importable name is ``myllm``.
Heavy optional dependencies (matplotlib, fastapi, uvicorn) are NOT required
to import the package; they are imported lazily where used.
"""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import find_packages, setup


def _read(name: str) -> str:
    here = Path(__file__).resolve().parent
    p = here / name
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8")


setup(
    name="myllm",
    version="1.0.0",
    description="A small, educational, from-scratch decoder-only LLM ecosystem in Python.",
    long_description=_read("README.md"),
    long_description_content_type="text/markdown",
    author="Ahmed Mechraoui",
    author_email="ahmed.mechraoui@example.com",
    maintainer="Ahmed Mechraoui",
    url="https://github.com/ahmedmechraoui/myLLM",
    license="MIT",
    python_requires=">=3.10",
    packages=find_packages(include=["myllm", "myllm.*"]),
    install_requires=[
        # Keep this list minimal — extras are imported lazily.
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "regex>=2023.5.5",
        "requests>=2.31.0",
    ],
    extras_require={
        "train": ["torch>=2.1.0", "matplotlib>=3.7.0"],
        "serve": ["fastapi>=0.110.0", "uvicorn>=0.27.0"],
        "all": ["torch>=2.1.0", "matplotlib>=3.7.0", "fastapi>=0.110.0", "uvicorn>=0.27.0"],
    },
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
