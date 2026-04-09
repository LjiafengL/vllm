#!/usr/bin/env python3
"""Setup script for vllm-ascend-disagg"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="vllm-ascend-disagg",
    version="0.1.0",
    description="Disaggregated inference server for Huawei Ascend NPU",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="vLLM Ascend Team",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "vllm>=0.13.0",
        "fastapi>=0.115.0",
        "uvicorn>=0.24.0",
        "pydantic>=2.12.0",
        "pyyaml>=6.0",
        "aiohttp>=3.9.0",
    ],
    extras_require={
        "redis": ["redis>=5.0.0"],
        "etcd": ["etcd3>=0.12.0"],
        "dev": [
            "pytest>=7.0.0",
            "pytest-asyncio>=0.21.0",
            "black>=23.0.0",
            "mypy>=1.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "vllm-ascend-disagg=vllm_ascend_disagg.api.router:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
)
