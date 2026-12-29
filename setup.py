"""Build metadata for the standalone CANNKernelBench package."""

from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="kernel",
    version="1.0.0",
    description="Reference operators and backend adapters for CANNKernelBench",
    long_description=Path("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["kernel", "kernel.*"]),
    python_requires=">=3.10",
    include_package_data=True,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.12",
    ],
)
