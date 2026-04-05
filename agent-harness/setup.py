"""Setup for cli-anything-warp."""

from setuptools import setup, find_namespace_packages

setup(
    name="cli-anything-warp",
    version="1.0.0",
    description="CLI harness for NVIDIA Warp — exposes Warp's Python API for AI agents and automation",
    author="cli-anything",
    python_requires=">=3.10",
    packages=find_namespace_packages(include=["cli_anything.*"]),
    package_data={
        "cli_anything.warp": ["skills/*.md"],
    },
    install_requires=[
        "click>=8.0",
        "warp-lang",
    ],
    extras_require={
        "repl": ["prompt_toolkit>=3.0"],
        "dev": ["pytest"],
    },
    entry_points={
        "console_scripts": [
            "cli-anything-warp=cli_anything.warp.warp_cli:main",
        ],
    },
)
