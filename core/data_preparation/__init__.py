"""Rebuild benchmark supervision and evaluation inputs from raw annotations."""

from .benchmark import build_benchmark_inputs, materialize, verify_build

__all__ = ['build_benchmark_inputs', 'materialize', 'verify_build']
