"""Actual batch calls and examples; counts do not imply equal compute."""
from dataclasses import dataclass


@dataclass
class Cost:
    steps: int = 0
    model_calls: int = 0
    model_examples: int = 0
    oracle_calls: int = 0
    oracle_examples: int = 0
    oracle_linear_solves: int = 0
    projection_calls: int = 0
    projection_examples: int = 0
    projection_linear_solves: int = 0
    failed_solves: int = 0
    normal_draws: int = 0  # scalar standard normals, including discarded last epsilon
    sweeps: int = 0  # complete population sweeps
    sweep_examples: int = 0
    family_projection_calls: int = 0
    family_projection_examples: int = 0
    residual_calls: int = 0
    residual_examples: int = 0
    extrapolation_calls: int = 0
    extrapolation_examples: int = 0
    exhausted_projection_examples: int = 0
    vjps: int = 0
    jvps: int = 0
    wall_seconds: float = 0.0
