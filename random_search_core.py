from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

RESULT_PREFIX = "RESULT_JSON:"


@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    evaluator: Callable[[np.ndarray], np.ndarray]
    optimum_value: float
    optimum_point_builder: Callable[[int], np.ndarray]


def sphere(points: np.ndarray) -> np.ndarray:
    data = np.atleast_2d(np.asarray(points, dtype=float))
    return np.sum(data * data, axis=1)


def rastrigin(points: np.ndarray) -> np.ndarray:
    data = np.atleast_2d(np.asarray(points, dtype=float))
    dimensions = data.shape[1]
    return 10.0 * dimensions + np.sum(
        data * data - 10.0 * np.cos(2.0 * np.pi * data),
        axis=1,
    )


def ackley(points: np.ndarray) -> np.ndarray:
    data = np.atleast_2d(np.asarray(points, dtype=float))
    mean_square = np.mean(data * data, axis=1)
    mean_cosine = np.mean(np.cos(2.0 * np.pi * data), axis=1)
    return (
        -20.0 * np.exp(-0.2 * np.sqrt(mean_square))
        - np.exp(mean_cosine)
        + 20.0
        + np.e
    )


def rosenbrock(points: np.ndarray) -> np.ndarray:
    data = np.atleast_2d(np.asarray(points, dtype=float))
    if data.shape[1] == 1:
        return np.square(1.0 - data[:, 0])

    return np.sum(
        100.0 * np.square(data[:, 1:] - np.square(data[:, :-1]))
        + np.square(1.0 - data[:, :-1]),
        axis=1,
    )


OBJECTIVE_FUNCTIONS: dict[str, ObjectiveSpec] = {
    "ackley": ObjectiveSpec(
        name="ackley",
        evaluator=ackley,
        optimum_value=0.0,
        optimum_point_builder=lambda dimensions: np.zeros(dimensions, dtype=float),
    ),
    "rastrigin": ObjectiveSpec(
        name="rastrigin",
        evaluator=rastrigin,
        optimum_value=0.0,
        optimum_point_builder=lambda dimensions: np.zeros(dimensions, dtype=float),
    ),
    "rosenbrock": ObjectiveSpec(
        name="rosenbrock",
        evaluator=rosenbrock,
        optimum_value=0.0,
        optimum_point_builder=lambda dimensions: np.ones(dimensions, dtype=float),
    ),
    "sphere": ObjectiveSpec(
        name="sphere",
        evaluator=sphere,
        optimum_value=0.0,
        optimum_point_builder=lambda dimensions: np.zeros(dimensions, dtype=float),
    ),
}


def positive_int(raw_value: str) -> int:
    value = int(raw_value)
    if value <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return value


def validate_bounds(lower: float, upper: float) -> None:
    if lower >= upper:
        raise ValueError("--lower must be smaller than --upper.")


def build_argument_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--function",
        choices=sorted(OBJECTIVE_FUNCTIONS),
        default="rastrigin",
        help="Objective function to minimize.",
    )
    parser.add_argument(
        "--samples",
        type=positive_int,
        default=500_000,
        help="Total number of objective function evaluations.",
    )
    parser.add_argument(
        "--dimensions",
        type=positive_int,
        default=6,
        help="Number of dimensions in the search space.",
    )
    parser.add_argument(
        "--lower",
        type=float,
        default=-5.12,
        help="Lower bound for every dimension.",
    )
    parser.add_argument(
        "--upper",
        type=float,
        default=5.12,
        help="Upper bound for every dimension.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Base seed for the random number generator.",
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        default=25_000,
        help="Local batch size processed between progress reports.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable progress output.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the final result as JSON on the last line.",
    )
    return parser


def evaluate_objective(function_name: str, points: np.ndarray) -> np.ndarray:
    return OBJECTIVE_FUNCTIONS[function_name].evaluator(points)


def optimum_point(function_name: str, dimensions: int) -> np.ndarray:
    return OBJECTIVE_FUNCTIONS[function_name].optimum_point_builder(dimensions)


def distance_to_optimum_point(function_name: str, point: np.ndarray) -> float:
    reference_point = optimum_point(function_name, point.size)
    return float(np.linalg.norm(point - reference_point))


def sample_chunk_best(
    rng: np.random.Generator,
    sample_count: int,
    dimensions: int,
    lower: float,
    upper: float,
    function_name: str,
) -> tuple[float, np.ndarray]:
    if sample_count == 0:
        return float("inf"), np.zeros(dimensions, dtype=float)

    points = rng.uniform(lower, upper, size=(sample_count, dimensions))
    values = evaluate_objective(function_name, points)
    best_index = int(np.argmin(values))
    return float(values[best_index]), points[best_index].copy()


def block_low(rank: int, size: int, count: int) -> int:
    return (rank * count) // size


def block_high(rank: int, size: int, count: int) -> int:
    return block_low(rank + 1, size, count) - 1


def block_size(rank: int, size: int, count: int) -> int:
    high = block_high(rank, size, count)
    low = block_low(rank, size, count)
    return max(0, high - low + 1)


def format_point(point: np.ndarray) -> str:
    return "[" + ", ".join(f"{value:.6f}" for value in point) + "]"


def build_result_payload(
    algorithm: str,
    function_name: str,
    dimensions: int,
    samples: int,
    runtime_seconds: float,
    best_value: float,
    best_point: np.ndarray,
    ranks: int,
) -> dict[str, Any]:
    spec = OBJECTIVE_FUNCTIONS[function_name]
    return {
        "algorithm": algorithm,
        "function": spec.name,
        "dimensions": dimensions,
        "samples": samples,
        "runtime_seconds": float(runtime_seconds),
        "best_value": float(best_value),
        "optimum_value": float(spec.optimum_value),
        "objective_gap": float(best_value - spec.optimum_value),
        "distance_to_optimum_point": distance_to_optimum_point(function_name, best_point),
        "best_point": [float(value) for value in best_point],
        "ranks": ranks,
    }


def emit_result_json(payload: dict[str, Any]) -> None:
    print(f"{RESULT_PREFIX}{json.dumps(payload, sort_keys=True)}")