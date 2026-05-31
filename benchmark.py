from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from random_search_core import (
    RESULT_PREFIX,
    OBJECTIVE_FUNCTIONS,
    nonnegative_int,
    positive_float,
    positive_int,
    validate_bounds,
)


def resolve_launcher(launcher: str) -> str | None:
    resolved = shutil.which(launcher)
    if resolved is not None:
        return resolved

    launcher_path = Path(launcher)
    if launcher_path.exists():
        return str(launcher_path)

    if os.name != "nt" or launcher_path.parent != Path("."):
        return None

    candidates = [
        Path(r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"),
        Path(r"C:\Program Files\MPICH\bin\mpiexec.exe"),
        Path(r"C:\Program Files\Intel\oneAPI\mpi\latest\bin\mpiexec.exe"),
        Path(r"C:\Program Files (x86)\Microsoft SDKs\MPI\Bin\mpiexec.exe"),
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None


def ensure_mpi4py_available(python_executable: str) -> None:
    completed = subprocess.run(
        [python_executable, "-c", "import mpi4py"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        return

    stderr = completed.stderr.strip() or completed.stdout.strip()
    raise RuntimeError(
        f"Python interpreter '{python_executable}' cannot import mpi4py. "
        f"Install it in that environment with '{python_executable} -m pip install mpi4py'.\n"
        f"Details:\n{stderr}"
    )


def prepare_benchmark_args(args: argparse.Namespace) -> argparse.Namespace:
    args.process_counts = sorted(set(args.process_counts))
    if 1 not in args.process_counts:
        raise ValueError("--process-counts must include 1 to compute speedup.")

    validate_bounds(args.lower, args.upper)

    if any(process_count > 1 for process_count in args.process_counts):
        resolved_launcher = resolve_launcher(args.launcher)
        if resolved_launcher is None:
            raise ValueError(
                f"MPI launcher '{args.launcher}' was not found. Add it to PATH, pass --launcher with a full path, or install Microsoft MPI or MPICH first."
            )
        args.launcher = resolved_launcher

    return args


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Benchmark serial and MPI random search and compute speedup metrics."
    )
    parser.add_argument(
        "--function",
        choices=sorted(OBJECTIVE_FUNCTIONS),
        default="rastrigin",
        help="Objective function to benchmark.",
    )
    parser.add_argument(
        "--process-counts",
        type=positive_int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Process counts to benchmark. The list must include 1.",
    )
    parser.add_argument(
        "--repeats",
        type=positive_int,
        default=3,
        help="Number of runs per process count.",
    )
    parser.add_argument(
        "--samples",
        type=positive_int,
        default=2_000_000,
        help="Total number of objective evaluations per run.",
    )
    parser.add_argument(
        "--dimensions",
        type=positive_int,
        default=6,
        help="Search-space dimensionality.",
    )
    parser.add_argument("--lower", type=float, default=-5.12)
    parser.add_argument("--upper", type=float, default=5.12)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        default=50_000,
        help="Local batch size used inside the search loop.",
    )
    parser.add_argument(
        "--descent-steps",
        type=nonnegative_int,
        default=50,
        help="Gradient-descent refinement steps applied to every sampled point.",
    )
    parser.add_argument(
        "--learning-rate",
        type=positive_float,
        default=0.01,
        help="Gradient-descent learning rate used when --descent-steps is greater than 0.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to run the benchmarked scripts.",
    )
    parser.add_argument(
        "--launcher",
        default="mpiexec",
        help="MPI launcher executable.",
    )
    parser.add_argument(
        "--output",
        default=str(script_dir / "benchmark_results.csv"),
        help="CSV file path for benchmark results.",
    )
    args = parser.parse_args()

    try:
        return prepare_benchmark_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    return args


def common_search_args(args: argparse.Namespace, seed: int) -> list[str]:
    return [
        "--function",
        args.function,
        "--samples",
        str(args.samples),
        "--dimensions",
        str(args.dimensions),
        "--lower",
        str(args.lower),
        "--upper",
        str(args.upper),
        "--seed",
        str(seed),
        "--chunk-size",
        str(args.chunk_size),
        "--descent-steps",
        str(args.descent_steps),
        "--learning-rate",
        str(args.learning_rate),
        "--quiet",
        "--json",
    ]


def parse_result(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :])
    raise RuntimeError("No JSON result was found in the command output.")


def run_command(command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            "Command failed with exit code "
            f"{completed.returncode}\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    return parse_result(completed.stdout)


def karp_flatt(speedup: float, process_count: int) -> float | None:
    if process_count == 1:
        return None
    return ((1.0 / speedup) - (1.0 / process_count)) / (1.0 - (1.0 / process_count))


def print_table(rows: list[dict[str, Any]]) -> None:
    print(f"Function: {rows[0]['function']}")
    print("| p | mean_time_s | speedup | efficiency | karp_flatt_e | best_value | point_distance |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        karp_flatt_value = "-" if row["karp_flatt_e"] is None else f"{row['karp_flatt_e']:.6f}"
        print(
            f"| {row['process_count']} | {row['mean_time_seconds']:.6f} | "
            f"{row['speedup']:.4f} | {row['efficiency']:.4f} | "
            f"{karp_flatt_value} | {row['best_value']:.8f} | "
            f"{row['best_distance_to_optimum_point']:.8f} |"
        )


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "process_count",
                "function",
                "mean_time_seconds",
                "speedup",
                "efficiency",
                "karp_flatt_e",
                "best_value",
                "best_distance_to_optimum_point",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(args: argparse.Namespace) -> tuple[list[dict[str, Any]], Path]:
    args = prepare_benchmark_args(args)
    script_dir = Path(__file__).resolve().parent
    serial_script = script_dir / "random_search_serial.py"
    mpi_script = script_dir / "random_search_mpi.py"

    if any(process_count > 1 for process_count in args.process_counts):
        ensure_mpi4py_available(args.python)

    rows: list[dict[str, Any]] = []
    serial_mean_time = None

    for process_count in args.process_counts:
        run_results: list[dict[str, Any]] = []
        runtimes: list[float] = []

        for repeat_index in range(args.repeats):
            seed = args.seed + repeat_index
            if process_count == 1:
                command = [
                    args.python,
                    str(serial_script),
                    *common_search_args(args, seed),
                ]
            else:
                command = [
                    args.launcher,
                    "-n",
                    str(process_count),
                    args.python,
                    str(mpi_script),
                    *common_search_args(args, seed),
                ]

            result = run_command(command)
            run_results.append(result)
            runtimes.append(float(result["runtime_seconds"]))

        mean_time = statistics.mean(runtimes)
        if process_count == 1:
            serial_mean_time = mean_time

        assert serial_mean_time is not None
        speedup = serial_mean_time / mean_time
        efficiency = speedup / process_count
        karp_flatt_value = karp_flatt(speedup, process_count)
        best_result = min(run_results, key=lambda result: float(result["best_value"]))

        rows.append(
            {
                "process_count": process_count,
                "function": args.function,
                "mean_time_seconds": mean_time,
                "speedup": speedup,
                "efficiency": efficiency,
                "karp_flatt_e": karp_flatt_value,
                "best_value": float(best_result["best_value"]),
                "best_distance_to_optimum_point": float(
                    best_result["distance_to_optimum_point"]
                ),
            }
        )

    output_path = Path(args.output).resolve()
    write_csv(rows, output_path)
    return rows, output_path


def main() -> None:
    args = parse_args()
    rows, output_path = run_benchmark(args)
    print_table(rows)
    print(f"Saved benchmark results to {output_path}")


if __name__ == "__main__":
    main()