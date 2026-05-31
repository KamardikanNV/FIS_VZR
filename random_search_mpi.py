from __future__ import annotations

import math

import numpy as np

from random_search_core import (
    block_size,
    build_argument_parser,
    build_result_payload,
    emit_result_json,
    format_point,
    sample_chunk_best,
    validate_bounds,
)

try:
    from mpi4py import MPI
except ImportError as exc:  # pragma: no cover - depends on local MPI setup
    raise SystemExit(
        "mpi4py is required. Install mpi4py and an MPI runtime such as Microsoft MPI or MPICH."
    ) from exc


def main() -> None:
    parser = build_argument_parser("MPI random search for standard optimization test functions.")
    args = parser.parse_args()
    validate_bounds(args.lower, args.upper)

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    local_samples = block_size(rank, size, args.samples)
    max_local_samples = comm.allreduce(local_samples, op=MPI.MAX)
    step_count = math.ceil(max_local_samples / args.chunk_size) if max_local_samples else 0

    rng = np.random.default_rng(args.seed + rank)
    local_best_value = float("inf")
    local_best_point = np.zeros(args.dimensions, dtype=float)
    processed = 0

    comm.Barrier()
    start_time = MPI.Wtime()

    for step_index in range(step_count):
        current_chunk = min(args.chunk_size, max(0, local_samples - processed))

        if current_chunk > 0:
            chunk_best_value, chunk_best_point = sample_chunk_best(
                rng,
                current_chunk,
                args.dimensions,
                args.lower,
                args.upper,
                args.function,
                args.descent_steps,
                args.learning_rate,
            )

            if chunk_best_value < local_best_value:
                local_best_value = chunk_best_value
                local_best_point = chunk_best_point

            processed += current_chunk

        progress_snapshot = {
            "rank": rank,
            "processed": processed,
            "local_samples": local_samples,
            "best_value": float(local_best_value),
            "best_point": local_best_point.tolist(),
        }

        gathered = comm.gather(progress_snapshot, root=0)

        if rank == 0 and not args.quiet:
            best_entry = min(gathered, key=lambda item: item["best_value"])
            total_processed = sum(item["processed"] for item in gathered)
            print(
                f"[master:{args.function}] step={step_index + 1}/{step_count} "
                f"processed={total_processed}/{args.samples} "
                f"best={best_entry['best_value']:.8f} rank={best_entry['rank']}"
            )

    comm.Barrier()
    local_elapsed = MPI.Wtime() - start_time
    runtime_seconds = comm.reduce(local_elapsed, op=MPI.MAX, root=0)

    final_snapshot = {
        "rank": rank,
        "processed": processed,
        "local_samples": local_samples,
        "best_value": float(local_best_value),
        "best_point": local_best_point.tolist(),
    }
    final_results = comm.gather(final_snapshot, root=0)

    if rank == 0:
        best_entry = min(final_results, key=lambda item: item["best_value"])
        best_point = np.asarray(best_entry["best_point"], dtype=float)

        if not args.quiet:
            total_processed = sum(item["processed"] for item in final_results)
            print(
                f"[master:{args.function}] done runtime={runtime_seconds:.4f}s "
                f"processed={total_processed}/{args.samples} "
                f"best={best_entry['best_value']:.8f} rank={best_entry['rank']} "
                f"point={format_point(best_point)}"
            )

        if args.json:
            emit_result_json(
                build_result_payload(
                    algorithm="mpi_random_search",
                    function_name=args.function,
                    dimensions=args.dimensions,
                    samples=args.samples,
                    runtime_seconds=runtime_seconds,
                    best_value=best_entry["best_value"],
                    best_point=best_point,
                    ranks=size,
                    descent_steps=args.descent_steps,
                    learning_rate=args.learning_rate,
                )
            )


if __name__ == "__main__":
    main()