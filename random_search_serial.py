from __future__ import annotations

import time

import numpy as np

from random_search_core import (
    build_argument_parser,
    build_result_payload,
    emit_result_json,
    format_point,
    sample_chunk_best,
    validate_bounds,
)


def main() -> None:
    parser = build_argument_parser("Serial random search for standard optimization test functions.")
    args = parser.parse_args()
    validate_bounds(args.lower, args.upper)

    rng = np.random.default_rng(args.seed)
    best_value = float("inf")
    best_point = np.zeros(args.dimensions, dtype=float)
    processed = 0

    start_time = time.perf_counter()

    while processed < args.samples:
        current_chunk = min(args.chunk_size, args.samples - processed)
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

        if chunk_best_value < best_value:
            best_value = chunk_best_value
            best_point = chunk_best_point

        processed += current_chunk

        if not args.quiet:
            print(
                f"[serial:{args.function}] processed={processed}/{args.samples} "
                f"best={best_value:.8f}"
            )

    runtime_seconds = time.perf_counter() - start_time

    if not args.quiet:
        print(
            f"[serial:{args.function}] done runtime={runtime_seconds:.4f}s "
            f"best={best_value:.8f} point={format_point(best_point)}"
        )

    if args.json:
        emit_result_json(
            build_result_payload(
                algorithm="serial_random_search",
                function_name=args.function,
                dimensions=args.dimensions,
                samples=args.samples,
                runtime_seconds=runtime_seconds,
                best_value=best_value,
                best_point=best_point,
                ranks=1,
                descent_steps=args.descent_steps,
                learning_rate=args.learning_rate,
            )
        )


if __name__ == "__main__":
    main()