from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

import numpy as np

from benchmark import run_benchmark
from random_search_core import (
    OBJECTIVE_FUNCTIONS,
    evaluate_objective,
    optimum_point,
    positive_int,
    validate_bounds,
)


FUNCTION_FORMULAS = {
    "ackley": "f(x) = -20 exp(-0.2 sqrt(mean(x^2))) - exp(mean(cos(2 pi x))) + 20 + e",
    "rastrigin": "f(x) = 10d + sum(x_i^2 - 10 cos(2 pi x_i))",
    "rosenbrock": "f(x) = sum(100 (x_(i+1) - x_i^2)^2 + (1 - x_i)^2)",
    "sphere": "f(x) = sum(x_i^2)",
}


def dimension_at_least_two(raw_value: str) -> int:
    value = positive_int(raw_value)
    if value < 2:
        raise argparse.ArgumentTypeError("Value must be at least 2 for 2D visualization.")
    return value


def parse_process_counts(raw_value: str) -> list[int]:
    tokens = raw_value.replace(",", " ").split()
    if not tokens:
        raise ValueError("Provide at least one benchmark process count.")
    return [positive_int(token) for token in tokens]


def build_argument_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Interactive GUI for objective-function surfaces, matrices, and benchmark graphs."
    )
    parser.add_argument(
        "--function",
        choices=sorted(OBJECTIVE_FUNCTIONS),
        default="rastrigin",
        help="Objective function displayed in the GUI.",
    )
    parser.add_argument(
        "--dimensions",
        type=dimension_at_least_two,
        default=6,
        help="Problem dimensionality. Dimensions above 2 are fixed at the optimum point.",
    )
    parser.add_argument(
        "--lower",
        type=float,
        default=-5.12,
        help="Lower bound for the first two displayed dimensions.",
    )
    parser.add_argument(
        "--upper",
        type=float,
        default=5.12,
        help="Upper bound for the first two displayed dimensions.",
    )
    parser.add_argument(
        "--grid-size",
        type=positive_int,
        default=80,
        help="Number of grid points per axis for surface and heatmap generation.",
    )
    parser.add_argument(
        "--descent-steps",
        type=int,
        default=50,
        help="Gradient-descent refinement steps applied to every sampled point.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="Gradient-descent learning rate used when --descent-steps is greater than 0.",
    )
    parser.add_argument(
        "--benchmark-csv",
        default=str(script_dir / "benchmark_results.csv"),
        help="Path to the benchmark CSV displayed in the benchmark tab.",
    )
    parser.add_argument(
        "--headless-export",
        default=None,
        help="If set, render figures to this directory instead of opening the GUI.",
    )
    return parser


def build_grid_data(
    function_name: str,
    dimensions: int,
    lower: float,
    upper: float,
    grid_size: int,
) -> dict[str, Any]:
    validate_bounds(lower, upper)

    x_values = np.linspace(lower, upper, grid_size)
    y_values = np.linspace(lower, upper, grid_size)
    x_grid, y_grid = np.meshgrid(x_values, y_values)

    base_point = optimum_point(function_name, dimensions)
    points = np.repeat(base_point[np.newaxis, :], grid_size * grid_size, axis=0)
    points[:, 0] = x_grid.ravel()
    points[:, 1] = y_grid.ravel()
    z_grid = evaluate_objective(function_name, points).reshape(grid_size, grid_size)

    best_index = np.unravel_index(int(np.argmin(z_grid)), z_grid.shape)
    displayed_optimum = base_point[:2].copy()

    return {
        "function": function_name,
        "dimensions": dimensions,
        "lower": lower,
        "upper": upper,
        "x_grid": x_grid,
        "y_grid": y_grid,
        "z_grid": z_grid,
        "base_point": base_point,
        "displayed_optimum": displayed_optimum,
        "grid_best_point": np.array(
            [x_grid[best_index], y_grid[best_index]],
            dtype=float,
        ),
        "grid_best_value": float(z_grid[best_index]),
    }


def load_benchmark_rows(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "process_count": int(row["process_count"]),
                    "function": row.get("function", "unknown"),
                    "mean_time_seconds": float(row["mean_time_seconds"]),
                    "speedup": float(row["speedup"]),
                    "efficiency": float(row["efficiency"]),
                    "karp_flatt_e": None
                    if row.get("karp_flatt_e", "") == ""
                    else float(row["karp_flatt_e"]),
                    "best_value": float(row["best_value"]),
                    "best_distance_to_optimum_point": float(
                        row.get("best_distance_to_optimum_point", "nan")
                    ),
                }
            )
    return rows


def format_matrix_preview(grid_data: dict[str, Any]) -> str:
    z_grid = grid_data["z_grid"]
    preview_size = min(10, z_grid.shape[0], z_grid.shape[1])
    preview = z_grid[:preview_size, :preview_size]
    base_point = grid_data["base_point"]

    return (
        f"Function: {grid_data['function']}\n"
        f"Formula: {FUNCTION_FORMULAS[grid_data['function']]}\n"
        f"Dimensions: {grid_data['dimensions']}\n"
        f"Displayed slice: x0 and x1 vary, remaining coordinates are fixed at the optimum point.\n"
        f"Fixed coordinates: {np.array2string(base_point[2:], precision=3, suppress_small=True)}\n"
        f"Matrix shape: {z_grid.shape}\n"
        f"Grid minimum value: {grid_data['grid_best_value']:.6f}\n"
        f"Grid minimum point: {np.array2string(grid_data['grid_best_point'], precision=4)}\n\n"
        f"Top-left {preview_size}x{preview_size} excerpt of the sampled function matrix:\n"
        f"{np.array2string(preview, precision=3, suppress_small=True, max_line_width=140)}"
    )


def draw_surface_figure(figure: Any, grid_data: dict[str, Any]) -> None:
    figure.clear()
    axis = figure.add_subplot(111, projection="3d")
    surface = axis.plot_surface(
        grid_data["x_grid"],
        grid_data["y_grid"],
        grid_data["z_grid"],
        cmap="viridis",
        linewidth=0,
        antialiased=True,
    )
    optimum_x, optimum_y = grid_data["displayed_optimum"]
    optimum_z = evaluate_objective(
        grid_data["function"],
        optimum_point(grid_data["function"], grid_data["dimensions"])[np.newaxis, :],
    )[0]
    axis.scatter([optimum_x], [optimum_y], [optimum_z], color="crimson", s=40)
    axis.set_title(f"{grid_data['function'].title()} surface")
    axis.set_xlabel("x0")
    axis.set_ylabel("x1")
    axis.set_zlabel("f(x)")
    figure.colorbar(surface, ax=axis, shrink=0.7, pad=0.08)
    figure.tight_layout()


def draw_heatmap_figure(figure: Any, grid_data: dict[str, Any]) -> None:
    figure.clear()
    axis = figure.add_subplot(111)
    heatmap = axis.imshow(
        grid_data["z_grid"],
        extent=[grid_data["lower"], grid_data["upper"], grid_data["lower"], grid_data["upper"]],
        origin="lower",
        aspect="auto",
        cmap="plasma",
    )
    axis.contour(
        grid_data["x_grid"],
        grid_data["y_grid"],
        grid_data["z_grid"],
        levels=10,
        colors="white",
        linewidths=0.4,
        alpha=0.7,
    )
    optimum_x, optimum_y = grid_data["displayed_optimum"]
    axis.scatter([optimum_x], [optimum_y], color="cyan", s=50, edgecolors="black")
    axis.set_title(f"{grid_data['function'].title()} heatmap / matrix")
    axis.set_xlabel("x0")
    axis.set_ylabel("x1")
    figure.colorbar(heatmap, ax=axis, shrink=0.8, pad=0.02)
    figure.tight_layout()


def draw_benchmark_figure(figure: Any, rows: list[dict[str, Any]], selected_function: str) -> None:
    figure.clear()

    if not rows:
        axis = figure.add_subplot(111)
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            "No benchmark data available. Run a benchmark from the GUI.",
            ha="center",
            va="center",
        )
        figure.tight_layout()
        return

    matching_rows = [row for row in rows if row["function"] == selected_function]
    plotted_rows = matching_rows or rows
    plotted_rows.sort(key=lambda row: row["process_count"])
    process_counts = [row["process_count"] for row in plotted_rows]
    runtimes = [row["mean_time_seconds"] for row in plotted_rows]
    speedups = [row["speedup"] for row in plotted_rows]
    efficiencies = [row["efficiency"] for row in plotted_rows]

    runtime_axis = figure.add_subplot(211)
    runtime_axis.plot(process_counts, runtimes, marker="o", color="#1f77b4")
    runtime_axis.set_title(f"Benchmark runtime ({plotted_rows[0]['function']})")
    runtime_axis.set_xlabel("Processes")
    runtime_axis.set_ylabel("Mean time [s]")
    runtime_axis.grid(True, alpha=0.3)

    speedup_axis = figure.add_subplot(212)
    speedup_axis.plot(
        process_counts,
        speedups,
        marker="o",
        color="#ff7f0e",
        label="Measured speedup",
    )
    speedup_axis.plot(
        process_counts,
        process_counts,
        linestyle="--",
        color="gray",
        label="Ideal speedup",
    )
    speedup_axis.set_xlabel("Processes")
    speedup_axis.set_ylabel("Speedup")
    speedup_axis.grid(True, alpha=0.3)

    efficiency_axis = speedup_axis.twinx()
    efficiency_axis.bar(
        process_counts,
        efficiencies,
        alpha=0.25,
        color="#2ca02c",
        width=0.6,
        label="Efficiency",
    )
    efficiency_axis.set_ylabel("Efficiency")
    efficiency_axis.set_ylim(0.0, 1.0)

    speedup_handles, speedup_labels = speedup_axis.get_legend_handles_labels()
    efficiency_handles, efficiency_labels = efficiency_axis.get_legend_handles_labels()
    speedup_axis.legend(
        speedup_handles + efficiency_handles,
        speedup_labels + efficiency_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))


def save_figures(export_dir: Path, grid_data: dict[str, Any], benchmark_rows: list[dict[str, Any]]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    export_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[Path] = []

    surface_figure = Figure(figsize=(8, 5), dpi=120)
    draw_surface_figure(surface_figure, grid_data)
    surface_path = export_dir / f"{grid_data['function']}_surface.png"
    surface_figure.savefig(surface_path)
    saved_files.append(surface_path)

    heatmap_figure = Figure(figsize=(8, 5), dpi=120)
    draw_heatmap_figure(heatmap_figure, grid_data)
    heatmap_path = export_dir / f"{grid_data['function']}_heatmap.png"
    heatmap_figure.savefig(heatmap_path)
    saved_files.append(heatmap_path)

    benchmark_figure = Figure(figsize=(8, 6), dpi=120)
    draw_benchmark_figure(benchmark_figure, benchmark_rows, grid_data["function"])
    benchmark_path = export_dir / "benchmark_summary.png"
    benchmark_figure.savefig(benchmark_path)
    saved_files.append(benchmark_path)

    matrix_preview_path = export_dir / f"{grid_data['function']}_matrix_preview.txt"
    matrix_preview_path.write_text(format_matrix_preview(grid_data), encoding="utf-8")
    saved_files.append(matrix_preview_path)

    return saved_files


def launch_gui(args: argparse.Namespace) -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    import matplotlib

    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    benchmark_csv_default = Path(args.benchmark_csv)

    class OptimizationVisualizerApp:
        def __init__(self, root: tk.Tk) -> None:
            self.root = root
            self.root.title("Optimization Visualizer")
            self.root.geometry("1360x860")


            self.function_var = tk.StringVar(value=args.function)
            self.dimensions_var = tk.StringVar(value=str(args.dimensions))
            self.lower_var = tk.StringVar(value=str(args.lower))
            self.upper_var = tk.StringVar(value=str(args.upper))
            self.grid_size_var = tk.StringVar(value=str(args.grid_size))
            self.descent_steps_var = tk.StringVar(value=str(getattr(args, "descent_steps", 50)))
            self.learning_rate_var = tk.StringVar(value=str(getattr(args, "learning_rate", 0.01)))
            self.benchmark_process_counts_var = tk.StringVar(value="1 2 4 8")
            self.benchmark_repeats_var = tk.StringVar(value="3")
            self.benchmark_samples_var = tk.StringVar(value="2000000")
            self.benchmark_chunk_size_var = tk.StringVar(value="50000")
            self.benchmark_seed_var = tk.StringVar(value="1234")
            self.benchmark_output_var = tk.StringVar(value=str(benchmark_csv_default))
            self.benchmark_status_var = tk.StringVar(
                value="No benchmark data in this session. Use 'Run benchmark'."
            )
            self.summary_var = tk.StringVar(value="")
            self.formula_var = tk.StringVar(value="")
            self.benchmark_rows: list[dict[str, Any]] = []
            self.benchmark_output_path: Path | None = None

            self.root.columnconfigure(1, weight=1)
            self.root.rowconfigure(0, weight=1)

            self._build_controls()
            self._build_tabs(Figure, FigureCanvasTkAgg, ttk)
            self.refresh_plots()

        def _build_controls(self) -> None:
            controls_frame = ttk.Frame(self.root, padding=12)
            controls_frame.grid(row=0, column=0, sticky="ns")

            ttk.Label(controls_frame, text="Function").grid(row=0, column=0, sticky="w")
            function_combo = ttk.Combobox(
                controls_frame,
                textvariable=self.function_var,
                values=sorted(OBJECTIVE_FUNCTIONS),
                state="readonly",
                width=18,
            )
            function_combo.grid(row=1, column=0, sticky="ew", pady=(0, 10))
            function_combo.bind("<<ComboboxSelected>>", self._on_function_change)
            ttk.Label(controls_frame, text="Descent steps").grid(row=31, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.descent_steps_var, width=18).grid(
                row=32, column=0, sticky="ew", pady=(0, 10)
            )
            ttk.Label(controls_frame, text="Learning rate").grid(row=33, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.learning_rate_var, width=18).grid(
                row=34, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Dimensions").grid(row=2, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.dimensions_var, width=18).grid(
                row=3, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Lower bound").grid(row=4, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.lower_var, width=18).grid(
                row=5, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Upper bound").grid(row=6, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.upper_var, width=18).grid(
                row=7, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Grid size").grid(row=8, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.grid_size_var, width=18).grid(
                row=9, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Benchmark process counts").grid(row=10, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.benchmark_process_counts_var, width=18).grid(
                row=11, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Benchmark repeats").grid(row=12, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.benchmark_repeats_var, width=18).grid(
                row=13, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Benchmark samples").grid(row=14, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.benchmark_samples_var, width=18).grid(
                row=15, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Benchmark chunk size").grid(row=16, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.benchmark_chunk_size_var, width=18).grid(
                row=17, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Benchmark seed").grid(row=18, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.benchmark_seed_var, width=18).grid(
                row=19, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Label(controls_frame, text="Benchmark output CSV").grid(row=20, column=0, sticky="w")
            ttk.Entry(controls_frame, textvariable=self.benchmark_output_var, width=26).grid(
                row=21, column=0, sticky="ew", pady=(0, 10)
            )

            ttk.Button(controls_frame, text="Run benchmark", command=self.run_benchmark_from_gui).grid(
                row=22, column=0, sticky="ew", pady=(0, 6)
            )
            ttk.Button(controls_frame, text="Refresh plots", command=self.refresh_plots).grid(
                row=23, column=0, sticky="ew", pady=(0, 6)
            )
            ttk.Button(controls_frame, text="Export PNGs", command=self.export_current_view).grid(
                row=24, column=0, sticky="ew", pady=(0, 14)
            )

            ttk.Label(controls_frame, text="Benchmark status").grid(row=25, column=0, sticky="w")
            ttk.Label(
                controls_frame,
                textvariable=self.benchmark_status_var,
                wraplength=240,
                justify="left",
            ).grid(row=26, column=0, sticky="ew", pady=(0, 14))

            ttk.Label(controls_frame, text="Function formula").grid(row=27, column=0, sticky="w")
            ttk.Label(
                controls_frame,
                textvariable=self.formula_var,
                wraplength=240,
                justify="left",
            ).grid(row=28, column=0, sticky="ew", pady=(0, 14))

            ttk.Label(controls_frame, text="Current slice summary").grid(row=29, column=0, sticky="w")
            ttk.Label(
                controls_frame,
                textvariable=self.summary_var,
                wraplength=240,
                justify="left",
            ).grid(row=30, column=0, sticky="ew")

            controls_frame.columnconfigure(0, weight=1)

        def _build_tabs(self, FigureType: Any, CanvasType: Any, ttk_module: Any) -> None:
            notebook = ttk_module.Notebook(self.root)
            notebook.grid(row=0, column=1, sticky="nsew")

            surface_frame = ttk_module.Frame(notebook)
            heatmap_frame = ttk_module.Frame(notebook)
            benchmark_frame = ttk_module.Frame(notebook)
            matrix_frame = ttk_module.Frame(notebook)
            notebook.add(surface_frame, text="Surface")
            notebook.add(heatmap_frame, text="Heatmap")
            notebook.add(benchmark_frame, text="Benchmarks")
            notebook.add(matrix_frame, text="Matrix")

            for frame in (surface_frame, heatmap_frame, benchmark_frame, matrix_frame):
                frame.rowconfigure(0, weight=1)
                frame.columnconfigure(0, weight=1)

            self.surface_figure = FigureType(figsize=(8, 6), dpi=100)
            self.surface_canvas = CanvasType(self.surface_figure, master=surface_frame)
            self.surface_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

            self.heatmap_figure = FigureType(figsize=(8, 6), dpi=100)
            self.heatmap_canvas = CanvasType(self.heatmap_figure, master=heatmap_frame)
            self.heatmap_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

            self.benchmark_figure = FigureType(figsize=(8, 6), dpi=100)
            self.benchmark_canvas = CanvasType(self.benchmark_figure, master=benchmark_frame)
            self.benchmark_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

            self.matrix_text = tk.Text(matrix_frame, wrap="none", font=("Consolas", 10))
            self.matrix_text.grid(row=0, column=0, sticky="nsew")
            self.matrix_text.configure(state="disabled")

        def run_benchmark_from_gui(self) -> None:
            try:
                state = self.current_state()
                benchmark_args = argparse.Namespace(
                    function=state["function"],
                    process_counts=state["benchmark_process_counts"],
                    repeats=state["benchmark_repeats"],
                    samples=state["benchmark_samples"],
                    dimensions=state["dimensions"],
                    lower=state["lower"],
                    upper=state["upper"],
                    seed=state["benchmark_seed"],
                    chunk_size=state["benchmark_chunk_size"],
                    python=sys.executable,
                    launcher="mpiexec",
                    output=str(state["benchmark_output"]),
                    descent_steps=state["descent_steps"],
                    learning_rate=state["learning_rate"],
                )
                self.benchmark_status_var.set("Running benchmark. The window may pause until it finishes.")
                self.root.update_idletasks()
                rows, output_path = run_benchmark(benchmark_args)
            except Exception as exc:
                self.benchmark_status_var.set("Benchmark failed.")
                messagebox.showerror("Unable to run benchmark", str(exc))
                return

            self.benchmark_rows = rows
            self.benchmark_output_path = output_path
            self.benchmark_status_var.set(
                f"Benchmark completed for {state['function']}. Saved {len(rows)} rows to {output_path}."
            )
            self.refresh_plots()

        def current_state(self) -> dict[str, Any]:
            dimensions = dimension_at_least_two(self.dimensions_var.get())
            grid_size = positive_int(self.grid_size_var.get())
            lower = float(self.lower_var.get())
            upper = float(self.upper_var.get())
            descent_steps = int(self.descent_steps_var.get())
            learning_rate = float(self.learning_rate_var.get())
            validate_bounds(lower, upper)
            return {
                "function": self.function_var.get(),
                "dimensions": dimensions,
                "lower": lower,
                "upper": upper,
                "grid_size": grid_size,
                "descent_steps": descent_steps,
                "learning_rate": learning_rate,
                "benchmark_process_counts": parse_process_counts(
                    self.benchmark_process_counts_var.get()
                ),
                "benchmark_repeats": positive_int(self.benchmark_repeats_var.get()),
                "benchmark_samples": positive_int(self.benchmark_samples_var.get()),
                "benchmark_chunk_size": positive_int(self.benchmark_chunk_size_var.get()),
                "benchmark_seed": int(self.benchmark_seed_var.get()),
                "benchmark_output": Path(self.benchmark_output_var.get()),
            }

        def _on_function_change(self, event=None):
            func = self.function_var.get()
            # Canonical bounds for each function
            if func in ("rastrigin", "ackley", "sphere"):
                self.lower_var.set("-5.12")
                self.upper_var.set("5.12")
            elif func == "rosenbrock":
                self.lower_var.set("-2.048")
                self.upper_var.set("2.048")
            self.refresh_plots()

        def refresh_plots(self) -> None:
            try:
                state = self.current_state()
                grid_data = build_grid_data(
                    function_name=state["function"],
                    dimensions=state["dimensions"],
                    lower=state["lower"],
                    upper=state["upper"],
                    grid_size=state["grid_size"],
                )
            except Exception as exc:
                messagebox.showerror("Unable to refresh visualizations", str(exc))
                return

            draw_surface_figure(self.surface_figure, grid_data)
            self.surface_canvas.draw_idle()

            draw_heatmap_figure(self.heatmap_figure, grid_data)
            self.heatmap_canvas.draw_idle()

            draw_benchmark_figure(self.benchmark_figure, self.benchmark_rows, state["function"])
            self.benchmark_canvas.draw_idle()

            self.matrix_text.configure(state="normal")
            self.matrix_text.delete("1.0", tk.END)
            self.matrix_text.insert("1.0", format_matrix_preview(grid_data))
            self.matrix_text.configure(state="disabled")

            self.formula_var.set(FUNCTION_FORMULAS[state["function"]])
            benchmark_summary = "No benchmark run in this session."
            if self.benchmark_rows:
                benchmark_summary = (
                    f"Benchmark rows: {len(self.benchmark_rows)}\n"
                    f"Saved CSV: {self.benchmark_output_path or state['benchmark_output']}"
                )
            self.summary_var.set(
                f"Grid minimum: {grid_data['grid_best_value']:.6f}\n"
                f"Grid minimum point: {np.array2string(grid_data['grid_best_point'], precision=4)}\n"
                f"{benchmark_summary}"
            )

        def export_current_view(self) -> None:
            try:
                state = self.current_state()
                grid_data = build_grid_data(
                    function_name=state["function"],
                    dimensions=state["dimensions"],
                    lower=state["lower"],
                    upper=state["upper"],
                    grid_size=state["grid_size"],
                )
            except Exception as exc:
                messagebox.showerror("Unable to export figures", str(exc))
                return

            export_dir_raw = filedialog.askdirectory(title="Choose export directory")
            if not export_dir_raw:
                return

            saved_files = save_figures(Path(export_dir_raw), grid_data, self.benchmark_rows)
            messagebox.showinfo(
                "Export completed",
                "Saved files:\n" + "\n".join(str(path) for path in saved_files),
            )

    root = tk.Tk()
    OptimizationVisualizerApp(root)
    root.mainloop()


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    grid_data = build_grid_data(
        function_name=args.function,
        dimensions=args.dimensions,
        lower=args.lower,
        upper=args.upper,
        grid_size=args.grid_size,
    )
    benchmark_rows = load_benchmark_rows(Path(args.benchmark_csv))

    if args.headless_export:
        saved_files = save_figures(Path(args.headless_export), grid_data, benchmark_rows)
        for path in saved_files:
            print(path)
        return

    launch_gui(args)


if __name__ == "__main__":
    main()