from collections import defaultdict
from colorsys import hsv_to_rgb
from time import perf_counter

from akari_board import AkariBoard
from backtracking import BacktrackingSolver
from genetic_algorithm import GeneticAlgorithmSolver
from memetic_algorithm import MemeticAlgorithmSolver


def board_fitness(board: AkariBoard) -> int:
    terms = board.fitness_terms()
    return (
        terms["unlit"]
        + 2 * terms["conflicts"]
        + 2 * (terms["num_over"] + terms["num_under"])
    )


def run_backtracking(puzzle: AkariBoard) -> dict:
    board = puzzle.copy()
    solver = BacktrackingSolver()
    started = perf_counter()
    solver.solve(board)
    elapsed = perf_counter() - started
    stats = solver.get_statistics()
    return {
        "board": board,
        "solver": solver,
        "runtime_seconds": elapsed,
        "fitness": board_fitness(board),
        "solved": board.is_solved() and board.is_valid(),
        "generations": "",
        "nodes": stats["Nodes Explored"],
        "backtracks": stats["Backtracks"],
        "local_search_moves": "",
        "history": [],
    }


def run_evolutionary(solver_class, puzzle: AkariBoard, seed: int,
                     population_size: int, max_generations: int,
                     local_search_steps: int) -> dict:
    board = puzzle.copy()
    is_memetic = solver_class is MemeticAlgorithmSolver
    options = {
        "population_size": population_size,
        "max_generations": max_generations,
        "crossover_rate": 0.85,
        "mutation_rate": None,
        "tournament_size": 3,
        "elite_count": 2,
        "bulb_probability": 0.2,
        "seed": seed,
    }
    if is_memetic:
        options["local_search_steps"] = local_search_steps
    solver = solver_class(**options)

    started = perf_counter()
    solver.solve(board)
    elapsed = perf_counter() - started

    return {
        "board": board,
        "solver": solver,
        "runtime_seconds": elapsed,
        "fitness": board_fitness(board),
        "solved": board.is_solved() and board.is_valid(),
        "generations": solver.generations_run,
        "nodes": "",
        "backtracks": "",
        "local_search_moves": solver.local_search_moves if is_memetic else "",
        "history": solver.history,
    }


def run_experiments(sizes, runs, base_seed, population_size,
                    max_generations, local_search_steps):
    records = []
    curves = defaultdict(list)

    for size in sizes:
        for run_index in range(runs):
            puzzle_seed = base_seed + run_index
            puzzle = AkariBoard.generate(
                rows=size,
                cols=size,
                black_ratio=0.2,
                clue_ratio=0.6,
                seed=puzzle_seed,
            )
            print(f"Running {size}x{size}, puzzle seed {puzzle_seed}...")

            outcomes = [
                ("Backtracking", run_backtracking(puzzle)),
                ("GA", run_evolutionary(
                    GeneticAlgorithmSolver, puzzle, puzzle_seed,
                    population_size, max_generations, local_search_steps,
                )),
                ("MA", run_evolutionary(
                    MemeticAlgorithmSolver, puzzle, puzzle_seed,
                    population_size, max_generations, local_search_steps,
                )),
            ]

            for algorithm, outcome in outcomes:
                records.append({
                    "size": size,
                    "run": run_index + 1,
                    "puzzle_seed": puzzle_seed,
                    "algorithm": algorithm,
                    "solved": outcome["solved"],
                    "fitness": outcome["fitness"],
                    "runtime_seconds": outcome["runtime_seconds"],
                    "generations": outcome["generations"],
                    "nodes": outcome["nodes"],
                    "backtracks": outcome["backtracks"],
                    "local_search_moves": outcome["local_search_moves"],
                })
                if algorithm in ("GA", "MA"):
                    curves[(size, algorithm)].append(
                        [entry["best_so_far"] for entry in outcome["history"]]
                    )
                print(
                    f"  {algorithm}: solved={outcome['solved']}, "
                    f"fitness={outcome['fitness']}, "
                    f"time={outcome['runtime_seconds']:.6f}s"
                )

    return records, curves


def print_summary(records) -> None:
    groups = defaultdict(list)
    for record in records:
        groups[(record["size"], record["algorithm"])].append(record)

    print("\nSummary")
    print("Size | Algorithm | Solved | Avg fitness | Avg time (s)")
    print("-----|-----------|--------|-------------|-------------")
    for (size, algorithm), items in sorted(groups.items()):
        solved_count = sum(item["solved"] for item in items)
        avg_fitness = sum(item["fitness"] for item in items) / len(items)
        avg_runtime = sum(item["runtime_seconds"] for item in items) / len(items)
        print(
            f"{size:>4} | {algorithm:<9} | {solved_count}/{len(items):<4} | "
            f"{avg_fitness:>11.2f} | {avg_runtime:>11.6f}"
        )


def average_curves(curves):
    averaged = {}
    for (size, algorithm), runs in curves.items():
        if not runs:
            continue
        length = max(len(run) for run in runs)
        if length == 0:
            continue
        averaged[(size, algorithm)] = [
            sum(run[min(generation, len(run) - 1)] for run in runs) / len(runs)
            for generation in range(length)
        ]
    return averaged


def show_performance_charts(curves) -> None:
    import tkinter as tk

    averaged = average_curves(curves)
    sizes = sorted({size for size, _ in averaged})
    if not sizes:
        print("No GA or MA generation history is available to plot.")
        return

    root = tk.Tk()
    root.title("Akari Experiment Fitness Progress")
    root.geometry("1420x720")
    root.minsize(1000, 620)

    heading = tk.Label(
        root,
        text="Fitness Progress Across Generations",
        font=("Segoe UI", 16, "bold"),
        pady=10,
    )
    heading.pack()
    subtitle = tk.Label(
        root,
        text="Lines show average best-so-far fitness across runs; lower is better.",
        font=("Segoe UI", 10),
    )
    subtitle.pack(pady=(0, 8))

    charts = tk.Frame(root)
    charts.pack(fill="both", expand=True, padx=12, pady=8)
    palette = []
    for index in range(max(len(sizes), 1)):
        red, green, blue = hsv_to_rgb(index / max(len(sizes), 1), 0.78, 0.72)
        palette.append(f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}")
    colors = dict(zip(sizes, palette))

    def draw_chart(parent, algorithm, title):
        panel = tk.LabelFrame(parent, text=title, font=("Segoe UI", 11, "bold"), padx=6, pady=6)
        panel.pack(side="left", fill="both", expand=True, padx=6)
        canvas = tk.Canvas(panel, background="white", highlightthickness=0, height=560)
        canvas.pack(fill="both", expand=True)

        left, top, right, bottom = 76, 35, 635, 485
        chart_curves = {size: averaged.get((size, algorithm), []) for size in sizes}
        chart_curves = {size: values for size, values in chart_curves.items() if values}
        if not chart_curves:
            canvas.create_text(350, 260, text="No history available", fill="#555555")
            return

        max_generation = max(len(values) - 1 for values in chart_curves.values())
        max_fitness = max(max(values) for values in chart_curves.values())
        max_fitness = max(1, max_fitness)
        y_top = max_fitness * 1.08

        for tick in range(6):
            fraction = tick / 5
            y = bottom - fraction * (bottom - top)
            value = y_top * fraction
            canvas.create_line(left, y, right, y, fill="#e5e7eb")
            canvas.create_text(left - 10, y, text=f"{value:.1f}", anchor="e", fill="#444444")

        x_ticks = min(5, max_generation) if max_generation else 0
        for tick in range(x_ticks + 1):
            generation = round(max_generation * tick / x_ticks) if x_ticks else 0
            x = left + (generation / max_generation if max_generation else 0) * (right - left)
            canvas.create_line(x, top, x, bottom, fill="#f0f1f3")
            canvas.create_text(x, bottom + 17, text=str(generation), fill="#444444")

        canvas.create_line(left, top, left, bottom, fill="#333333", width=2)
        canvas.create_line(left, bottom, right, bottom, fill="#333333", width=2)
        canvas.create_text((left + right) / 2, bottom + 43, text="Generation", fill="#333333")
        canvas.create_text(20, (top + bottom) / 2, text="Fitness", angle=90, fill="#333333")

        for size, values in chart_curves.items():
            points = []
            for generation, value in enumerate(values):
                x = left + (generation / max_generation if max_generation else 0) * (right - left)
                y = bottom - (value / y_top) * (bottom - top)
                points.extend((x, y))
            if len(points) >= 4:
                canvas.create_line(*points, fill=colors[size], width=2, smooth=False)
            else:
                canvas.create_oval(points[0] - 3, points[1] - 3, points[0] + 3, points[1] + 3,
                                   fill=colors[size], outline=colors[size])

        legend_y = bottom + 68
        legend_x = left
        for size in chart_curves:
            canvas.create_line(legend_x, legend_y, legend_x + 22, legend_y, fill=colors[size], width=3)
            canvas.create_text(legend_x + 28, legend_y, text=f"{size}x{size}", anchor="w", fill="#333333")
            legend_x += 95
            if legend_x > right - 85:
                legend_x = left
                legend_y += 22

    draw_chart(charts, "GA", "Genetic Algorithm")
    draw_chart(charts, "MA", "Memetic Algorithm")
    root.mainloop()


def read_int(prompt: str, default: int) -> int:
    value = input(f"{prompt} (default {default}): ").strip()
    return int(value) if value else default


def main() -> int:
    sizes_text = input("Board sizes separated by spaces (default 5 8 10): ").strip()
    sizes = [int(value) for value in sizes_text.split()] if sizes_text else [5, 8, 10]
    runs = read_int("Runs per board size", 3)
    seed = read_int("Starting puzzle seed", 42)
    population = read_int("Population size", 100)
    generations = read_int("Maximum generations per restart", 500)
    local_search_steps = read_int("Local search moves per generation", 10)

    if runs < 1 or population < 3 or generations < 0:
        raise ValueError("runs must be positive, population at least 3, and generations nonnegative")
    if local_search_steps < 0 or not sizes or any(size < 1 for size in sizes):
        raise ValueError("sizes must be positive and local-search-steps nonnegative")

    records, curves = run_experiments(
        sizes=sizes,
        runs=runs,
        base_seed=seed,
        population_size=population,
        max_generations=generations,
        local_search_steps=local_search_steps,
    )
    print_summary(records)
    show_performance_charts(curves)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
