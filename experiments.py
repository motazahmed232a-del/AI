import csv
from collections import defaultdict
from pathlib import Path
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


def save_results(records, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "size", "run", "puzzle_seed", "algorithm", "solved", "fitness",
        "runtime_seconds", "generations", "nodes", "backtracks",
        "local_search_moves",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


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


def read_int(prompt: str, default: int) -> int:
    value = input(f"{prompt} (default {default}): ").strip()
    return int(value) if value else default


def main() -> int:
    sizes_text = input("Board sizes separated by spaces (default 5 8 10): ").strip()
    sizes = [int(value) for value in sizes_text.split()] if sizes_text else [5, 8, 10]
    runs = read_int("Runs per board size", 3)
    seed = read_int("Starting puzzle seed", 42)
    population = read_int("Population size", 50)
    generations = read_int("Maximum generations", 200)
    local_search_steps = read_int("Local search moves per generation", 3)
    output_text = input("CSV output path (default results/results.csv): ").strip()
    output = Path(output_text) if output_text else Path("results") / "results.csv"

    if runs < 1 or population < 3 or generations < 0:
        raise ValueError("runs must be positive, population at least 3, and generations nonnegative")
    if local_search_steps < 0 or not sizes or any(size < 1 for size in sizes):
        raise ValueError("sizes must be positive and local-search-steps nonnegative")

    records, _ = run_experiments(
        sizes=sizes,
        runs=runs,
        base_seed=seed,
        population_size=population,
        max_generations=generations,
        local_search_steps=local_search_steps,
    )
    save_results(records, output)
    print_summary(records)
    print(f"\nDetailed results saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
