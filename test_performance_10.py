"""Repeated performance benchmark for the Akari BacktrackingSolver.

Run from the project folder:
    py -3.11 test_performance_10.py

Runs 10 deterministic puzzles for each board size and reports averages,
success rate, and the slowest case.
"""
from time import perf_counter
from statistics import mean
from akari_board import AkariBoard
from backtracking import BacktrackingSolver

SIZES = [5, 10, 15, 20]
RUNS_PER_SIZE = 10
BASE_SEED = 42
BLACK_RATIO = 0.20
CLUE_RATIO = 0.60


def run_case(size: int, seed: int) -> dict:
    board = AkariBoard.generate(
        rows=size,
        cols=size,
        black_ratio=BLACK_RATIO,
        clue_ratio=CLUE_RATIO,
        seed=seed,
    )

    solver = BacktrackingSolver()
    start = perf_counter()
    solved = solver.solve(board)
    elapsed = perf_counter() - start
    stats = solver.get_statistics()

    valid = bool(solved and board.is_solved() and board.is_valid())
    return {
        "size": size,
        "seed": seed,
        "time": elapsed,
        "nodes": stats["Nodes Explored"],
        "bulbs": stats["Bulbs Tried"],
        "backtracks": stats["Backtracks"],
        "valid": valid,
    }


def main() -> None:
    all_results = []
    print("AKARI BACKTRACKING: REPEATED PERFORMANCE TEST")
    print(f"Runs per size: {RUNS_PER_SIZE}")
    print(
        f"black_ratio={BLACK_RATIO}, clue_ratio={CLUE_RATIO}, "
        f"seeds={BASE_SEED}..{BASE_SEED + RUNS_PER_SIZE - 1}"
    )

    for size in SIZES:
        results = []
        print(f"\n{'=' * 18} {size}x{size} {'=' * 18}")

        for i in range(RUNS_PER_SIZE):
            seed = BASE_SEED + i
            result = run_case(size, seed)
            results.append(result)
            all_results.append(result)

            status = "PASS" if result["valid"] else "FAIL"
            print(
                f"Run {i + 1:02d} | seed={seed} | {status} | "
                f"time={result['time']:.6f}s | "
                f"nodes={result['nodes']} | "
                f"bulbs={result['bulbs']} | "
                f"backtracks={result['backtracks']}"
            )

        success_count = sum(r["valid"] for r in results)
        print(f"\nSUMMARY {size}x{size}")
        print(f"Success rate       : {success_count}/{RUNS_PER_SIZE}")
        print(f"Average time       : {mean(r['time'] for r in results):.6f}s")
        print(f"Average nodes      : {mean(r['nodes'] for r in results):.2f}")
        print(f"Average bulbs tried: {mean(r['bulbs'] for r in results):.2f}")
        print(f"Average backtracks : {mean(r['backtracks'] for r in results):.2f}")

        slowest = max(results, key=lambda r: r["time"])
        print(
            f"Slowest case       : seed={slowest['seed']}, "
            f"time={slowest['time']:.6f}s, "
            f"valid={slowest['valid']}"
        )

    total_success = sum(r["valid"] for r in all_results)
    total_runs = len(all_results)
    hardest = max(all_results, key=lambda r: r["time"])

    print(f"\n{'=' * 48}")
    print("OVERALL SUMMARY")
    print(f"Successful puzzles : {total_success}/{total_runs}")
    print(f"Overall success rate: {total_success / total_runs * 100:.1f}%")
    print(
        f"Hardest puzzle     : {hardest['size']}x{hardest['size']} "
        f"(seed={hardest['seed']}, time={hardest['time']:.6f}s, "
        f"nodes={hardest['nodes']}, backtracks={hardest['backtracks']})"
    )
    print("\nBenchmark finished.")


if __name__ == "__main__":
    main()
