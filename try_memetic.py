from akari_board import AkariBoard
from memetic_algorithm import MemeticAlgorithmSolver


def main():
    board = AkariBoard.from_strings([
        "..#..",
        "..#..",
        "#####",
        "..#..",
        "..#..",
    ])

    solver = MemeticAlgorithmSolver(
        population_size=30,
        max_generations=20,
        crossover_rate=1.0,
        mutation_rate=None,
        tournament_size=3,
        elite_count=2,
        bulb_probability=0.2,
        local_search_steps=1,
        seed=1,
    )

    chromosome = solver.solve(board)

    print("Puzzle:")
    print("..#..\n..#..\n#####\n..#..\n..#..")
    print("\nSolution:")
    print(board.render())
    print("\nChromosome:", chromosome)
    print("Fitness:", solver.best_fitness)
    print("Solved:", board.is_solved())
    print("Fitness terms:", board.fitness_terms())
    print("Generations:", solver.generations_run)
    print("Local search moves:", solver.local_search_moves)
    print("Crossover calls:", solver.crossover_calls)
    print("Mutation calls:", solver.mutation_calls)


if __name__ == "__main__":
    main()
