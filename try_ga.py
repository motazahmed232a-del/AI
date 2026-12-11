from akari_board import AkariBoard
from genetic_algorithm import GeneticAlgorithmSolver

board = AkariBoard.from_strings(["..", ".."])
ga = GeneticAlgorithmSolver(seed=1)

for chromosome in ([1, 0, 0, 1], [1, 1, 0, 0]):
    ga.apply_chromosome(board, chromosome)
    print(board.render())
    print(board.fitness_terms())

population = ga.initial_population(len(board.white_cells))
print(len(population))
print(population[:5])
print(sum(map(sum, population)) / (len(population) * len(board.white_cells)))

for c in ([1, 0, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]):
    print(c, ga.fitness(board, c))


pop = [[1, 0, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]]
scores = [ga.fitness(board, c) for c in pop]
wins = [0, 0, 0, 0]
for _ in range(1000):
    wins[pop.index(ga.select_parent(pop, scores))] += 1
print(wins)

c1, c2 = ga.crossover([0] * 8, [1] * 8)
print(c1)
print(c2)

board = AkariBoard.from_strings([
    "..",
    ".."
])

ga = GeneticAlgorithmSolver(seed=1)

best = ga.solve(board)

print("Best chromosome:", best)
print("Best fitness:", ga.best_fitness)
print("Best generation:", ga.best_generation)

print("Solved:", board.is_solved())
print(board.render())

print("History:", ga.history)

from akari_board import AkariBoard
from genetic_algorithm import GeneticAlgorithmSolver

board = AkariBoard.from_strings([
    "..#",
    ".2.",
    "#.."
])

ga = GeneticAlgorithmSolver(
    population_size=100,
    max_generations=500,
    crossover_rate=0.85,
    mutation_rate=None,
    tournament_size=3,
    elite_count=2,
    bulb_probability=0.2,
    seed=1
)

best = ga.solve(board)

print("Best chromosome:", best)
print("Best fitness:", ga.best_fitness)
print("Best generation:", ga.best_generation)

print("\nFinal board:")
print(board.render())

print("\nFitness terms:")
print(board.fitness_terms())

print("\nGeneration history:")
for item in ga.history:
    print(item)


board_5x5 = AkariBoard.from_strings([
    ".....",
    ".....",
    ".....",
    ".....",
    "....."
])

ga_5x5 = GeneticAlgorithmSolver(
    population_size=100,
    max_generations=500,
    crossover_rate=0.85,
    mutation_rate=None,
    tournament_size=3,
    elite_count=2,
    bulb_probability=0.2,
    seed=1
)

best = ga_5x5.solve(board_5x5)

print("\n========== 5x5 TEST ==========")

print("Best chromosome:", best)
print("Best fitness:", ga_5x5.best_fitness)
print("Best generation:", ga_5x5.best_generation)
print("Generations run:", ga_5x5.generations_run)

print("\nFinal board:")
print(board_5x5.render())

print("\nFitness terms:")
print(board_5x5.fitness_terms())

print("\nFitness history:")
for item in ga_5x5.history:
    print(item)