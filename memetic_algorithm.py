from typing import List, Optional, Tuple

from akari_board import AkariBoard
from genetic_algorithm import Chromosome, GeneticAlgorithmSolver


class MemeticAlgorithmSolver(GeneticAlgorithmSolver):
    def __init__(self,
                 population_size: int = 100,
                 max_generations: int = 500,
                 crossover_rate: float = 0.85,
                 mutation_rate: Optional[float] = None,
                 tournament_size: int = 3,
                 elite_count: int = 2,
                 bulb_probability: float = 0.2,
                 local_search_steps: Optional[int] = None,
                 seed: Optional[int] = None):
        super().__init__(
            population_size=population_size,
            max_generations=max_generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            tournament_size=tournament_size,
            elite_count=elite_count,
            bulb_probability=bulb_probability,
            seed=seed,
        )
        self.local_search_steps = local_search_steps
        self.local_search_moves = 0
        self.crossover_calls = 0
        self.mutation_calls = 0

    def crossover(self, parent1: Chromosome,
                   parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        self.crossover_calls += 1
        return super().crossover(parent1, parent2)

    def mutate(self, chromosome: Chromosome) -> Chromosome:
        self.mutation_calls += 1
        return super().mutate(chromosome)

    def local_search(self, board: AkariBoard,
                     chromosome: Chromosome) -> Chromosome:
        current = chromosome[:]
        current_score = self.fitness(board, current)
        accepted = 0

        while (self.local_search_steps is None
               or accepted < self.local_search_steps):
            board.set_bulbs(cell for cell, bit in zip(board.white_cells, current)
                            if bit == 1)
            priority = {}
            for numbered_cell, required in board.numbered.items():
                neighbors = board.adj_white[numbered_cell]
                placed = sum(current[board.index[cell]] for cell in neighbors)
                missing = required - placed
                empty = [cell for cell in neighbors
                         if current[board.index[cell]] == 0]
                if missing > 0 and missing == len(empty):
                    for cell in empty:
                        priority[board.index[cell]] = 0

            for cell in board.conflicting_bulbs():
                priority[board.index[cell]] = min(priority.get(board.index[cell], 1), 1)

            ordered_indices = sorted(
                range(len(current)),
                key=lambda index: (priority.get(index, 2), index),
            )
            best = None
            best_score = current_score
            for index in ordered_indices:
                candidate = current[:]
                candidate[index] = 1 - candidate[index]
                score = self.fitness(board, candidate)
                if score < best_score:
                    best, best_score = candidate, score

            if best is None:
                break
            current, current_score = best, best_score
            accepted += 1

        self.local_search_moves += accepted
        return current

    def solve(self, board: AkariBoard) -> Chromosome:
        if self.population_size < 1:
            raise ValueError("population_size must be at least 1")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be between 1 and population_size")
        if self.elite_count < 0:
            raise ValueError("elite_count cannot be negative")
        if self.local_search_steps is not None and self.local_search_steps < 0:
            raise ValueError("local_search_steps cannot be negative")

        self.best_chromosome = None
        self.best_fitness = None
        self.best_generation = None
        self.generations_run = 0
        self.history = []
        self.local_search_moves = 0
        self.crossover_calls = 0
        self.mutation_calls = 0

        population = self.initial_population(len(board.white_cells))
        for generation in range(self.max_generations + 1):
            scores = [self.fitness(board, chromosome) for chromosome in population]
            best_index = min(range(len(scores)), key=scores.__getitem__)

            improved = self.local_search(board, population[best_index])
            population[best_index] = improved
            scores[best_index] = self.fitness(board, improved)

            generation_best_index = min(range(len(scores)), key=scores.__getitem__)
            generation_best = scores[generation_best_index]
            if self.best_fitness is None or generation_best < self.best_fitness:
                self.best_fitness = generation_best
                self.best_chromosome = population[generation_best_index][:]
                self.best_generation = generation

            self.history.append({
                "generation": generation,
                "best_fitness": generation_best,
                "average_fitness": sum(scores) / len(scores),
                "best_so_far": self.best_fitness,
                "local_search_moves": self.local_search_moves,
            })
            self.generations_run = generation

            if self.best_fitness == 0 or generation == self.max_generations:
                break
            population = self.next_generation(population, scores)

        self.apply_chromosome(board, self.best_chromosome)
        return self.best_chromosome
