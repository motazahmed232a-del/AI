"""Memetic algorithm for Akari (Light Up).

The solver reuses the GA's binary chromosome, fitness function, selection,
crossover, mutation, and elitism. Each generation, it then applies a
deterministic best-improvement local search to that generation's best layout.
"""





import random
from typing import List, Optional, Tuple

from akari_board import AkariBoard

Chromosome = List[int]


class GeneticAlgorithmSolver:
    UNLIT_WEIGHT = 1
    CONFLICT_WEIGHT = 2
    NUMBER_WEIGHT = 2
    def __init__(self,
                population_size: int = 100,
                max_generations: int = 500,
                crossover_rate: float = 0.85,
                mutation_rate: Optional[float] = None,
                tournament_size: int = 3,
                elite_count: int = 2,
                bulb_probability: float = 0.2,
                restarts: int = 3,
                seed: Optional[int] = None):

        self.population_size = population_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elite_count = elite_count
        self.bulb_probability = bulb_probability
        self.restarts = restarts
        self.rng = random.Random(seed)
        self.best_chromosome = None
        self.best_fitness = None
        self.best_generation = None
        self.generations_run = 0
        self.history = []

    def apply_chromosome(self, board: AkariBoard,chromosome: Chromosome) -> None:
        cells = [cell
            for cell, gene in zip(board.white_cells, chromosome)
            if gene == 1]
        board.set_bulbs(cells)

    def create_chromosome(self, length: int) -> Chromosome:
        return [1 if self.rng.random() < self.bulb_probability else 0
                for _ in range(length)]

    def initial_population(self, length: int) -> List[Chromosome]:
        return [self.create_chromosome(length)
                for _ in range(self.population_size)]

    def initial_population_for_board(self, board: AkariBoard) -> List[Chromosome]:
        population = self.initial_population(len(board.white_cells))
        clues = sorted(
            board.numbered.items(),
            key=lambda item: len(board.adj_white[item[0]]),
        )
        for chromosome in population[::2]:
            for numbered_cell, required in clues:
                indices = [board.index[cell] for cell in board.adj_white[numbered_cell]]
                selected = [index for index in indices if chromosome[index] == 1]
                if len(selected) > required:
                    self.rng.shuffle(selected)
                    for index in selected[:len(selected) - required]:
                        chromosome[index] = 0
                elif len(selected) < required:
                    available = [index for index in indices if chromosome[index] == 0]
                    self.rng.shuffle(available)
                    for index in available[:required - len(selected)]:
                        chromosome[index] = 1
        return population

    
    def fitness(self, board: AkariBoard, chromosome: Chromosome) -> int:
        self.apply_chromosome(board, chromosome)
        terms = board.fitness_terms()
        number_errors = terms["num_over"] + terms["num_under"]
        return (self.UNLIT_WEIGHT * terms["unlit"]
                + self.CONFLICT_WEIGHT * terms["conflicts"]
                + self.NUMBER_WEIGHT * number_errors)

    
    def select_parent(self, population: List[Chromosome],
                    scores: List[int]) -> Chromosome:
        contenders = self.rng.sample(range(len(population)),
                                    self.tournament_size)
        winner = min(contenders, key=lambda i: scores[i])
        return population[winner]

    def crossover(self, parent1: Chromosome,
                parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        length = len(parent1)
        if length < 3 or self.rng.random() >= self.crossover_rate:
            return parent1[:], parent2[:]
        a, b = sorted(self.rng.sample(range(1, length), 2))
        child1 = parent1[:a] + parent2[a:b] + parent1[b:]
        child2 = parent2[:a] + parent1[a:b] + parent2[b:]
        return child1, child2

    def mutate(self, chromosome: Chromosome) -> Chromosome:
        mutated = chromosome[:]

        rate = self.mutation_rate
        if rate is None:
            rate = 1 / len(mutated) if mutated else 0

        for i in range(len(mutated)):
            if self.rng.random() < rate:
                mutated[i] = 1 - mutated[i]

        return mutated
    
    def next_generation(
        self,
        population: List[Chromosome],
        scores: List[int]
    ) -> List[Chromosome]:

        ranked = sorted(
            range(len(population)),
            key=lambda i: scores[i]
        )

        new_population = [
            population[i][:]
            for i in ranked[:self.elite_count]
        ]

        while len(new_population) < self.population_size:

            parent1 = self.select_parent(population, scores)
            parent2 = self.select_parent(population, scores)

            child1, child2 = self.crossover(parent1, parent2)

            child1 = self.mutate(child1)
            child2 = self.mutate(child2)

            new_population.append(child1)

            if len(new_population) < self.population_size:
                new_population.append(child2)

        return new_population

    def solve(self, board: AkariBoard, progress_callback=None) -> Chromosome:

        if self.population_size < 1:
            raise ValueError("population_size must be at least 1")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be between 1 and population_size")
        if not 0 <= self.elite_count <= self.population_size:
            raise ValueError("elite_count must be between 0 and population_size")
        if self.max_generations < 0:
            raise ValueError("max_generations cannot be negative")
        if self.restarts < 1:
            raise ValueError("restarts must be at least 1")

        self.best_chromosome = None
        self.best_fitness = None
        self.best_generation = None
        self.generations_run = 0
        self.history = []

        generations_per_restart = self.max_generations + 1
        for restart in range(self.restarts):
            population = self.initial_population_for_board(board)
            for generation in range(generations_per_restart):
                total_generation = restart * generations_per_restart + generation
                scores = [self.fitness(board, chromosome) for chromosome in population]
                best_index = min(range(len(scores)), key=scores.__getitem__)
                generation_best = scores[best_index]

                if self.best_fitness is None or generation_best < self.best_fitness:
                    self.best_fitness = generation_best
                    self.best_chromosome = population[best_index][:]
                    self.best_generation = total_generation

                self.history.append({
                    "generation": total_generation,
                    "restart": restart + 1,
                    "best_fitness": generation_best,
                    "average_fitness": sum(scores) / len(scores),
                    "best_so_far": self.best_fitness,
                })
                self.generations_run = total_generation
                if progress_callback is not None:
                    preview = board.copy()
                    self.apply_chromosome(preview, self.best_chromosome)
                    progress_callback({"phase": "generation", "board": preview,
                                       "generation": total_generation + 1,
                                       "max_generations": generations_per_restart * self.restarts,
                                       "restart": restart + 1,
                                       "best_fitness": self.best_fitness,
                                       "average_fitness": sum(scores) / len(scores),
                                       "best_so_far": self.best_fitness})

                if self.best_fitness == 0:
                    break
                if generation == self.max_generations:
                    break
                population = self.next_generation(population, scores)

            if self.best_fitness == 0:
                break

        self.apply_chromosome(board, self.best_chromosome)

        return self.best_chromosome
