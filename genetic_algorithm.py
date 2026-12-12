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
                seed: Optional[int] = None):

        self.population_size = population_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elite_count = elite_count
        self.bulb_probability = bulb_probability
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

    def solve(self, board: AkariBoard) -> Chromosome:

        self.best_chromosome = None
        self.best_fitness = None
        self.best_generation = None
        self.generations_run = 0
        self.history = []

        population = self.initial_population(len(board.white_cells))

        for generation in range(self.max_generations + 1):

            scores = [
                self.fitness(board, chromosome)
                for chromosome in population
            ]

            best_index = min(
                range(len(scores)),
                key=lambda i: scores[i]
            )

            generation_best = scores[best_index]

            if (
                self.best_fitness is None
                or generation_best < self.best_fitness
            ):
                self.best_fitness = generation_best
                self.best_chromosome = population[best_index][:]
                self.best_generation = generation

            self.history.append({
                "generation": generation,
                "best_fitness": generation_best,
                "average_fitness": sum(scores) / len(scores),
                "best_so_far": self.best_fitness
            })

            self.generations_run = generation

            if self.best_fitness == 0:
                break

            if generation == self.max_generations:
                break

            population = self.next_generation(population, scores)

        self.apply_chromosome(board, self.best_chromosome)

        return self.best_chromosome