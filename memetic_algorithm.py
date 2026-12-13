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
                 restarts: int = 3,
                 seed: Optional[int] = None):
        super().__init__(
            population_size=population_size,
            max_generations=max_generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            tournament_size=tournament_size,
            elite_count=elite_count,
            bulb_probability=bulb_probability,
            restarts=restarts,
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
            forced_indices = set()
            for numbered_cell, required in board.numbered.items():
                neighbors = board.adj_white[numbered_cell]
                placed = sum(current[board.index[cell]] for cell in neighbors)
                missing = required - placed
                empty = [cell for cell in neighbors
                         if current[board.index[cell]] == 0
                         and board.can_place(cell)]
                if missing > 0 and missing == len(empty):
                    forced_indices.update(board.index[cell] for cell in empty)

            conflict_indices = {
                board.index[cell] for cell in board.conflicting_bulbs()
            }
            candidates = []
            seen = set()

            if forced_indices:
                forced = current[:]
                for index in forced_indices:
                    forced[index] = 1
                seen.add(tuple(forced))
                candidates.append((0, forced))

            for index in sorted(range(len(current))):
                candidate = current[:]
                candidate[index] = 1 - candidate[index]
                key = tuple(candidate)
                if key not in seen:
                    seen.add(key)
                    priority = 1 if index in conflict_indices else 2
                    candidates.append((priority, candidate))

            if conflict_indices:
                empty_indices = [index for index, bit in enumerate(current) if bit == 0]
                for source in sorted(conflict_indices):
                    for target in empty_indices:
                        candidate = current[:]
                        candidate[source] = 0
                        candidate[target] = 1
                        key = tuple(candidate)
                        if key not in seen:
                            seen.add(key)
                            candidates.append((1, candidate))

            best = None
            best_score = current_score
            for _, candidate in sorted(candidates, key=lambda item: item[0]):
                score = self.fitness(board, candidate)
                if score < best_score:
                    best, best_score = candidate, score

            if best is None:
                break
            current, current_score = best, best_score
            accepted += 1

        self.local_search_moves += accepted
        return current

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

        generations_per_restart = self.max_generations + 1
        for restart in range(self.restarts):
            population = self.initial_population_for_board(board)
            for generation in range(generations_per_restart):
                total_generation = restart * generations_per_restart + generation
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
                    self.best_generation = total_generation

                self.history.append({
                    "generation": total_generation,
                    "restart": restart + 1,
                    "best_fitness": generation_best,
                    "average_fitness": sum(scores) / len(scores),
                    "best_so_far": self.best_fitness,
                    "local_search_moves": self.local_search_moves,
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
                                       "best_so_far": self.best_fitness,
                                       "local_search_moves": self.local_search_moves})

                if self.best_fitness == 0 or generation == self.max_generations:
                    break
                population = self.next_generation(population, scores)

            if self.best_fitness == 0:
                break

        self.apply_chromosome(board, self.best_chromosome)
        return self.best_chromosome
