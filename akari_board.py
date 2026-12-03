"""
akari_board.py  --  Akari (Light Up) board representation & game logic.

Designed to be reused by:
  * Backtracking solver : place_bulb / remove_bulb (incremental, O(beam)),
                          can_place, is_dead_end
  * GA                  : to_chromosome / from_chromosome, fitness_terms
  * Memetic local search: deduce (static logic), apply_logic (repair)

Cell encoding (ints):
    WHITE = -2      empty cell that can hold a bulb / be lit
    BLACK = -1      black cell without a number
    0..4            black cell with a number (bulbs required in its 4 neighbours)

Text format (for from_strings):  '.' white | '#' black | '0'-'4' numbered black
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

WHITE, BLACK = -2, -1
Cell = Tuple[int, int]
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class AkariBoard:
    # ------------------------------------------------------------------ setup
    def __init__(self, grid: List[List[int]]):
        if not grid or any(len(r) != len(grid[0]) for r in grid):
            raise ValueError("grid must be a non-empty rectangle")
        self.rows, self.cols = len(grid), len(grid[0])
        self.grid = [list(r) for r in grid]
        for row in self.grid:
            for v in row:
                if v not in (WHITE, BLACK, 0, 1, 2, 3, 4):
                    raise ValueError(f"invalid cell value {v}")
        self._precompute()
        self.reset()

    @classmethod
    def from_strings(cls, lines: Iterable[str]) -> "AkariBoard":
        conv = {".": WHITE, "#": BLACK, **{str(i): i for i in range(5)}}
        return cls([[conv[ch] for ch in ln.strip()] for ln in lines if ln.strip()])

    @classmethod
    def generate(cls, rows: int = 10, cols: int = 10, black_ratio: float = 0.2,
                 clue_ratio: float = 0.6, seed: Optional[int] = None,
                 unique: bool = False, tries: int = 300) -> "AkariBoard":
        """Random solvable puzzle (true bulb counts written into the black cells).
        unique=True: keep only puzzles with exactly one solution, then strip clues
        one by one while uniqueness holds (harder puzzle, fewer hints)."""
        import random
        rng = random.Random(seed)
        for _ in range(tries if unique else 1):
            grid = [[BLACK if rng.random() < black_ratio else WHITE for _ in range(cols)]
                    for _ in range(rows)]
            tmp = cls(grid)
            order = tmp.white_cells[:]
            rng.shuffle(order)
            for cell in order:                   # bulb only where still dark -> never clashes
                if tmp.light[cell] == 0:
                    tmp.place_bulb(cell)
            blacks = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == BLACK]
            truth = {(r, c): sum(1 for dr, dc in _DIRS if (r + dr, c + dc) in tmp.bulbs)
                     for r, c in blacks}
            if not unique:
                for rc in blacks:
                    if rng.random() < clue_ratio:
                        grid[rc[0]][rc[1]] = truth[rc]
                return cls(grid)
            for rc in blacks:                    # fully clued first
                grid[rc[0]][rc[1]] = truth[rc]
            if not cls(grid).is_unique():
                continue
            rng.shuffle(blacks)
            for rc in blacks:                    # strip clues while still unique
                keep = grid[rc[0]][rc[1]]
                grid[rc[0]][rc[1]] = BLACK
                if not cls(grid).is_unique():
                    grid[rc[0]][rc[1]] = keep
            return cls(grid)
        raise RuntimeError("no unique puzzle found; raise tries or change black_ratio")

    def _precompute(self) -> None:
        R, C = self.rows, self.cols
        self.white_cells: List[Cell] = [(r, c) for r in range(R) for c in range(C)
                                        if self.grid[r][c] == WHITE]
        self.index: Dict[Cell, int] = {cell: i for i, cell in enumerate(self.white_cells)}

        # Row / column segments (maximal runs of white cells between black cells).
        # A bulb lights exactly its row segment + column segment.
        self.row_seg: Dict[Cell, int] = {}
        self.col_seg: Dict[Cell, int] = {}
        self.segments: List[List[Cell]] = []
        for r in range(R):
            run: List[Cell] = []
            for c in range(C + 1):
                if c < C and self.grid[r][c] == WHITE:
                    run.append((r, c))
                elif run:
                    for cell in run:
                        self.row_seg[cell] = len(self.segments)
                    self.segments.append(run)
                    run = []
        for c in range(C):
            run = []
            for r in range(R + 1):
                if r < R and self.grid[r][c] == WHITE:
                    run.append((r, c))
                elif run:
                    for cell in run:
                        self.col_seg[cell] = len(self.segments)
                    self.segments.append(run)
                    run = []

        # coverage[cell] = every cell a bulb on `cell` would light (incl. itself)
        self.coverage: Dict[Cell, Tuple[Cell, ...]] = {}
        for cell in self.white_cells:
            seen = dict.fromkeys(self.segments[self.row_seg[cell]] +
                                 self.segments[self.col_seg[cell]])
            self.coverage[cell] = tuple(seen)

        # numbered black cells and their white neighbours
        self.numbered: Dict[Cell, int] = {}
        self.adj_white: Dict[Cell, Tuple[Cell, ...]] = {}
        for r in range(R):
            for c in range(C):
                if 0 <= self.grid[r][c] <= 4:
                    self.numbered[(r, c)] = self.grid[r][c]
                    self.adj_white[(r, c)] = tuple(
                        (r + dr, c + dc) for dr, dc in _DIRS
                        if 0 <= r + dr < R and 0 <= c + dc < C
                        and self.grid[r + dr][c + dc] == WHITE)
        # white cell -> numbered cells touching it
        self.touching: Dict[Cell, List[Cell]] = {cell: [] for cell in self.white_cells}
        for nc, ws in self.adj_white.items():
            for w in ws:
                self.touching[w].append(nc)

    # ------------------------------------------------------------ cell queries
    def cell_type(self, r: int, c: int) -> str:
        v = self.grid[r][c]
        return "white" if v == WHITE else "black" if v == BLACK else f"numbered({v})"

    def is_white(self, cell: Cell) -> bool:
        return cell in self.index

    # --------------------------------------------------- state (bulbs & light)
    def reset(self) -> None:
        self.bulbs: Set[Cell] = set()
        self.light: Dict[Cell, int] = {cell: 0 for cell in self.white_cells}
        self.seg_bulbs: List[int] = [0] * len(self.segments)

    def copy(self) -> "AkariBoard":
        """Cheap clone sharing the static (immutable) precomputed data."""
        b = object.__new__(AkariBoard)
        b.__dict__.update(self.__dict__)
        b.bulbs = set(self.bulbs)
        b.light = dict(self.light)
        b.seg_bulbs = list(self.seg_bulbs)
        return b

    def place_bulb(self, cell: Cell) -> bool:
        """Place a bulb (no legality check besides 'is white'). Returns False if already there."""
        if cell not in self.index:
            raise ValueError(f"{cell} is not a white cell")
        if cell in self.bulbs:
            return False
        self.bulbs.add(cell)
        for c in self.coverage[cell]:
            self.light[c] += 1
        self.seg_bulbs[self.row_seg[cell]] += 1
        self.seg_bulbs[self.col_seg[cell]] += 1
        return True

    def remove_bulb(self, cell: Cell) -> bool:
        if cell not in self.bulbs:
            return False
        self.bulbs.remove(cell)
        for c in self.coverage[cell]:
            self.light[c] -= 1
        self.seg_bulbs[self.row_seg[cell]] -= 1
        self.seg_bulbs[self.col_seg[cell]] -= 1
        return True

    def toggle_bulb(self, cell: Cell) -> None:
        if not self.remove_bulb(cell):
            self.place_bulb(cell)

    def set_bulbs(self, cells: Iterable[Cell]) -> None:
        self.reset()
        for cell in cells:
            self.place_bulb(cell)

    # ------------------------------------------------------------ light status
    def is_lit(self, cell: Cell) -> bool:
        return self.light.get(cell, 0) > 0

    def unlit_cells(self) -> List[Cell]:
        return [c for c in self.white_cells if self.light[c] == 0]

    def lit_cells(self) -> List[Cell]:
        return [c for c in self.white_cells if self.light[c] > 0]

    # ------------------------------------------------------ bulb-vs-bulb rule
    def bulb_conflict_pairs(self) -> int:
        """Number of bulb pairs that see each other (0 required)."""
        return sum(k * (k - 1) // 2 for k in self.seg_bulbs)

    def conflicting_bulbs(self) -> List[Cell]:
        """Bulbs that are lit by another bulb."""
        return [b for b in self.bulbs if self.light[b] > 1]

    # ------------------------------------------------- numbered-cell checking
    def adjacent_bulbs(self, num_cell: Cell) -> int:
        return sum(1 for w in self.adj_white[num_cell] if w in self.bulbs)

    def number_violations(self) -> Tuple[int, int]:
        """(over, under): total excess / missing bulbs summed over numbered cells."""
        over = under = 0
        for nc, n in self.numbered.items():
            k = self.adjacent_bulbs(nc)
            over += max(0, k - n)
            under += max(0, n - k)
        return over, under

    def violated_numbered_cells(self) -> List[Cell]:
        return [nc for nc, n in self.numbered.items() if self.adjacent_bulbs(nc) != n]

    # ---------------------------------------------------------------- verdicts
    def fitness_terms(self) -> Dict[str, int]:
        """Raw penalty terms for GA/MA fitness (all 0 <=> solved)."""
        over, under = self.number_violations()
        return {"unlit": len(self.white_cells) - sum(1 for v in self.light.values() if v),
                "conflicts": self.bulb_conflict_pairs(),
                "num_over": over, "num_under": under,
                "bulbs": len(self.bulbs)}

    def is_valid(self) -> bool:
        """No rule broken so far (partial solutions allowed: unlit / 'under' ignored)."""
        if self.bulb_conflict_pairs():
            return False
        return all(self.adjacent_bulbs(nc) <= n for nc, n in self.numbered.items())

    def is_solved(self) -> bool:
        t = self.fitness_terms()
        return t["unlit"] == t["conflicts"] == t["num_over"] == t["num_under"] == 0

    # -------------------------------------------------- backtracking helpers
    def can_place(self, cell: Cell) -> bool:
        """True if adding a bulb keeps the state valid (no beam clash, no number overflow)."""
        if cell not in self.index or cell in self.bulbs or self.light[cell] > 0:
            return False
        return all(self.adjacent_bulbs(nc) < self.numbered[nc] for nc in self.touching[cell])

    def is_dead_end(self) -> bool:
        """Early pruning: some numbered cell can no longer be satisfied, or a white
        cell can no longer be lit by any placeable bulb."""
        for nc, n in self.numbered.items():
            k = self.adjacent_bulbs(nc)
            if k > n:
                return True
            potential = sum(1 for w in self.adj_white[nc] if w not in self.bulbs and self.light[w] == 0)
            if k + potential < n:
                return True
        for cell in self.white_cells:
            if self.light[cell] == 0 and not any(self.can_place(c) for c in self.coverage[cell]):
                return True
        return False

    # ----------------------------------------------------- chromosome (GA/MA)
    def to_chromosome(self) -> List[int]:
        return [1 if cell in self.bulbs else 0 for cell in self.white_cells]

    def from_chromosome(self, bits: Iterable[int]) -> None:
        self.set_bulbs(cell for cell, b in zip(self.white_cells, bits) if b)

    # ---------------------------------------- deterministic logic (MA repair)
    def _propagate(self, forced: Set[Cell], forbidden: Set[Cell]) -> bool:
        """Basic rules to a fixpoint. Mutates the two sets; False = contradiction.
          R1 numbered cell saturated            -> forbid its other neighbours
          R2 numbered cell needs all free nbrs  -> force them (covers '4', '0' etc.)
          R3 forced bulb                        -> forbid every cell on its beams
          R4 dark cell with a single lighter    -> force that lighter
          R5 dark cell with no lighter left     -> contradiction
        """
        changed = True
        while changed:
            changed = False
            for nc, n in self.numbered.items():
                f = [w for w in self.adj_white[nc] if w in forced]
                free = [w for w in self.adj_white[nc] if w not in forced and w not in forbidden]
                if len(f) > n or len(f) + len(free) < n:
                    return False
                if free and len(f) == n:
                    forbidden.update(free); changed = True
                elif free and len(f) + len(free) == n:
                    forced.update(free); changed = True
            for b in list(forced):
                if b in forbidden:
                    return False
                for c in self.coverage[b]:
                    if c != b and c not in forbidden:
                        forbidden.add(c); changed = True
            for w in self.white_cells:
                cov = self.coverage[w]
                if any(c in forced for c in cov):
                    continue
                opts = [c for c in cov if c not in forbidden]
                if not opts:
                    return False
                if len(opts) == 1:
                    forced.add(opts[0]); changed = True
        return not (forced & forbidden)

    def deduce(self, level: int = 2) -> Tuple[Set[Cell], Set[Cell], bool]:
        """Static logic from the puzzle alone (ignores current bulbs).
        level 1 = basic rules R1-R5.
        level 2 = + failed-literal probing: assume a cell is a bulb / not a bulb,
                  propagate, and if that contradicts, the opposite is certain.
        Returns (forced_bulbs, forbidden_cells, consistent)."""
        forced: Set[Cell] = set()
        forbidden: Set[Cell] = set()
        if not self._propagate(forced, forbidden):
            return forced, forbidden, False
        if level >= 2:
            changed = True
            while changed:
                changed = False
                for x in self.white_cells:
                    if x in forced or x in forbidden:
                        continue
                    f, b = set(forced), set(forbidden) | {x}          # try "x is NOT a bulb"
                    no_ok = self._propagate(f, b)
                    f, b = set(forced) | {x}, set(forbidden)          # try "x IS a bulb"
                    yes_ok = self._propagate(f, b)
                    if not no_ok and not yes_ok:
                        return forced, forbidden, False
                    if not yes_ok:
                        forbidden.add(x)
                    elif not no_ok:
                        forced.add(x)
                    else:
                        continue
                    if not self._propagate(forced, forbidden):
                        return forced, forbidden, False
                    changed = True
        return forced, forbidden, True

    def apply_logic(self, level: int = 2) -> int:
        """Repair: drop bulbs on forbidden cells, add forced bulbs. Returns #changes."""
        forced, forbidden, _ = self.deduce(level)
        n = 0
        for b in list(self.bulbs & forbidden):
            self.remove_bulb(b); n += 1
        for b in forced:
            n += self.place_bulb(b)
        return n

    # --------------------------------------------------- solving / uniqueness
    def solutions(self, limit: int = 2) -> List[FrozenSet[Cell]]:
        """Up to `limit` complete solutions (DFS + propagation). Does not touch current bulbs."""
        found: List[FrozenSet[Cell]] = []

        def rec(forced: Set[Cell], forbidden: Set[Cell]) -> None:
            if len(found) >= limit or not self._propagate(forced, forbidden):
                return
            undecided = [w for w in self.white_cells if w not in forced and w not in forbidden]
            if not undecided:
                chk = self.copy()
                chk.set_bulbs(forced)
                if chk.is_solved():
                    found.append(frozenset(forced))
                return
            x = max(undecided, key=lambda w: len(self.touching[w]))
            rec(forced | {x}, set(forbidden))
            rec(set(forced), forbidden | {x})

        rec(set(), set())
        return found

    def is_unique(self) -> bool:
        return len(self.solutions(2)) == 1

    def solve(self) -> bool:
        """Load the first solution onto the board. False if unsolvable."""
        sols = self.solutions(1)
        if sols:
            self.set_bulbs(sols[0])
        return bool(sols)

    # ----------------------------------------------------------------- output
    def render(self) -> str:
        out = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                v = self.grid[r][c]
                if v == BLACK: row.append("#")
                elif v >= 0: row.append(str(v))
                elif (r, c) in self.bulbs: row.append("*")
                elif self.light[(r, c)]: row.append("+")
                else: row.append(".")
            out.append(" ".join(row))
        return "\n".join(out)

    def plot(self, path: Optional[str] = None, title: str = "Akari") -> None:
        """Graphical view (matplotlib): yellow = lit, gold circle = bulb, red = broken numbered cell."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle, Circle
        fig, ax = plt.subplots(figsize=(self.cols * 0.7 + 0.5, self.rows * 0.7 + 0.5))
        bad = set(self.violated_numbered_cells())
        for r in range(self.rows):
            for c in range(self.cols):
                v = self.grid[r][c]
                if v == WHITE:
                    col = "#fff3a0" if self.light[(r, c)] else "white"
                    ax.add_patch(Rectangle((c, -r - 1), 1, 1, fc=col, ec="gray"))
                    if (r, c) in self.bulbs:
                        clash = self.light[(r, c)] > 1
                        ax.add_patch(Circle((c + .5, -r - .5), .3, fc="red" if clash else "gold", ec="k"))
                else:
                    ax.add_patch(Rectangle((c, -r - 1), 1, 1, fc="black", ec="gray"))
                    if v >= 0:
                        ax.text(c + .5, -r - .5, str(v), ha="center", va="center", fontsize=14,
                                color="red" if (r, c) in bad else "white", weight="bold")
        ax.set_xlim(0, self.cols); ax.set_ylim(-self.rows, 0)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)
        if path:
            fig.savefig(path, dpi=120, bbox_inches="tight")
        else:
            plt.show()
        plt.close(fig)


# ------------------------------------------------------------------ demo/test
if __name__ == "__main__":
    import time

    puzzle = AkariBoard.generate(10, 10, seed=3, unique=True)   # unique solution, minimal clues
    print(puzzle.render(), "\n")
    print("numbered cells:", len(puzzle.numbered), "| unique:", puzzle.is_unique())

    for lvl in (1, 2):                                          # how far pure logic gets
        f, fb, ok = puzzle.deduce(lvl)
        print(f"logic level {lvl}: {len(f)} bulbs forced, {len(fb)} cells excluded, consistent={ok}")

    t = time.time()
    puzzle.solve()
    print(f"\nsolved: {puzzle.is_solved()} ({time.time() - t:.2f}s)")
    print(puzzle.render())
    print(puzzle.fitness_terms())
    puzzle.plot("akari_demo.png", "10x10 Akari - unique solution")
