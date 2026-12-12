"""
akari_board.py -- Akari board representation and shared rule checking.

This module stores the puzzle, tracks bulbs and lighting, checks Akari rules,
calculates fitness terms for the search algorithms, and renders a text board.
Algorithm implementations belong in their own modules.

Cell encoding (ints):
    WHITE = -2      empty cell that can hold a bulb / be lit
    BLACK = -1      black cell without a number
    0..4            black cell with a number (bulbs required in its 4 neighbours)

Text format (for from_strings):  '.' white | '#' black | '0'-'4' numbered black
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

WHITE, BLACK = -2, -1
Cell = Tuple[int, int]
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class AkariBoard:
    # ------------------------------------------------------------------ setup
    def __init__(self, grid: List[List[int]]):
        if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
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
        rows = []
        for line in lines:
            text = line.strip()
            if not text:
                continue
            invalid = next((ch for ch in text if ch not in conv), None)
            if invalid is not None:
                raise ValueError(f"invalid puzzle character: {invalid!r}")
            rows.append([conv[ch] for ch in text])
        return cls(rows)

    @classmethod
    def generate(cls, rows: int, cols: Optional[int] = None,
                 black_ratio: float = 0.2, clue_ratio: float = 0.6,
                 seed: Optional[int] = None) -> "AkariBoard":
        from generate_boards import generate_akari_board

        return generate_akari_board(
            rows=rows,
            cols=cols,
            black_ratio=black_ratio,
            clue_ratio=clue_ratio,
            seed=seed,
        )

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

    def can_place(self, cell: Cell) -> bool:
        if cell not in self.index or cell in self.bulbs:
            return False
        if self.seg_bulbs[self.row_seg[cell]] > 0:
            return False
        if self.seg_bulbs[self.col_seg[cell]] > 0:
            return False
        for numbered_cell in self.touching[cell]:
            if self.adjacent_bulbs(numbered_cell) >= self.numbered[numbered_cell]:
                return False
        return True

    def is_dead_end(self) -> bool:
        for numbered_cell, required in self.numbered.items():
            placed = self.adjacent_bulbs(numbered_cell)
            if placed > required:
                return True
            possible = sum(
                1 for cell in self.adj_white[numbered_cell]
                if self.can_place(cell)
            )
            if placed + possible < required:
                return True

        for cell in self.unlit_cells():
            if not any(self.can_place(position) for position in self.coverage[cell]):
                return True

        return False

    def set_bulbs(self, cells: Iterable[Cell]) -> None:
        cells = list(cells)
        invalid = [cell for cell in cells if cell not in self.index]
        if invalid:
            raise ValueError(f"not a white cell: {invalid[0]}")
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
                else: row.append(".")
            out.append(" ".join(row))
        return "\n".join(out)
