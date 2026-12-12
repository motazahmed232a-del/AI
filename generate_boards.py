import random
from typing import Optional, Set, Tuple

from akari_board import AkariBoard, Cell, WHITE


def generate_akari_board(rows: int, cols: Optional[int] = None,
                         black_ratio: float = 0.2,
                         clue_ratio: float = 0.6,
                         seed: Optional[int] = None) -> AkariBoard:
    if cols is None:
        cols = rows
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be positive")
    if not 0 <= black_ratio <= 1:
        raise ValueError("black_ratio must be between 0 and 1")
    if not 0 <= clue_ratio <= 1:
        raise ValueError("clue_ratio must be between 0 and 1")

    rng = random.Random(seed)
    grid = [[WHITE for _ in range(cols)] for _ in range(rows)]
    bulbs: Set[Cell] = set()
    fixed_black = 0

    if rows == cols and rows >= 3:
        middle = rows // 2
        grid[middle][middle] = -1
        fixed_black = 1
        bulbs.update({
            (middle - 1, middle),
            (middle + 1, middle),
            (middle, middle - 1),
            (middle, middle + 1),
        })
        other_rows = [row for row in range(rows)
                      if row not in (middle - 1, middle, middle + 1)]
        other_cols = [col for col in range(cols)
                      if col not in (middle - 1, middle, middle + 1)]
        for row, col in zip(other_rows, rng.sample(other_cols, len(other_cols))):
            bulbs.add((row, col))
    elif rows <= cols:
        for row, col in enumerate(rng.sample(range(cols), rows)):
            bulbs.add((row, col))
    else:
        for col, row in enumerate(rng.sample(range(rows), cols)):
            bulbs.add((row, col))

    target_black = round(rows * cols * black_ratio)
    candidates = [
        (row, col)
        for row in range(rows)
        for col in range(cols)
        if (row, col) not in bulbs and grid[row][col] == WHITE
    ]
    rng.shuffle(candidates)

    def all_white_cells_lit() -> bool:
        for row in range(rows):
            for col in range(cols):
                if grid[row][col] != WHITE:
                    continue
                lit = (row, col) in bulbs
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    r, c = row + dr, col + dc
                    while 0 <= r < rows and 0 <= c < cols:
                        if grid[r][c] != WHITE:
                            break
                        if (r, c) in bulbs:
                            lit = True
                            break
                        r += dr
                        c += dc
                    if lit:
                        break
                if not lit:
                    return False
        return True

    black_count = fixed_black
    for row, col in candidates:
        if black_count >= target_black:
            break
        grid[row][col] = -1
        if all_white_cells_lit():
            black_count += 1
        else:
            grid[row][col] = WHITE

    for row in range(rows):
        for col in range(cols):
            if grid[row][col] != -1 or rng.random() >= clue_ratio:
                continue
            adjacent_bulbs = sum(
                (row + dr, col + dc) in bulbs
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= row + dr < rows and 0 <= col + dc < cols
            )
            grid[row][col] = adjacent_bulbs

    return AkariBoard(grid)


if __name__ == "__main__":
    board = generate_akari_board(8, black_ratio=0.2, clue_ratio=0.6, seed=1)
    print(board.render())
