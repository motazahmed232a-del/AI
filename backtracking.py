
"""
backtracking.py
Akari (Light Up) Puzzle Solver
Using Recursive Backtracking Search.

This solver uses the Board Representation and Game Logic
implemented in akari_board.py.
"""

from typing import Optional, Dict, Tuple, Callable, Any
from akari_board import AkariBoard


Cell = Tuple[int, int]


class BacktrackingSolver:

    def __init__(self):
        self.nodes_explored = 0
        self.backtracks = 0
        self.bulbs_tried = 0
        self.solution_found = False
        self.progress_callback = None

    def reset_stats(self):
        """Reset search statistics."""
        self.nodes_explored = 0
        self.backtracks = 0
        self.bulbs_tried = 0
        self.solution_found = False

    def select_unlit_cell(self, board: AkariBoard):
        """
        Select the most constrained unlit cell.

        The selected cell is the one with the
        smallest number of possible bulb positions.
        """

        best_cell = None
        best_candidates = None

        for cell in board.unlit_cells():



            candidates = [
                position
                for position in board.coverage[cell]
                if board.can_place(position)
            ]


            if not candidates:
                return cell, []


            if (
                best_candidates is None
                or len(candidates) < len(best_candidates)
            ):
                best_cell = cell
                best_candidates = candidates

        return best_cell, best_candidates

    def backtrack(self, board: AkariBoard) -> bool:
        """
        Recursive Backtracking Search.

        Returns True if a complete valid solution is found.
        """

        self.nodes_explored += 1
        if self.progress_callback is not None:
            self.progress_callback({"phase": "search", "board": board.copy(),
                                    "nodes": self.nodes_explored,
                                    "backtracks": self.backtracks,
                                    "bulbs_tried": self.bulbs_tried,
                                    "depth": len(board.bulbs)})





        if not board.unlit_cells():
            if board.is_solved():
                self.solution_found = True
                return True

            return False





        if board.is_dead_end():
            return False





        target, candidates = self.select_unlit_cell(board)

        if target is None or not candidates:
            return False








        candidates.sort(
            key=lambda cell: sum(
                1 for c in board.coverage[cell]
                if board.light[c] == 0
            ),
            reverse=True
        )

        for position in candidates:


            if not board.can_place(position):
                continue

            self.bulbs_tried += 1





            board.place_bulb(position)
            if self.progress_callback is not None:
                self.progress_callback({"phase": "place", "board": board.copy(),
                                        "nodes": self.nodes_explored,
                                        "backtracks": self.backtracks,
                                        "bulbs_tried": self.bulbs_tried,
                                        "depth": len(board.bulbs)})





            if self.backtrack(board):
                return True





            board.remove_bulb(position)
            self.backtracks += 1
            if self.progress_callback is not None:
                self.progress_callback({"phase": "backtrack", "board": board.copy(),
                                        "nodes": self.nodes_explored,
                                        "backtracks": self.backtracks,
                                        "bulbs_tried": self.bulbs_tried,
                                        "depth": len(board.bulbs)})


        return False

    def solve(self, board: AkariBoard, progress_callback=None) -> bool:
        """
        Solve an Akari puzzle.

        The original board is not modified unless
        a valid solution is found.
        """

        self.reset_stats()
        self.progress_callback = progress_callback


        working_board = board.copy()


        working_board.reset()


        result = self.backtrack(working_board)


        if result:
            board.set_bulbs(working_board.bulbs)

        self.solution_found = result
        self.progress_callback = None

        return result

    def get_statistics(self) -> Dict[str, int]:
        """Return search performance statistics."""

        return {
            "Nodes Explored": self.nodes_explored,
            "Bulbs Tried": self.bulbs_tried,
            "Backtracks": self.backtracks,
            "Solution Found": self.solution_found
        }

