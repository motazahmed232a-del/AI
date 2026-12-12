import queue
import threading
from time import perf_counter
import tkinter as tk
from tkinter import messagebox, ttk

from akari_board import AkariBoard
from backtracking import BacktrackingSolver
from genetic_algorithm import GeneticAlgorithmSolver
from memetic_algorithm import MemeticAlgorithmSolver


class AkariApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Akari - Light Up")
        self.root.geometry("900x740")
        self.root.minsize(700, 620)
        self.results_queue = queue.Queue()
        self.display_board = None
        self.current_puzzle = None
        self.generated_size = None

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#172033")
        style.configure("TLabel", background="#172033", foreground="#E8EEF8")
        style.configure("TLabelframe", background="#172033", foreground="#E8EEF8")
        style.configure("TLabelframe.Label", background="#172033", foreground="#F6C85F")
        style.configure("TButton", padding=(12, 7))
        style.configure("TNotebook", background="#172033", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 8))
        style.configure(
            "Results.Treeview",
            background="#0E1625",
            fieldbackground="#0E1625",
            foreground="#DCE6F4",
            rowheight=32,
            borderwidth=0,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Results.Treeview.Heading",
            background="#293850",
            foreground="#FFD166",
            font=("Segoe UI", 9, "bold"),
            padding=(8, 8),
        )

        frame = ttk.Frame(root, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(
            frame,
            text="AKARI  /  LIGHT UP",
            font=("Segoe UI", 18, "bold"),
            foreground="#F6C85F",
        ).pack(anchor="w", pady=(0, 10))

        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=(0, 10))

        ttk.Label(controls, text="Algorithm:").pack(side="left")
        self.algorithm = tk.StringVar(value="All (compare)")
        self.algorithm_box = ttk.Combobox(
            controls,
            textvariable=self.algorithm,
            values=("Backtracking", "Genetic Algorithm", "Memetic Algorithm", "All (compare)"),
            state="readonly",
            width=22,
        )
        self.algorithm_box.pack(side="left", padx=(6, 18))

        ttk.Label(controls, text="Puzzle size:").pack(side="left")
        self.size = tk.IntVar(value=5)
        self.size_box = ttk.Spinbox(
            controls,
            from_=2,
            to=20,
            textvariable=self.size,
            width=5,
        )
        self.size_box.pack(side="left", padx=6)

        self.generate_button = ttk.Button(
            controls,
            text="Generate",
            command=self.generate_puzzle,
        )
        self.generate_button.pack(side="left", padx=(10, 0))
        self.solve_button = ttk.Button(
            controls,
            text="Solve",
            command=self.start_solve,
            state="disabled",
        )
        self.solve_button.pack(side="left", padx=(10, 0))

        self.status = tk.StringVar(value="Choose an algorithm and puzzle size.")
        ttk.Label(frame, textvariable=self.status).pack(anchor="w", pady=(0, 6))

        self.tabs = ttk.Notebook(frame)
        self.tabs.pack(fill="both", expand=True)

        board_panel = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(board_panel, text="Solution Board")
        self.board_canvas = tk.Canvas(
            board_panel,
            height=390,
            background="#111827",
            highlightthickness=0,
        )
        self.board_canvas.pack(fill="both", expand=True)
        self.board_canvas.bind("<Configure>", self.redraw_board)
        self.display_label = tk.StringVar(value="Run a solver to see the board.")
        ttk.Label(board_panel, textvariable=self.display_label).pack(anchor="w", pady=(6, 0))

        results_panel = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(results_panel, text="Results")
        self.result_summary = tk.StringVar(value="Results will appear here after solving.")
        ttk.Label(
            results_panel,
            textvariable=self.result_summary,
            font=("Segoe UI", 12, "bold"),
            foreground="#F6C85F",
        ).pack(anchor="w", pady=(4, 12))
        columns = (
            "algorithm", "solved", "fitness", "runtime", "generations",
            "nodes", "backtracks", "local_moves",
        )
        self.results_table = ttk.Treeview(
            results_panel,
            columns=columns,
            show="headings",
            style="Results.Treeview",
        )
        headings = {
            "algorithm": "Algorithm",
            "solved": "Solved",
            "fitness": "Fitness",
            "runtime": "Time (s)",
            "generations": "Generations",
            "nodes": "Nodes",
            "backtracks": "Backtracks",
            "local_moves": "Local moves",
        }
        widths = {
            "algorithm": 145,
            "solved": 70,
            "fitness": 75,
            "runtime": 95,
            "generations": 100,
            "nodes": 75,
            "backtracks": 85,
            "local_moves": 90,
        }
        for column in columns:
            self.results_table.heading(column, text=headings[column])
            self.results_table.column(column, width=widths[column], anchor="center")
        self.results_table.tag_configure("solved", background="#173B36")
        self.results_table.tag_configure("incomplete", background="#493522")
        self.results_table.pack(fill="both", expand=True)
        ttk.Label(
            results_panel,
            text="Fitness 0 means the puzzle is solved. Lower runtime is faster.",
            foreground="#AAB8CA",
        ).pack(anchor="w", pady=(10, 0))

    def start_solve(self):
        try:
            size = int(self.size.get())
            if not 2 <= size <= 20:
                raise ValueError
        except (ValueError, tk.TclError):
            messagebox.showerror("Invalid size", "Enter a puzzle size from 2 to 20.")
            return

        if self.current_puzzle is None:
            messagebox.showinfo("Generate a puzzle", "Click Generate before solving.")
            return
        if size != self.generated_size:
            messagebox.showinfo(
                "Generate a new puzzle",
                "The size changed. Click Generate to create a puzzle of this size.",
            )
            return

        selected = self.algorithm.get()
        self.generate_button.configure(state="disabled")
        self.solve_button.configure(state="disabled")
        self.status.set("Solving generated puzzle...")
        self.tabs.select(0)
        self.display_board = self.current_puzzle.copy()
        self.display_label.set("Puzzle is being solved...")
        self.draw_board(self.display_board)
        self.result_summary.set("Solving the selected puzzle...")
        for item in self.results_table.get_children():
            self.results_table.delete(item)
        thread = threading.Thread(
            target=self.solve_puzzle,
            args=(self.current_puzzle.copy(), selected),
            daemon=True,
        )
        thread.start()
        self.root.after(100, self.check_result)

    def generate_puzzle(self):
        try:
            size = int(self.size.get())
            if not 2 <= size <= 20:
                raise ValueError
            puzzle = AkariBoard.generate(
                rows=size,
                black_ratio=0.2,
                clue_ratio=0.6,
            )
        except (ValueError, tk.TclError):
            messagebox.showerror("Invalid size", "Enter a puzzle size from 2 to 20.")
            return
        except Exception as error:
            messagebox.showerror("Generator error", str(error))
            return

        self.current_puzzle = puzzle
        self.generated_size = size
        self.display_board = puzzle.copy()
        self.display_label.set("New puzzle generated. Ready to solve.")
        self.status.set(f"Generated a {size}x{size} puzzle.")
        self.solve_button.configure(state="normal")
        self.result_summary.set("Solve the generated puzzle to see results.")
        for item in self.results_table.get_children():
            self.results_table.delete(item)
        self.draw_board(self.display_board)
        self.tabs.select(0)

    def solve_puzzle(self, puzzle, selected):
        try:
            algorithms = {
                "Backtracking": ["backtracking"],
                "Genetic Algorithm": ["ga"],
                "Memetic Algorithm": ["ma"],
                "All (compare)": ["backtracking", "ga", "ma"],
            }[selected]
            summaries = []

            for name in algorithms:
                board = puzzle.copy()
                if name == "backtracking":
                    solver = BacktrackingSolver()
                elif name == "ga":
                    solver = GeneticAlgorithmSolver(
                        population_size=100,
                        max_generations=500,
                        seed=42,
                    )
                else:
                    solver = MemeticAlgorithmSolver(
                        population_size=100,
                        max_generations=500,
                        local_search_steps=10,
                        seed=42,
                    )

                started = perf_counter()
                solver.solve(board)
                elapsed = perf_counter() - started
                terms = board.fitness_terms()
                fitness = (
                    terms["unlit"] + 2 * terms["conflicts"]
                    + 2 * (terms["num_over"] + terms["num_under"])
                )
                solved = board.is_solved() and board.is_valid()
                generations = ""
                local_moves = ""
                nodes = ""
                backtracks = ""
                if name == "backtracking":
                    stats = solver.get_statistics()
                    nodes = stats["Nodes Explored"]
                    backtracks = stats["Backtracks"]
                else:
                    generations = solver.generations_run
                if name == "ma":
                    local_moves = solver.local_search_moves
                summaries.append({
                    "name": {
                        "backtracking": "Backtracking",
                        "ga": "Genetic Algorithm",
                        "ma": "Memetic Algorithm",
                    }[name],
                    "board": board,
                    "solved": solved,
                    "fitness": fitness,
                    "elapsed": elapsed,
                    "generations": generations,
                    "nodes": nodes,
                    "backtracks": backtracks,
                    "local_moves": local_moves,
                })

            display = min(summaries, key=lambda item: (not item["solved"], item["fitness"]))
            self.results_queue.put((True, (summaries, display)))
        except Exception as error:
            self.results_queue.put((False, str(error)))

    def check_result(self):
        try:
            succeeded, result = self.results_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self.check_result)
            return

        self.generate_button.configure(state="normal")
        self.solve_button.configure(
            state="normal" if self.current_puzzle is not None else "disabled"
        )
        if succeeded:
            self.status.set("Finished.")
            summaries, display = result
            board = display["board"]
            self.display_board = board
            self.display_label.set(f"Showing {display['name'].upper()} solution")
            self.draw_board(board)
            solved_count = sum(item["solved"] for item in summaries)
            self.result_summary.set(
                f"{solved_count} of {len(summaries)} solver(s) found a valid solution"
            )
            for item in summaries:
                values = (
                    item["name"],
                    "Yes" if item["solved"] else "No",
                    item["fitness"],
                    f"{item['elapsed']:.6f}",
                    item["generations"] if item["generations"] != "" else "N/A",
                    item["nodes"] if item["nodes"] != "" else "N/A",
                    item["backtracks"] if item["backtracks"] != "" else "N/A",
                    item["local_moves"] if item["local_moves"] != "" else "N/A",
                )
                tag = "solved" if item["solved"] else "incomplete"
                self.results_table.insert("", "end", values=values, tags=(tag,))
            self.tabs.select(1)
        else:
            self.status.set("Could not finish solving.")
            messagebox.showerror("Solver error", result)

    def redraw_board(self, _event=None):
        if self.display_board is not None:
            self.draw_board(self.display_board)

    def draw_board(self, board):
        canvas = self.board_canvas
        canvas.delete("all")
        canvas.update_idletasks()
        width = max(canvas.winfo_width(), 300)
        height = max(canvas.winfo_height(), 300)
        margin = 28
        cell = min(
            (width - 2 * margin) / board.cols,
            (height - 2 * margin) / board.rows,
        )
        left = (width - cell * board.cols) / 2
        top = (height - cell * board.rows) / 2

        for row in range(board.rows):
            for col in range(board.cols):
                x1 = left + col * cell
                y1 = top + row * cell
                x2 = x1 + cell
                y2 = y1 + cell
                value = board.grid[row][col]
                position = (row, col)

                if value == -1 or value >= 0:
                    fill = "#344257" if value == -1 else "#47566D"
                    canvas.create_rectangle(
                        x1, y1, x2, y2,
                        fill=fill,
                        outline="#1A2435",
                        width=2,
                    )
                    if value >= 0:
                        canvas.create_text(
                            (x1 + x2) / 2,
                            (y1 + y2) / 2,
                            text=str(value),
                            fill="#FFD166",
                            font=("Segoe UI", max(10, int(cell * 0.42)), "bold"),
                        )
                    else:
                        inset = cell * 0.17
                        canvas.create_rectangle(
                            x1 + inset, y1 + inset, x2 - inset, y2 - inset,
                            fill="#253247",
                            outline="",
                        )
                else:
                    lit = board.light.get(position, 0) > 0
                    fill = "#FFF0B3" if lit else "#E6ECF2"
                    canvas.create_rectangle(
                        x1, y1, x2, y2,
                        fill=fill,
                        outline="#B5C1CE",
                        width=1,
                    )
                    if position in board.bulbs:
                        radius = cell * 0.31
                        cx = (x1 + x2) / 2
                        cy = (y1 + y2) / 2
                        canvas.create_oval(
                            cx - radius, cy - radius, cx + radius, cy + radius,
                            fill="#F5A623",
                            outline="#D18B18",
                            width=2,
                        )
                        inner = radius * 0.56
                        canvas.create_oval(
                            cx - inner, cy - inner, cx + inner, cy + inner,
                            fill="#FFF9E8",
                            outline="",
                        )

        canvas.create_text(
            width / 2,
            12,
            text="★  BULB     GOLD  LIT CELL     LIGHT  EMPTY CELL",
            fill="#C9D5E5",
            font=("Segoe UI", 9, "bold"),
        )


def main():
    root = tk.Tk()
    AkariApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
