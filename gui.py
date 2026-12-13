"""AKARI STUDIO - CustomTkinter interface for the Akari AI project.

The existing solver modules and board representation are intentionally kept
separate from this GUI. Run with: python main.py
"""
from __future__ import annotations

import queue
import threading
import traceback
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, Optional

import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox

from akari_board import AkariBoard
from backtracking import BacktrackingSolver
from genetic_algorithm import GeneticAlgorithmSolver
from memetic_algorithm import MemeticAlgorithmSolver

try:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# ------------------------------- visual theme -------------------------------
BG = "#0B1220"
PANEL = "#111C2E"
PANEL_2 = "#17243A"
BORDER = "#263750"
TEXT = "#E8EEF8"
MUTED = "#91A2BA"
GOLD = "#F4C75E"
BLUE = "#5B9CF5"
PURPLE = "#A78BFA"
GREEN = "#45C49A"
RED = "#F07178"
CELL_WHITE = "#DCE6F2"
CELL_LIT = "#FFF0B8"
CELL_BULB = "#F4C75E"
CELL_BLACK = "#202B3D"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class _StopRequested(Exception):
    """Internal signal used to stop a solver at its next progress checkpoint."""


@dataclass
class SolverResult:
    name: str
    solved: bool
    runtime: float
    fitness: int
    board: AkariBoard
    stats: Dict[str, Any]
    history: list


class AkariApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AKARI STUDIO | Intelligent Puzzle Solver")
        self.geometry("1440x900")
        self.minsize(1120, 740)
        self.configure(fg_color=BG)

        self.events: queue.Queue = queue.Queue()
        self.current_puzzle: Optional[AkariBoard] = None
        self.results: Dict[str, SolverResult] = {}
        self.worker: Optional[threading.Thread] = None
        self.busy = False
        self.active_page = "solver"
        self.board_canvas: Optional[tk.Canvas] = None
        self.chart_canvas = None
        self.parameters = {
            "population_size": 100, "max_generations": 500, "crossover_rate": 0.85,
            "mutation_rate": None, "tournament_size": 3, "elite_count": 2,
            "restarts": 3, "local_search_steps": 10,
        }

        self._build_shell()
        self._build_solver_page()
        self._build_results_page()
        self.show_page("solver")
        self.generate_puzzle()
        self.after(100, self._poll_events)

    # -------------------------------- shell ---------------------------------
    def _build_shell(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = ctk.CTkFrame(self, width=238, corner_radius=0, fg_color="#0E192A")
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        ctk.CTkLabel(self.sidebar, text="WORKSPACE", text_color="#657893", font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=22, pady=(0, 10))
        self.nav_solver = self._nav_button("▦", "Puzzle Solver", "solver")
        self.nav_results = self._nav_button("▤", "Results & Analytics", "results")

        ctk.CTkFrame(self.sidebar, height=1, fg_color=BORDER).pack(fill="x", padx=18, pady=22)
        ctk.CTkLabel(self.sidebar, text="PROJECT ALGORITHMS", text_color="#657893", font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=22, pady=(0, 12))
        self._algorithm_badge("⌘", "Backtracking", BLUE)
        self._algorithm_badge("◈", "Genetic Algorithm", PURPLE)
        self._algorithm_badge("✧", "Memetic Algorithm", GOLD)

        self.content = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self.solver_page = ctk.CTkFrame(self.content, fg_color=BG, corner_radius=0)
        self.results_page = ctk.CTkFrame(self.content, fg_color=BG, corner_radius=0)

    def _nav_button(self, icon: str, label: str, page: str):
        btn = ctk.CTkButton(self.sidebar, text=f"{icon}   {label}", anchor="w", height=43,
                            corner_radius=9, fg_color="transparent", hover_color=PANEL_2,
                            text_color=MUTED, font=ctk.CTkFont(size=13),
                            command=lambda: self.show_page(page))
        btn.pack(fill="x", padx=13, pady=3)
        return btn

    def _algorithm_badge(self, icon: str, label: str, color: str):
        row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        row.pack(fill="x", padx=23, pady=5)
        ctk.CTkLabel(row, text=icon, text_color=color, font=ctk.CTkFont(size=16, weight="bold"), width=22).pack(side="left")
        ctk.CTkLabel(row, text=label, text_color="#B8C5D8", font=ctk.CTkFont(size=12)).pack(side="left", padx=8)

    def show_page(self, page: str):
        self.active_page = page
        self.solver_page.grid_forget()
        self.results_page.grid_forget()
        target = self.solver_page if page == "solver" else self.results_page
        target.grid(row=0, column=0, sticky="nsew")
        self.nav_solver.configure(fg_color=PANEL_2 if page == "solver" else "transparent", text_color=TEXT if page == "solver" else MUTED)
        self.nav_results.configure(fg_color=PANEL_2 if page == "results" else "transparent", text_color=TEXT if page == "results" else MUTED)
        if page == "results":
            self.refresh_results_page()

    # ------------------------------ solver page ------------------------------
    def _build_solver_page(self):
        page = self.solver_page
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(page, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=28, pady=(25, 17))
        title_area = ctk.CTkFrame(header, fg_color="transparent")
        title_area.pack(side="left")
        ctk.CTkLabel(title_area, text="Puzzle Solver", font=ctk.CTkFont(size=27, weight="bold"), text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(title_area, text="Generate an Akari board, choose an AI strategy, and explore its solution.", text_color=MUTED, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=(4, 0))
        self.status_badge = ctk.CTkLabel(header, text="●  READY", text_color=GREEN, fg_color="#12352F", corner_radius=20, padx=14, pady=8, font=ctk.CTkFont(size=10, weight="bold"))
        self.status_badge.pack(side="right", anchor="n")

        toolbar = ctk.CTkFrame(page, fg_color=PANEL, corner_radius=14, border_width=1, border_color=BORDER)
        toolbar.grid(row=1, column=0, sticky="ew", padx=28, pady=(0, 16))
        toolbar.grid_columnconfigure(8, weight=1)
        ctk.CTkLabel(toolbar, text="BOARD SIZE", text_color=MUTED, font=ctk.CTkFont(size=9, weight="bold")).grid(row=0, column=0, padx=(16, 7), pady=(12, 3), sticky="w")
        self.size_var = tk.StringVar(value="7")
        self.size_menu = ctk.CTkOptionMenu(toolbar, values=[str(x) for x in range(4, 16)], variable=self.size_var, width=76, height=32, fg_color=PANEL_2, button_color="#304866")
        self.size_menu.grid(row=1, column=0, padx=(16, 12), pady=(0, 13), sticky="w")

        ctk.CTkLabel(toolbar, text="ALGORITHM", text_color=MUTED, font=ctk.CTkFont(size=9, weight="bold")).grid(row=0, column=1, padx=7, pady=(12, 3), sticky="w")
        self.algorithm_var = tk.StringVar(value="All (Compare)")
        self.algorithm_menu = ctk.CTkOptionMenu(toolbar, values=["Backtracking", "Genetic Algorithm", "Memetic Algorithm", "All (Compare)"], variable=self.algorithm_var, width=190, height=32, fg_color=PANEL_2, button_color="#304866", command=self._algorithm_changed)
        self.algorithm_menu.grid(row=1, column=1, padx=7, pady=(0, 13), sticky="w")

        self.generate_btn = ctk.CTkButton(toolbar, text="＋  Generate Puzzle", width=145, height=36, fg_color="#263D5B", hover_color="#345477", command=self.generate_puzzle)
        self.generate_btn.grid(row=1, column=2, padx=8, pady=(0, 13))
        self.solve_btn = ctk.CTkButton(toolbar, text="▶  Solve Puzzle", width=135, height=36, fg_color=GOLD, hover_color="#DDB24D", text_color="#1B2432", font=ctk.CTkFont(size=12, weight="bold"), command=self.start_solving)
        self.solve_btn.grid(row=1, column=3, padx=(4, 15), pady=(0, 13))
        self.settings_btn = ctk.CTkButton(toolbar, text="⚙  Parameters", width=115, height=36, fg_color="transparent", border_width=1, border_color=BORDER, hover_color=PANEL_2, command=self.open_settings)
        self.settings_btn.grid(row=1, column=4, padx=4, pady=(0, 13))

        body = ctk.CTkFrame(page, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew", padx=28, pady=(0, 25))
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        board_card = ctk.CTkFrame(body, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER)
        board_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        board_card.grid_rowconfigure(1, weight=1)
        board_card.grid_columnconfigure(0, weight=1)
        board_head = ctk.CTkFrame(board_card, fg_color="transparent")
        board_head.grid(row=0, column=0, sticky="ew", padx=19, pady=(16, 7))
        ctk.CTkLabel(board_head, text="PUZZLE BOARD", text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold")).pack(side="left")
        self.board_dimensions = ctk.CTkLabel(board_head, text="— × —", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.board_dimensions.pack(side="right")
        canvas_wrap = ctk.CTkFrame(board_card, fg_color="#0A1220", corner_radius=12)
        canvas_wrap.grid(row=1, column=0, sticky="nsew", padx=16, pady=8)
        canvas_wrap.grid_rowconfigure(0, weight=1)
        canvas_wrap.grid_columnconfigure(0, weight=1)
        self.board_canvas = tk.Canvas(canvas_wrap, bg="#0A1220", highlightthickness=0)
        self.board_canvas.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.board_canvas.bind("<Configure>", lambda _e: self.draw_board())
        legend = ctk.CTkFrame(board_card, fg_color="transparent")
        legend.grid(row=2, column=0, sticky="ew", padx=18, pady=(5, 15))
        for label, color in [("White cell", CELL_WHITE), ("Illuminated", CELL_LIT), ("Bulb", GOLD), ("Black / clue", CELL_BLACK)]:
            item = ctk.CTkFrame(legend, fg_color="transparent")
            item.pack(side="left", padx=(0, 13))
            swatch = ctk.CTkFrame(item, width=10, height=10, fg_color=color, corner_radius=2)
            swatch.pack(side="left", padx=(0, 5))
            ctk.CTkLabel(item, text=label, text_color=MUTED, font=ctk.CTkFont(size=9)).pack(side="left")

        right = ctk.CTkFrame(body, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(2, weight=1)

        progress_card = ctk.CTkFrame(right, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER)
        progress_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ctk.CTkLabel(progress_card, text="SOLVING STATUS", text_color=MUTED, font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w", padx=16, pady=(14, 5))
        self.progress_title = ctk.CTkLabel(progress_card, text="Waiting for a run", text_color=TEXT, font=ctk.CTkFont(size=16, weight="bold"))
        self.progress_title.pack(anchor="w", padx=16)
        self.progress_bar = ctk.CTkProgressBar(progress_card, height=8, progress_color=GOLD)
        self.progress_bar.pack(fill="x", padx=16, pady=(12, 5))
        self.progress_bar.set(0)
        self.progress_detail = ctk.CTkLabel(progress_card, text="Generate a puzzle and start an algorithm.", text_color=MUTED, font=ctk.CTkFont(size=10))
        self.progress_detail.pack(anchor="w", padx=16, pady=(0, 14))

        metrics = ctk.CTkFrame(right, fg_color="transparent")
        metrics.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        metrics.grid_columnconfigure((0, 1), weight=1)
        self.metric_fitness = self._metric_card(metrics, 0, 0, "BEST FITNESS", "—", GOLD)
        self.metric_time = self._metric_card(metrics, 0, 1, "RUNTIME", "—", BLUE)
        self.metric_status = self._metric_card(metrics, 1, 0, "SOLUTION", "—", GREEN)
        self.metric_bulbs = self._metric_card(metrics, 1, 1, "BULBS", "—", PURPLE)

        info_card = ctk.CTkFrame(right, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER)
        info_card.grid(row=2, column=0, sticky="nsew")
        ctk.CTkLabel(info_card, text="RUN DETAILS", text_color=MUTED, font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w", padx=16, pady=(14, 8))
        self.run_details = ctk.CTkTextbox(info_card, fg_color="#0D1727", text_color="#C8D5E7", border_width=0, corner_radius=9, font=ctk.CTkFont("Consolas", 11), wrap="word")
        self.run_details.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._set_details("No algorithm has run yet.\n\nChoose an algorithm and press Solve Puzzle.")

    def _metric_card(self, parent, row, col, label, value, accent):
        card = ctk.CTkFrame(parent, fg_color=PANEL, corner_radius=13, border_width=1, border_color=BORDER)
        card.grid(row=row, column=col, sticky="ew", padx=(0, 6) if col == 0 else (6, 0), pady=(0, 6))
        ctk.CTkLabel(card, text=label, text_color=MUTED, font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w", padx=12, pady=(10, 2))
        value_label = ctk.CTkLabel(card, text=value, text_color=accent, font=ctk.CTkFont(size=20, weight="bold"))
        value_label.pack(anchor="w", padx=12, pady=(0, 10))
        return value_label

    def _algorithm_changed(self, _value=None):
        selected = self.algorithm_var.get()
        self.settings_btn.configure(state="normal" if selected in ("Genetic Algorithm", "Memetic Algorithm", "All (Compare)") else "disabled")

    # ------------------------------- settings --------------------------------
    def open_settings(self):
        win = ctk.CTkToplevel(self)
        win.title("Algorithm Parameters")
        win.geometry("540x760")
        win.minsize(480, 620)
        win.resizable(True, True)
        win.configure(fg_color=BG)
        win.transient(self)
        win.grab_set()

        ctk.CTkLabel(
            win, text="Evolutionary Parameters",
            font=ctk.CTkFont(size=22, weight="bold"), text_color=TEXT
        ).pack(anchor="w", padx=24, pady=(20, 4))
        ctk.CTkLabel(
            win,
            text="Changes apply to the next GA / MA run. Scroll to see all settings.",
            text_color=MUTED, font=ctk.CTkFont(size=11), wraplength=470,
            justify="left"
        ).pack(anchor="w", padx=24, pady=(0, 12))

        fields = [
            ("Population size", "population", str(self.parameters["population_size"])),
            ("Maximum generations per restart", "generations", str(self.parameters["max_generations"])),
            ("Crossover rate (0–1)", "crossover", str(self.parameters["crossover_rate"])),
            ("Mutation rate (blank = auto 1/n)", "mutation", "" if self.parameters["mutation_rate"] is None else str(self.parameters["mutation_rate"])),
            ("Tournament size", "tournament", str(self.parameters["tournament_size"])),
            ("Elite count", "elite", str(self.parameters["elite_count"])),
            ("Restarts", "restarts", str(self.parameters["restarts"])),
            ("MA local search steps (blank = until no improvement)", "local_steps", "" if self.parameters["local_search_steps"] is None else str(self.parameters["local_search_steps"])),
        ]
        self.param_entries = {}

        # The scrollable form keeps every parameter reachable on smaller screens.
        form = ctk.CTkScrollableFrame(
            win, fg_color=PANEL, corner_radius=13,
            scrollbar_button_color=BORDER,
            scrollbar_button_hover_color=GOLD
        )
        form.pack(fill="both", expand=True, padx=20, pady=(0, 12))

        for label, key, default in fields:
            row = ctk.CTkFrame(form, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=7)
            ctk.CTkLabel(
                row, text=label, text_color="#C8D5E7",
                font=ctk.CTkFont(size=11), anchor="w"
            ).pack(anchor="w", pady=(0, 4))
            entry = ctk.CTkEntry(row, height=34, fg_color="#0D1727", border_color=BORDER)
            entry.pack(fill="x")
            entry.insert(0, default)
            self.param_entries[key] = entry

        # Fixed footer: action buttons remain visible while the form scrolls.
        footer = ctk.CTkFrame(win, fg_color="transparent")
        footer.pack(fill="x", padx=20, pady=(0, 18))
        ctk.CTkButton(
            footer, text="Cancel", width=110, height=40,
            fg_color="transparent", border_width=1, border_color=BORDER,
            hover_color=PANEL_2, text_color=TEXT,
            command=win.destroy
        ).pack(side="right", padx=(8, 0))
        ctk.CTkButton(
            footer, text="Apply & Save", height=40,
            fg_color=GOLD, hover_color="#DDB24D", text_color="#182233",
            font=ctk.CTkFont(weight="bold"),
            command=lambda: self._validate_settings(win)
        ).pack(side="right")

    def _validate_settings(self, win):
        try:
            def val(key):
                return self.param_entries[key].get().strip()
            p = {
                "population_size": int(val("population")),
                "max_generations": int(val("generations")),
                "crossover_rate": float(val("crossover")),
                "mutation_rate": float(val("mutation")) if val("mutation") else None,
                "tournament_size": int(val("tournament")),
                "elite_count": int(val("elite")),
                "restarts": int(val("restarts")),
                "local_search_steps": int(val("local_steps")) if val("local_steps") else None,
            }
            if p["population_size"] < 1 or p["max_generations"] < 0 or not 0 <= p["crossover_rate"] <= 1:
                raise ValueError("Population must be positive, generations non-negative, and crossover between 0 and 1.")
            if p["mutation_rate"] is not None and not 0 <= p["mutation_rate"] <= 1:
                raise ValueError("Mutation rate must be between 0 and 1.")
            if not 1 <= p["tournament_size"] <= p["population_size"]:
                raise ValueError("Tournament size must be between 1 and population size.")
            if not 0 <= p["elite_count"] <= p["population_size"] or p["restarts"] < 1:
                raise ValueError("Elite count or restart count is invalid.")
            if p["local_search_steps"] is not None and p["local_search_steps"] < 0:
                raise ValueError("Local search steps cannot be negative.")
        except (ValueError, KeyError) as exc:
            messagebox.showerror("Invalid parameters", str(exc), parent=win)
            return
        self.parameters = p
        win.destroy()
        self.progress_detail.configure(text="Algorithm parameters updated and saved for the next run.")

    def _read_parameters(self):
        return dict(self.parameters)

    # ----------------------------- puzzle display ----------------------------
    def generate_puzzle(self):
        if self.busy:
            return
        try:
            size = int(self.size_var.get())
            self.current_puzzle = AkariBoard.generate(size, black_ratio=0.20, clue_ratio=0.60)
        except Exception as exc:
            messagebox.showerror("Puzzle generation failed", str(exc))
            return
        self.results.clear()
        self.board_dimensions.configure(text=f"{self.current_puzzle.rows} × {self.current_puzzle.cols}")
        self.progress_title.configure(text="New puzzle generated")
        self.progress_detail.configure(text=f"{len(self.current_puzzle.white_cells)} playable cells · Ready to solve")
        self.progress_bar.set(0)
        self.status_badge.configure(text="●  READY", text_color=GREEN, fg_color="#12352F")
        self._set_metric_values("—", "—", "—", "—")
        self._set_details("A new puzzle has been generated automatically.\n\nSelect an algorithm and press Solve Puzzle.\n\nPuzzle generation uses the project's existing AkariBoard.generate() function.")
        self.draw_board()

    def draw_board(self, board: Optional[AkariBoard] = None):
        if self.board_canvas is None or self.current_puzzle is None:
            return
        canvas = self.board_canvas
        canvas.delete("all")
        board = board or self.current_puzzle
        width = max(canvas.winfo_width(), 200)
        height = max(canvas.winfo_height(), 200)
        rows, cols = board.rows, board.cols
        cell = min((width - 34) / cols, (height - 34) / rows)
        cell = max(13, min(cell, 62))
        total_w, total_h = cell * cols, cell * rows
        ox, oy = (width - total_w) / 2, (height - total_h) / 2
        for r in range(rows):
            for c in range(cols):
                x1, y1 = ox + c * cell, oy + r * cell
                x2, y2 = x1 + cell - 2, y1 + cell - 2
                value = board.grid[r][c]
                coord = (r, c)
                # Draw the solved state explicitly: bulbs take priority over
                # illumination, and illuminated white cells use a contrasting fill.
                is_black = value == -1
                is_numbered = value >= 0
                is_bulb = coord in board.bulbs
                is_lit = board.light.get(coord, 0) > 0
                if is_black or is_numbered:
                    fill = CELL_BLACK
                elif is_bulb:
                    fill = CELL_BULB
                elif is_lit:
                    fill = CELL_LIT
                else:
                    fill = CELL_WHITE
                outline = RED if is_bulb and coord in board.conflicting_bulbs() else "#33445C"
                canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline=outline, width=2 if outline == RED else 1)
                cx, cy = (x1+x2)/2, (y1+y2)/2
                if is_numbered:
                    canvas.create_text(cx, cy, text=str(value), fill="#FFFFFF", font=("Segoe UI", max(9, int(cell * .34)), "bold"))
                elif is_bulb:
                    # Use native canvas shapes instead of a font glyph so the
                    # bulb is visible on Windows regardless of installed fonts.
                    radius = max(4, cell * 0.16)
                    canvas.create_oval(cx-radius, cy-radius, cx+radius, cy+radius,
                                       fill="#FFF9E8", outline="#8A5A00", width=2)
                    ray = radius * 1.65
                    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0), (-.72, -.72), (.72, -.72), (-.72, .72), (.72, .72)):
                        canvas.create_line(cx+dx*radius*1.35, cy+dy*radius*1.35,
                                           cx+dx*ray, cy+dy*ray, fill="#8A5A00", width=2)

    def _set_details(self, text):
        self.run_details.configure(state="normal")
        self.run_details.delete("1.0", "end")
        self.run_details.insert("1.0", text)
        self.run_details.configure(state="disabled")

    def _set_metric_values(self, fitness, runtime, solved, bulbs):
        self.metric_fitness.configure(text=str(fitness))
        self.metric_time.configure(text=str(runtime))
        self.metric_status.configure(text=str(solved))
        self.metric_bulbs.configure(text=str(bulbs))

    # ------------------------------- solve flow ------------------------------
    def start_solving(self):
        if self.busy:
            return
        if self.current_puzzle is None:
            self.generate_puzzle()
        selected = self.algorithm_var.get()
        params = self._read_parameters()
        puzzle = self.current_puzzle.copy()
        puzzle.reset()
        self.results.clear()
        self.busy = True
        self._set_busy(True)
        self.cancel_requested = threading.Event()
        self.status_badge.configure(text="●  RUNNING", text_color=GOLD, fg_color="#3C321B")
        self.progress_title.configure(text="Algorithms are running…")
        self.progress_detail.configure(text="Working in a background thread so the interface stays responsive.")
        self.progress_bar.set(0.08)
        self._set_details("Live solving started.\n\nThe board will update as the algorithm explores candidates.\nBacktracking: bulb placements and backtracks.\nGA / MA: best candidate after each generation.")
        self.worker = threading.Thread(target=self._solve_worker, args=(puzzle, selected, params), daemon=True)
        self.worker.start()

    def _set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.generate_btn.configure(state=state)
        self.solve_btn.configure(state=state)
        self.algorithm_menu.configure(state=state)
        self.size_menu.configure(state=state)
        self.settings_btn.configure(state="disabled" if busy or self.algorithm_var.get() == "Backtracking" else "normal")

    def cancel_solving(self):
        if self.busy and hasattr(self, "cancel_requested"):
            self.cancel_requested.set()
            self.progress_title.configure(text="Cancellation requested…")
            self.progress_detail.configure(text="The solver will stop at its next safe checkpoint.")

    def _solve_worker(self, puzzle, selected, params):
        try:
            names = ["Backtracking", "Genetic Algorithm", "Memetic Algorithm"] if selected == "All (Compare)" else [selected]
            completed = {}
            cancel_event = self.cancel_requested
            for index, name in enumerate(names):
                if cancel_event.is_set():
                    break
                board = puzzle.copy()
                board.reset()
                start = perf_counter()
                stats: Dict[str, Any] = {}
                history = []

                last_live_emit = [0.0]
                def report_live(data, algorithm_name=name, algorithm_index=index, total=len(names)):
                    if cancel_event.is_set():
                        raise _StopRequested()
                    # Keep the UI responsive without flooding its event queue
                    # during deep recursive searches.
                    now = perf_counter()
                    if algorithm_name == "Backtracking" and now - last_live_emit[0] < 0.05:
                        return
                    last_live_emit[0] = now
                    self.events.put(("live", (algorithm_name, algorithm_index, total, data)))

                if name == "Backtracking":
                    solver = BacktrackingSolver()
                    solved = solver.solve(board, progress_callback=report_live)
                    stats = solver.get_statistics()
                elif name == "Genetic Algorithm":
                    solver = GeneticAlgorithmSolver(
                        population_size=params["population_size"], max_generations=params["max_generations"],
                        crossover_rate=params["crossover_rate"], mutation_rate=params["mutation_rate"],
                        tournament_size=params["tournament_size"], elite_count=params["elite_count"],
                        restarts=params["restarts"],
                    )
                    solver.solve(board, progress_callback=report_live)
                    solved = board.is_solved()
                    history = list(solver.history)
                    stats = {"Generations": solver.generations_run + 1, "Best generation": solver.best_generation,
                             "Restarts": params["restarts"]}
                else:
                    solver = MemeticAlgorithmSolver(
                        population_size=params["population_size"], max_generations=params["max_generations"],
                        crossover_rate=params["crossover_rate"], mutation_rate=params["mutation_rate"],
                        tournament_size=params["tournament_size"], elite_count=params["elite_count"],
                        restarts=params["restarts"], local_search_steps=params["local_search_steps"],
                    )
                    solver.solve(board, progress_callback=report_live)
                    solved = board.is_solved()
                    history = list(solver.history)
                    stats = {"Generations": solver.generations_run + 1, "Best generation": solver.best_generation,
                             "Local search moves": solver.local_search_moves, "Restarts": params["restarts"]}
                runtime = perf_counter() - start
                terms = board.fitness_terms()
                fitness = terms["unlit"] + 2 * terms["conflicts"] + 2 * (terms["num_over"] + terms["num_under"])
                stats.update({"Unlit cells": terms["unlit"], "Conflict pairs": terms["conflicts"],
                              "Number over": terms["num_over"], "Number under": terms["num_under"],
                              "Bulbs": len(board.bulbs)})
                completed[name] = SolverResult(name, solved, runtime, fitness, board, stats, history)
                self.events.put(("progress", ((index + 1) / len(names), name, completed[name])))
            if cancel_event.is_set():
                self.events.put(("cancelled", completed))
            else:
                self.events.put(("done", completed))
        except _StopRequested:
            self.events.put(("cancelled", completed))
        except Exception as exc:
            if self.cancel_requested.is_set():
                self.events.put(("cancelled", completed))
            else:
                self.events.put(("error", (str(exc), traceback.format_exc())))

    def _poll_events(self):
        latest_live = None
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "live":
                    latest_live = payload
                elif kind == "progress":
                    fraction, name, result = payload
                    self.progress_bar.set(fraction)
                    self.progress_title.configure(text=f"Finished: {name}")
                    self.progress_detail.configure(text=f"Fitness {result.fitness} · {result.runtime:.3f} seconds")
                    self._set_metric_values(result.fitness, f"{result.runtime:.3f}s", "Yes" if result.solved else "No", len(result.board.bulbs))
                    self.draw_board(result.board)
                elif kind == "done":
                    self.results = payload
                    self.busy = False
                    self._set_busy(False)
                    self.status_badge.configure(text="●  COMPLETE", text_color=GREEN, fg_color="#12352F")
                    self.progress_bar.set(1)
                    self.progress_title.configure(text="Run completed")
                    self.progress_detail.configure(text=f"{len(self.results)} algorithm run(s) completed. Open Results & Analytics for comparison.")
                    self._show_primary_result()
                    if self.active_page == "results":
                        self.refresh_results_page()
                elif kind == "cancelled":
                    self.results = payload
                    self.busy = False
                    self._set_busy(False)
                    self.status_badge.configure(text="●  CANCELLED", text_color=GOLD, fg_color="#3C321B")
                    self.progress_title.configure(text="Run cancelled")
                    self.progress_detail.configure(text=f"{len(self.results)} algorithm(s) completed before cancellation.")
                    if self.results:
                        self._show_primary_result()
                    else:
                        self.draw_board(self.current_puzzle)
                elif kind == "error":
                    self.busy = False
                    self._set_busy(False)
                    self.status_badge.configure(text="●  ERROR", text_color=RED, fg_color="#3B2028")
                    message, details = payload
                    self.progress_title.configure(text="An error occurred")
                    self.progress_detail.configure(text=message)
                    self._set_details(details)
                    messagebox.showerror("Solver error", message)
        except queue.Empty:
            pass

        if latest_live is not None and self.busy:
            name, index, total, data = latest_live
            board = data.get("board")
            if board is not None:
                self.draw_board(board)
            if name == "Backtracking":
                self.progress_title.configure(text="Backtracking is exploring…")
                self.progress_detail.configure(text=(
                    f"Nodes: {data.get('nodes', 0):,}  ·  Depth: {data.get('depth', 0)}  ·  "
                    f"Bulbs tried: {data.get('bulbs_tried', 0):,}  ·  Backtracks: {data.get('backtracks', 0):,}"
                ))
                self._set_metric_values("Searching", "Running…", "In progress", len(board.bulbs))
                self._set_details(
                    "BACKTRACKING — LIVE SEARCH\n" + "─" * 34 + "\n"
                    f"Phase: {data.get('phase', 'search')}\n"
                    f"Nodes explored: {data.get('nodes', 0):,}\n"
                    f"Current depth: {data.get('depth', 0)}\n"
                    f"Bulbs tried: {data.get('bulbs_tried', 0):,}\n"
                    f"Backtracks: {data.get('backtracks', 0):,}\n\n"
                    "The board shows the current search branch."
                )
            else:
                generation = data.get("generation", 0)
                maximum = max(1, data.get("max_generations", 1))
                fraction = min(0.99, (index + generation / maximum) / max(1, total))
                self.progress_bar.set(fraction)
                self.progress_title.configure(text=f"{name} — generation {generation}")
                extra = f"  ·  Local search moves: {data.get('local_search_moves', 0):,}" if name == "Memetic Algorithm" else ""
                self.progress_detail.configure(text=(
                    f"Best fitness: {data.get('best_fitness', '—')}  ·  "
                    f"Average fitness: {data.get('average_fitness', 0):.2f}{extra}"
                ))
                self._set_metric_values(data.get("best_fitness", "—"), "Running…", "In progress", len(board.bulbs))
                self._set_details(
                    f"{name.upper()} — LIVE EVOLUTION\n" + "─" * 34 + "\n"
                    f"Generation: {generation}\nRestart: {data.get('restart', 1)}\n"
                    f"Best fitness: {data.get('best_fitness', '—')}\n"
                    f"Average fitness: {data.get('average_fitness', 0):.2f}\n"
                    f"Best-so-far: {data.get('best_so_far', '—')}\n"
                    f"Local search moves: {data.get('local_search_moves', '—')}\n\n"
                    "The board shows the best candidate found so far."
                )
        self.after(100, self._poll_events)

    def _show_primary_result(self):
        if not self.results:
            return
        order = ["Backtracking", "Genetic Algorithm", "Memetic Algorithm"]
        primary = next((self.results[n] for n in order if n in self.results), next(iter(self.results.values())))
        # Keep the displayed board in sync with the selected solver result.
        # This makes the final bulb/light state the board's active state too.
        self.current_puzzle = primary.board.copy()
        self.draw_board(self.current_puzzle)
        lines = [f"{name.upper()}" for name in self.results]
        lines.append("=" * 34)
        for name, result in self.results.items():
            lines.extend([f"\n{name}", f"  Solved: {'YES' if result.solved else 'NO'}",
                          f"  Fitness: {result.fitness}", f"  Runtime: {result.runtime:.4f} s"])
            for key, value in result.stats.items():
                lines.append(f"  {key}: {value}")
        lines.extend(["\nSOLUTION BOARD (* = bulb):", primary.board.render()])
        self._set_details("\n".join(lines))
        self._set_metric_values(primary.fitness, f"{primary.runtime:.3f}s", "Yes" if primary.solved else "No", len(primary.board.bulbs))

    # ----------------------------- results page ------------------------------
    def _build_results_page(self):
        page = self.results_page
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)
        header = ctk.CTkFrame(page, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=28, pady=(25, 17))
        ctk.CTkLabel(header, text="Results & Analytics", text_color=TEXT, font=ctk.CTkFont(size=27, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(header, text="Compare solution quality, execution time, and evolutionary progress.", text_color=MUTED, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=(4, 0))

        self.results_summary = ctk.CTkFrame(page, fg_color=PANEL, corner_radius=14, border_width=1, border_color=BORDER)
        self.results_summary.grid(row=1, column=0, sticky="ew", padx=28, pady=(0, 14))
        self.results_summary.grid_columnconfigure((0, 1, 2, 3), weight=1)
        self.summary_labels = []
        for col, (title, color) in enumerate([("ALGORITHMS RUN", BLUE), ("VALID SOLUTIONS", GREEN), ("FASTEST", GOLD), ("LOWEST FITNESS", PURPLE)]):
            cell = ctk.CTkFrame(self.results_summary, fg_color="transparent")
            cell.grid(row=0, column=col, sticky="ew", padx=14, pady=13)
            ctk.CTkLabel(cell, text=title, text_color=MUTED, font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w")
            val = ctk.CTkLabel(cell, text="—", text_color=color, font=ctk.CTkFont(size=18, weight="bold"))
            val.pack(anchor="w", pady=(3, 0))
            self.summary_labels.append(val)

        lower = ctk.CTkFrame(page, fg_color="transparent")
        lower.grid(row=2, column=0, sticky="nsew", padx=28, pady=(0, 25))
        lower.grid_columnconfigure(0, weight=1)
        lower.grid_rowconfigure(1, weight=1)
        table_card = ctk.CTkFrame(lower, fg_color=PANEL, corner_radius=14, border_width=1, border_color=BORDER)
        table_card.grid(row=0, column=0, sticky="ew", pady=(0, 13))
        ctk.CTkLabel(table_card, text="ALGORITHM COMPARISON", text_color=TEXT, font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=16, pady=(13, 7))
        self.table = ctk.CTkFrame(table_card, fg_color="transparent")
        self.table.pack(fill="x", padx=12, pady=(0, 12))
        self.chart_card = ctk.CTkFrame(lower, fg_color=PANEL, corner_radius=14, border_width=1, border_color=BORDER)
        self.chart_card.grid(row=1, column=0, sticky="nsew")
        self.chart_card.grid_columnconfigure(0, weight=1)
        self.chart_card.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(self.chart_card, text="FITNESS OVER GENERATIONS", text_color=TEXT, font=ctk.CTkFont(size=11, weight="bold")).grid(row=0, column=0, sticky="w", padx=16, pady=(13, 3))
        self.chart_host = ctk.CTkFrame(self.chart_card, fg_color="#0D1727", corner_radius=10)
        self.chart_host.grid(row=1, column=0, sticky="nsew", padx=12, pady=(5, 12))

    def refresh_results_page(self):
        for widget in self.table.winfo_children():
            widget.destroy()
        if not self.results:
            for i, label in enumerate(self.summary_labels):
                label.configure(text="—")
            ctk.CTkLabel(self.table, text="No results yet. Run one or all algorithms from the Puzzle Solver page.", text_color=MUTED).pack(anchor="w", padx=8, pady=12)
            self._draw_empty_chart()
            return

        solved = sum(1 for r in self.results.values() if r.solved)
        fastest = min(self.results.values(), key=lambda r: r.runtime)
        best = min(self.results.values(), key=lambda r: r.fitness)
        for label, value in zip(self.summary_labels, [str(len(self.results)), f"{solved}/{len(self.results)}", fastest.name, f"{best.fitness} · {best.name}"]):
            label.configure(text=value)

        headers = ["Algorithm", "Solved", "Fitness", "Runtime", "Generations", "Nodes", "Backtracks", "Local moves"]
        widths = [1.5, .7, .8, 1.0, 1.0, .8, .9, 1.0]
        header_row = ctk.CTkFrame(self.table, fg_color="#1A2A41", corner_radius=7)
        header_row.pack(fill="x", pady=(0, 4))
        for i, (text, weight) in enumerate(zip(headers, widths)):
            header_row.grid_columnconfigure(i, weight=int(weight * 10))
            ctk.CTkLabel(header_row, text=text, text_color=MUTED, font=ctk.CTkFont(size=9, weight="bold")).grid(row=0, column=i, sticky="ew", padx=5, pady=9)
        for name, result in self.results.items():
            row = ctk.CTkFrame(self.table, fg_color="#0D1727", corner_radius=7)
            row.pack(fill="x", pady=2)
            values = [name, "Yes" if result.solved else "No", str(result.fitness), f"{result.runtime:.4f}s",
                      str(result.stats.get("Generations", "—")), str(result.stats.get("Nodes Explored", "—")),
                      str(result.stats.get("Backtracks", "—")), str(result.stats.get("Local search moves", "—"))]
            for i, (value, weight) in enumerate(zip(values, widths)):
                row.grid_columnconfigure(i, weight=int(weight * 10))
                color = GREEN if i == 1 and result.solved else RED if i == 1 else TEXT
                ctk.CTkLabel(row, text=value, text_color=color, font=ctk.CTkFont(size=10)).grid(row=0, column=i, sticky="ew", padx=5, pady=10)
        self._draw_chart()

    def _draw_empty_chart(self):
        for w in self.chart_host.winfo_children():
            w.destroy()
        ctk.CTkLabel(self.chart_host, text="Fitness histories will appear here after running GA or MA.", text_color=MUTED).pack(expand=True, pady=40)

    def _draw_chart(self):
        for w in self.chart_host.winfo_children():
            w.destroy()
        if not MATPLOTLIB_AVAILABLE:
            ctk.CTkLabel(self.chart_host, text="Install matplotlib to display fitness charts: pip install matplotlib", text_color=MUTED).pack(expand=True, pady=40)
            return
        histories = [(name, self.results[name].history, color) for name, color in [("Genetic Algorithm", PURPLE), ("Memetic Algorithm", GOLD)] if name in self.results and self.results[name].history]
        if not histories:
            ctk.CTkLabel(self.chart_host, text="No GA / MA generation history is available for this run.", text_color=MUTED).pack(expand=True, pady=40)
            return
        fig = Figure(figsize=(8, 3.0), dpi=100, facecolor="#0D1727")
        ax = fig.add_subplot(111)
        ax.set_facecolor("#0D1727")
        for name, history, color in histories:
            x = [item["generation"] for item in history]
            y = [item["best_so_far"] for item in history]
            ax.plot(x, y, label=name, color=color, linewidth=2)
        ax.set_xlabel("Generation", color="#91A2BA")
        ax.set_ylabel("Best-so-far fitness", color="#91A2BA")
        ax.tick_params(colors="#91A2BA", labelsize=8)
        ax.grid(True, color="#263750", alpha=.65)
        for spine in ax.spines.values():
            spine.set_color("#263750")
        ax.legend(facecolor="#17243A", edgecolor="#263750", labelcolor=TEXT, fontsize=8)
        fig.tight_layout()
        self.chart_canvas = FigureCanvasTkAgg(fig, master=self.chart_host)
        self.chart_canvas.draw()
        self.chart_canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=5)


    def destroy(self):
        # The solver thread is daemonized and only posts results to the queue.
        super().destroy()


def main():
    app = AkariApp()
    app.mainloop()


if __name__ == "__main__":
    main()
