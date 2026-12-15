import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
from pathlib import Path
import subprocess
import threading
import tempfile
import shutil
import csv
import re
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent / "shared" / "python")
)

from mnist_loader import load_mnist


class AcceleratorGUI:

    BG = "#111827"
    PANEL = "#1f2937"
    PANEL2 = "#263449"
    TEXT = "#f9fafb"
    MUTED = "#aab8d0"
    BLUE = "#3b82f6"
    GREEN = "#22c55e"
    RED = "#ef4444"
    CYAN = "#38bdf8"

    def __init__(self, root):

        self.root = root
        self.root.title("INT8 Accelerator Benchmark Studio")
        self.root.geometry("1320x900")
        self.root.minsize(1100, 760)
        self.root.configure(bg=self.BG)

        self.project_dir = Path(__file__).resolve().parent.parent

        self.X_test = None
        self.y_test = None

        self.input_values = None
        self.processed_image = None
        self.preview_image = None
        self.actual_label = None
        self.image_index = None

        self.running = False
        self.compiled = False
        self.sim_a = None
        self.sim_b = None

        self.results_a = None
        self.results_b = None
        self.history = []

        self.temp_dir = Path(tempfile.gettempdir()) / "int8_accelerator_benchmark"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        self.setup_style()
        self.setup_interface()

    # ---------------------------------------------------------
    # INTERFACE
    # ---------------------------------------------------------

    def setup_style(self):

        style = ttk.Style()
        style.theme_use("clam")

        style.configure(
            "Treeview",
            background=self.PANEL,
            foreground=self.TEXT,
            fieldbackground=self.PANEL,
            rowheight=28,
            font=("Consolas", 10)
        )

        style.configure(
            "Treeview.Heading",
            background="#34445d",
            foreground="white",
            font=("Arial", 10, "bold")
        )

        style.map(
            "Treeview",
            background=[("selected", "#315b91")]
        )

    def make_label(self, parent, text, size=10, color=None, bold=False):

        return tk.Label(
            parent,
            text=text,
            bg=parent.cget("bg"),
            fg=color or self.TEXT,
            font=("Arial", size, "bold" if bold else "normal")
        )

    def make_button(self, parent, text, command, color=None):

        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color or self.BLUE,
            fg="white",
            activebackground=color or self.BLUE,
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            font=("Arial", 10, "bold"),
            padx=13,
            pady=8
        )

    def setup_interface(self):

        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=25, pady=(18, 8))

        tk.Label(
            header,
            text="INT8 ACCELERATOR BENCHMARK STUDIO",
            bg=self.BG,
            fg=self.TEXT,
            font=("Arial", 22, "bold")
        ).pack(anchor="w")

        tk.Label(
            header,
            text="MNIST inference | Architecture A vs Architecture B | Verilog RTL",
            bg=self.BG,
            fg=self.MUTED,
            font=("Arial", 10)
        ).pack(anchor="w", pady=(4, 0))

        # Main content uses a scrollable canvas.
        outer = tk.Frame(self.root, bg=self.BG)
        outer.pack(fill="both", expand=True, padx=18, pady=8)

        self.canvas = tk.Canvas(
            outer,
            bg=self.BG,
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            outer,
            orient="vertical",
            command=self.canvas.yview
        )

        self.content = tk.Frame(self.canvas, bg=self.BG)

        self.content.bind(
            "<Configure>",
            lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )

        self.canvas_window = self.canvas.create_window(
            (0, 0),
            window=self.content,
            anchor="nw"
        )

        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(
                self.canvas_window,
                width=e.width
            )
        )

        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.canvas.bind_all(
            "<MouseWheel>",
            lambda e: self.canvas.yview_scroll(
                int(-e.delta / 120), "units"
            )
        )

        self.build_input_section()
        self.build_results_section()
        self.build_logits_section()
        self.build_graph_section()
        self.build_history_section()

        self.status = tk.Label(
            self.root,
            text="Load an MNIST image to begin benchmarking.",
            bg="#0b1220",
            fg=self.MUTED,
            font=("Arial", 10),
            anchor="w",
            padx=15,
            pady=10
        )

        self.status.pack(fill="x", side="bottom")

    # ---------------------------------------------------------
    # INPUT SECTION
    # ---------------------------------------------------------

    def build_input_section(self):

        frame = tk.Frame(self.content, bg=self.PANEL, padx=16, pady=14)
        frame.pack(fill="x", pady=8)

        tk.Label(
            frame,
            text="INPUT IMAGE",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Arial", 13, "bold")
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 12))

        self.preview = tk.Label(
            frame,
            text="No image selected",
            width=23,
            height=9,
            bg=self.PANEL2,
            fg=self.MUTED,
            font=("Arial", 12)
        )

        self.preview.grid(
            row=1, column=0, rowspan=4,
            padx=(0, 20), pady=4
        )

        tk.Label(
            frame,
            text="MNIST test image index (0–9999)",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Arial", 10, "bold")
        ).grid(row=1, column=1, sticky="w", pady=4)

        self.index_entry = tk.Entry(
            frame,
            width=14,
            font=("Arial", 12),
            justify="center",
            bg="#37465d",
            fg="white",
            insertbackground="white",
            relief="flat"
        )

        self.index_entry.insert(0, "0")
        self.index_entry.grid(row=2, column=1, sticky="w", pady=5)

        self.make_button(
            frame, "Load MNIST", self.load_mnist_image
        ).grid(row=2, column=2, padx=8)

        self.make_button(
            frame, "Upload Own Image", self.choose_image,
            "#475569"
        ).grid(row=2, column=3, padx=8)

        self.actual_display = tk.Label(
            frame,
            text="Actual digit: --",
            bg=self.PANEL,
            fg=self.CYAN,
            font=("Arial", 12, "bold")
        )

        self.actual_display.grid(
            row=3, column=1, columnspan=2,
            sticky="w", pady=7
        )

        self.run_button = self.make_button(
            frame,
            "RUN BOTH ARCHITECTURES",
            self.run_benchmark,
            "#16834c"
        )

        self.run_button.grid(
            row=4, column=1, columnspan=3,
            sticky="w", pady=(12, 4)
        )

        frame.grid_columnconfigure(4, weight=1)

    # ---------------------------------------------------------
    # RESULTS SECTION
    # ---------------------------------------------------------

    def build_results_section(self):

        frame = tk.Frame(self.content, bg=self.BG)
        frame.pack(fill="x", pady=8)

        tk.Label(
            frame,
            text="PREDICTION AND PERFORMANCE",
            bg=self.BG,
            fg=self.TEXT,
            font=("Arial", 13, "bold")
        ).pack(anchor="w", pady=(3, 9))

        cards = tk.Frame(frame, bg=self.BG)
        cards.pack(fill="x")

        self.card_a = self.create_result_card(
            cards, "ARCHITECTURE A", self.BLUE
        )

        self.card_a["frame"].pack(side="left", fill="both", expand=True, padx=(0, 7))

        self.card_b = self.create_result_card(
            cards, "ARCHITECTURE B", self.GREEN
        )

        self.card_b["frame"].pack(side="left", fill="both", expand=True, padx=(7, 0))

        summary = tk.Frame(
            frame,
            bg=self.PANEL,
            padx=16,
            pady=13
        )

        summary.pack(fill="x", pady=(12, 0))

        self.speedup_label = tk.Label(
            summary,
            text="Speedup: --",
            bg=self.PANEL,
            fg=self.GREEN,
            font=("Arial", 20, "bold")
        )

        self.speedup_label.pack(anchor="w")

        self.equivalence_label = tk.Label(
            summary,
            text="Logit equivalence: --",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Arial", 11, "bold")
        )

        self.equivalence_label.pack(anchor="w", pady=(5, 0))

        self.correctness_label = tk.Label(
            summary,
            text="Prediction correctness: --",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Arial", 11)
        )

        self.correctness_label.pack(anchor="w", pady=(5, 0))

    def create_result_card(self, parent, title, accent):

        card = tk.Frame(parent, bg=self.PANEL, padx=15, pady=14)

        tk.Label(
            card,
            text=title,
            bg=self.PANEL,
            fg=accent,
            font=("Arial", 12, "bold")
        ).pack(anchor="w")

        prediction = tk.Label(
            card,
            text="--",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Arial", 34, "bold")
        )

        prediction.pack(anchor="w", pady=(9, 0))

        tk.Label(
            card,
            text="PREDICTED DIGIT",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Arial", 8, "bold")
        ).pack(anchor="w")

        cycles = tk.Label(
            card,
            text="Cycles: --",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Arial", 12, "bold")
        )

        cycles.pack(anchor="w", pady=(13, 3))

        correctness = tk.Label(
            card,
            text="Awaiting simulation",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Arial", 10)
        )

        correctness.pack(anchor="w")

        return {
            "frame": card,
            "prediction": prediction,
            "cycles": cycles,
            "correctness": correctness
        }

    # ---------------------------------------------------------
    # LOGIT COMPARISON
    # ---------------------------------------------------------

    def build_logits_section(self):

        frame = tk.Frame(self.content, bg=self.PANEL, padx=14, pady=12)
        frame.pack(fill="x", pady=8)

        tk.Label(
            frame,
            text="OUTPUT LOGIT COMPARISON",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Arial", 13, "bold")
        ).pack(anchor="w", pady=(0, 9))

        columns = (
            "digit", "actual", "architecture_a",
            "architecture_b", "difference"
        )

        self.logit_table = ttk.Treeview(
            frame,
            columns=columns,
            show="headings",
            height=10
        )

        headings = {
            "digit": "Digit",
            "actual": "Actual",
            "architecture_a": "Architecture A",
            "architecture_b": "Architecture B",
            "difference": "Absolute Difference"
        }

        widths = {
            "digit": 90,
            "actual": 100,
            "architecture_a": 190,
            "architecture_b": 190,
            "difference": 190
        }

        for column in columns:
            self.logit_table.heading(column, text=headings[column])
            self.logit_table.column(
                column, width=widths[column], anchor="center"
            )

        self.logit_table.pack(fill="x")

    # ---------------------------------------------------------
    # GRAPH SECTION
    # ---------------------------------------------------------

    def build_graph_section(self):

        frame = tk.Frame(self.content, bg=self.PANEL, padx=14, pady=12)
        frame.pack(fill="x", pady=8)

        tk.Label(
            frame,
            text="PERFORMANCE ANALYSIS",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Arial", 13, "bold")
        ).pack(anchor="w", pady=(0, 8))

        self.graph = tk.Canvas(
            frame,
            height=300,
            bg="#172033",
            highlightthickness=0
        )

        self.graph.pack(fill="x")

        self.graph.create_text(
            350, 145,
            text="Run both architectures to generate performance graphs.",
            fill=self.MUTED,
            font=("Arial", 12)
        )

    def draw_graph(self, cycles_a, cycles_b):

        canvas = self.graph
        canvas.delete("all")

        width = max(canvas.winfo_width(), 600)
        height = 300

        maximum = max(cycles_a, cycles_b, 1)
        plot_left = 105
        plot_right = width - 35
        plot_width = plot_right - plot_left

        canvas.create_text(
            width / 2, 22,
            text="SIMULATION CYCLE COMPARISON",
            fill=self.TEXT,
            font=("Arial", 12, "bold")
        )

        for fraction in (0, 0.25, 0.5, 0.75, 1):

            x = plot_left + plot_width * fraction
            value = maximum * fraction

            canvas.create_line(
                x, 55, x, 245,
                fill="#34445d",
                dash=(3, 4)
            )

            canvas.create_text(
                x, 260,
                text=f"{int(value):,}",
                fill=self.MUTED,
                font=("Arial", 8)
            )

        bar_height = 42

        for y, name, value, color in (
            (95, "ARCH A", cycles_a, self.BLUE),
            (175, "ARCH B", cycles_b, self.GREEN)
        ):

            bar_width = plot_width * value / maximum

            canvas.create_text(
                52, y + 19,
                text=name,
                fill=self.TEXT,
                font=("Arial", 9, "bold")
            )

            canvas.create_rectangle(
                plot_left, y,
                plot_left + bar_width, y + bar_height,
                fill=color,
                outline=""
            )

            label_x = min(
                plot_left + bar_width + 55,
                width - 55
            )

            canvas.create_text(
                label_x, y + 20,
                text=f"{value:,}",
                fill=self.TEXT,
                font=("Arial", 10, "bold")
            )

        canvas.create_text(
            width / 2, 285,
            text="Simulation clock cycles",
            fill=self.MUTED,
            font=("Arial", 9)
        )

    # ---------------------------------------------------------
    # HISTORY
    # ---------------------------------------------------------

    def build_history_section(self):

        frame = tk.Frame(self.content, bg=self.PANEL, padx=14, pady=12)
        frame.pack(fill="x", pady=8)

        top = tk.Frame(frame, bg=self.PANEL)
        top.pack(fill="x", pady=(0, 8))

        tk.Label(
            top,
            text="BENCHMARK HISTORY",
            bg=self.PANEL,
            fg=self.TEXT,
            font=("Arial", 13, "bold")
        ).pack(side="left")

        self.make_button(
            top, "Export CSV", self.export_csv, "#475569"
        ).pack(side="right")

        columns = (
            "index", "actual", "prediction_a",
            "prediction_b", "cycles_a", "cycles_b", "speedup"
        )

        self.history_table = ttk.Treeview(
            frame,
            columns=columns,
            show="headings",
            height=6
        )

        headings = [
            "Image Index", "Actual", "Arch A",
            "Arch B", "Cycles A", "Cycles B", "Speedup"
        ]

        for col, heading in zip(columns, headings):
            self.history_table.heading(col, text=heading)
            self.history_table.column(
                col, width=115, anchor="center"
            )

        self.history_table.pack(fill="x")

    # ---------------------------------------------------------
    # IMAGE HANDLING
    # ---------------------------------------------------------

    def load_dataset(self):

        if self.X_test is None:

            self.set_status("Loading MNIST dataset...")

            _, _, self.X_test, self.y_test = load_mnist()

    def load_mnist_image(self):

        try:

            index = int(self.index_entry.get())

            if index < 0 or index >= 10000:
                raise ValueError("Index must be between 0 and 9999.")

            self.load_dataset()

            image_data = self.X_test[index]

            self.input_values = [
                max(0, min(127, round(float(pixel) * 127)))
                for pixel in image_data
            ]

            pixels = bytes(
                max(0, min(255, round(float(p) * 255)))
                for p in image_data
            )

            self.processed_image = Image.frombytes(
                "L", (28, 28), pixels
            )

            self.actual_label = int(self.y_test[index])
            self.image_index = index

            self.display_image(self.processed_image)

            self.actual_display.configure(
                text=f"Actual digit: {self.actual_label}"
            )

            self.reset_current_results()

            self.set_status(f"Loaded MNIST test image #{index}.")

            self.run_button.configure(state=tk.NORMAL)

        except Exception as error:
            messagebox.showerror("MNIST Loading Error", str(error))

    def preprocess_image(self, image):

        image = image.convert("L")

        width, height = image.size
        pixels = image.load()

        border = []

        for x in range(width):
            border.extend([pixels[x, 0], pixels[x, height - 1]])

        for y in range(height):
            border.extend([pixels[0, y], pixels[width - 1, y]])

        background = sum(border) / len(border)

        if background > 127:
            image = ImageOps.invert(image)

        mask = image.point(
            lambda value: 255 if value > 25 else 0
        )

        bbox = mask.getbbox()

        if bbox is None:
            raise ValueError("No handwritten digit detected.")

        digit = image.crop(bbox)

        digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

        canvas = Image.new("L", (28, 28), 0)

        x = (28 - digit.width) // 2
        y = (28 - digit.height) // 2

        canvas.paste(digit, (x, y))

        return canvas

    def choose_image(self):

        path = filedialog.askopenfilename(
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp"),
                ("All files", "*.*")
            ]
        )

        if not path:
            return

        try:

            original = Image.open(path)

            self.processed_image = self.preprocess_image(original)

            self.input_values = [
                round(pixel * 127 / 255)
                for pixel in self.processed_image.getdata()
            ]

            self.actual_label = None
            self.image_index = None

            self.display_image(self.processed_image)

            self.actual_display.configure(
                text="Actual digit: Unknown (external image)"
            )

            self.reset_current_results()

            self.set_status("External image loaded.")

            self.run_button.configure(state=tk.NORMAL)

        except Exception as error:
            messagebox.showerror("Image Error", str(error))

    def display_image(self, image):

        resized = image.resize(
            (224, 224), Image.Resampling.NEAREST
        )

        self.preview_image = ImageTk.PhotoImage(resized)

        self.preview.configure(
            image=self.preview_image,
            text=""
        )

    # ---------------------------------------------------------
    # SIMULATOR COMPILATION
    # ---------------------------------------------------------

    def compile_architectures(self):

        if shutil.which("iverilog") is None:
            raise RuntimeError(
                "Icarus Verilog (iverilog) was not found in PATH."
            )

        if shutil.which("vvp") is None:
            raise RuntimeError(
                "Icarus Verilog runtime (vvp) was not found in PATH."
            )

        self.sim_a = self.temp_dir / "architecture_a.vvp"
        self.sim_b = self.temp_dir / "architecture_b.vvp"

        rtl_a = [
            "architecture_a/rtl/mnist_accelerator.v",
            "architecture_a/rtl/first_layer_accelerator.v",
            "architecture_a/rtl/first_layer_controller.v",
            "architecture_a/rtl/weight_memory.v",
            "architecture_a/rtl/activation_quantizer.v",
            "architecture_a/rtl/mac_unit.v",
            "architecture_a/rtl/multiplier_8bit.v",
            "architecture_a/rtl/second_layer_accelerator.v",
            "architecture_a/rtl/second_layer_controller.v",
            "architecture_a/rtl/weight_memory_layer2.v"
        ]

        command_a = [
            "iverilog", "-g2012",
            "-s", "user_image_tb",
            "-o", str(self.sim_a),
            "architecture_a/testbench/user_image_tb.v"
        ] + rtl_a

        command_b = [
            "iverilog", "-g2012",
            "-s", "user_image_tb",
            "-o", str(self.sim_b),
            "architecture_b/testbench/user_image_tb.v",
            "architecture_b/rtl/mnist_accelerator_b.v"
        ]

        for name, command in (
            ("Architecture A", command_a),
            ("Architecture B", command_b)
        ):

            self.set_status(f"Compiling {name}...")

            result = subprocess.run(
                command,
                cwd=self.project_dir,
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"{name} compilation failed:\n"
                    f"{result.stdout}\n{result.stderr}"
                )

        self.compiled = True

    # ---------------------------------------------------------
    # SIMULATION AND OUTPUT PARSING
    # ---------------------------------------------------------

    def generate_input_memory(self):

        path = self.project_dir / "shared" / "mem" / "user_input.mem"

        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="ascii") as file:

            for value in self.input_values:
                file.write(f"{value & 0xFF:02X}\n")

    def simulate(self, architecture):

        binary = self.sim_a if architecture == "A" else self.sim_b

        result = subprocess.run(
            ["vvp", str(binary)],
            cwd=self.project_dir,
            capture_output=True,
            text=True,
            timeout=90
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Architecture {architecture} simulation failed:\n"
                + result.stdout + result.stderr
            )

        output = result.stdout

        if "ERROR:" in output:
            raise RuntimeError(output)

        logits = {}

        for line in output.splitlines():

            match = re.search(
                r"LOGIT\s+(\d+)\s+(-?\d+)",
                line
            )

            if match:
                logits[int(match.group(1))] = int(match.group(2))

        prediction_match = re.search(
            r"PREDICTION\s+(\d+)",
            output
        )

        cycles_match = re.search(
            r"CYCLES\s+(\d+)",
            output
        )

        if len(logits) != 10:
            raise RuntimeError(
                f"Architecture {architecture} produced "
                f"{len(logits)}/10 logits.\n{output}"
            )

        if prediction_match is None or cycles_match is None:
            raise RuntimeError(
                f"Architecture {architecture} did not report "
                f"prediction and cycles.\n{output}"
            )

        return {
            "logits": logits,
            "prediction": int(prediction_match.group(1)),
            "cycles": int(cycles_match.group(1)),
            "raw_output": output
        }

    # ---------------------------------------------------------
    # BENCHMARK CONTROL
    # ---------------------------------------------------------

    def run_benchmark(self):

        if self.running or self.input_values is None:
            return

        self.running = True
        self.run_button.configure(state=tk.DISABLED)

        input_copy = list(self.input_values)

        self.set_status("Preparing both architecture simulations...")

        thread = threading.Thread(
            target=self.benchmark_worker,
            args=(input_copy,),
            daemon=True
        )

        thread.start()

    def benchmark_worker(self, input_values):

        try:

            if not self.compiled:
                self.compile_architectures()

            self.set_status("Generating shared input memory...")

            self.input_values = input_values
            self.generate_input_memory()

            self.set_status("Running Architecture A...")

            result_a = self.simulate("A")

            self.set_status("Running Architecture B...")

            result_b = self.simulate("B")

            self.root.after(
                0,
                self.show_results,
                result_a,
                result_b
            )

        except Exception as error:

            self.root.after(
                0,
                self.show_error,
                str(error)
            )

    def show_error(self, error):

        self.running = False
        self.run_button.configure(state=tk.NORMAL)

        self.set_status("Benchmark failed.")

        messagebox.showerror("Benchmark Error", error)

    # ---------------------------------------------------------
    # RESULTS DISPLAY
    # ---------------------------------------------------------

    def show_results(self, a, b):

        self.running = False
        self.run_button.configure(state=tk.NORMAL)

        self.results_a = a
        self.results_b = b

        prediction_a = a["prediction"]
        prediction_b = b["prediction"]

        cycles_a = a["cycles"]
        cycles_b = b["cycles"]

        speedup = cycles_a / cycles_b if cycles_b else 0

        self.card_a["prediction"].configure(
            text=str(prediction_a)
        )

        self.card_a["cycles"].configure(
            text=f"Simulation cycles: {cycles_a:,}"
        )

        self.card_b["prediction"].configure(
            text=str(prediction_b)
        )

        self.card_b["cycles"].configure(
            text=f"Simulation cycles: {cycles_b:,}"
        )

        for card, prediction in (
            (self.card_a, prediction_a),
            (self.card_b, prediction_b)
        ):

            if self.actual_label is None:
                message = "External image - unknown label"
                color = self.MUTED

            elif prediction == self.actual_label:
                message = "Correct prediction"
                color = self.GREEN

            else:
                message = "Incorrect prediction"
                color = self.RED

            card["correctness"].configure(
                text=message,
                fg=color
            )

        self.speedup_label.configure(
            text=f"Architecture B speedup: {speedup:.2f}x"
        )

        differences = [
            abs(a["logits"][i] - b["logits"][i])
            for i in range(10)
        ]

        equivalent = all(value == 0 for value in differences)

        self.equivalence_label.configure(
            text=(
                "Logit equivalence: EXACT MATCH"
                if equivalent
                else "Logit equivalence: DIFFERENCES DETECTED"
            ),
            fg=self.GREEN if equivalent else self.RED
        )

        if self.actual_label is not None:

            correct_a = prediction_a == self.actual_label
            correct_b = prediction_b == self.actual_label

            correctness = (
                f"Architecture A: {'Correct' if correct_a else 'Incorrect'}"
                f" | Architecture B: {'Correct' if correct_b else 'Incorrect'}"
            )

        else:
            correctness = "External image: actual label unavailable"

        self.correctness_label.configure(text=correctness)

        for item in self.logit_table.get_children():
            self.logit_table.delete(item)

        for digit in range(10):

            value_a = a["logits"][digit]
            value_b = b["logits"][digit]

            self.logit_table.insert(
                "",
                "end",
                values=(
                    digit,
                    self.actual_label if self.actual_label is not None else "--",
                    value_a,
                    value_b,
                    abs(value_a - value_b)
                )
            )

        self.draw_graph(cycles_a, cycles_b)

        record = {
            "index": self.image_index if self.image_index is not None else "External",
            "actual": self.actual_label if self.actual_label is not None else "",
            "prediction_a": prediction_a,
            "prediction_b": prediction_b,
            "cycles_a": cycles_a,
            "cycles_b": cycles_b,
            "speedup": speedup,
            "equivalent": equivalent,
            "logits_a": [a["logits"][i] for i in range(10)],
            "logits_b": [b["logits"][i] for i in range(10)]
        }

        self.history.append(record)

        self.history_table.insert(
            "",
            "end",
            values=(
                record["index"],
                record["actual"] if record["actual"] != "" else "--",
                prediction_a,
                prediction_b,
                f"{cycles_a:,}",
                f"{cycles_b:,}",
                f"{speedup:.2f}x"
            )
        )

        self.set_status(
            f"Benchmark complete. A: {cycles_a:,} cycles | "
            f"B: {cycles_b:,} cycles | Speedup: {speedup:.2f}x"
        )

    # ---------------------------------------------------------
    # RESET AND EXPORT
    # ---------------------------------------------------------

    def reset_current_results(self):

        self.results_a = None
        self.results_b = None

        for card in (self.card_a, self.card_b):

            card["prediction"].configure(text="--")
            card["cycles"].configure(text="Simulation cycles: --")
            card["correctness"].configure(
                text="Awaiting simulation",
                fg=self.MUTED
            )

        self.speedup_label.configure(text="Speedup: --")
        self.equivalence_label.configure(
            text="Logit equivalence: --",
            fg=self.MUTED
        )

        self.correctness_label.configure(
            text="Prediction correctness: --"
        )

        for item in self.logit_table.get_children():
            self.logit_table.delete(item)

        self.graph.delete("all")
        self.graph.create_text(
            350, 145,
            text="Run both architectures to generate performance graphs.",
            fill=self.MUTED,
            font=("Arial", 12)
        )

    def export_csv(self):

        if not self.history:
            messagebox.showinfo(
                "No Results",
                "Run at least one benchmark before exporting."
            )
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="accelerator_benchmark_results.csv"
        )

        if not path:
            return

        columns = [
            "image_index",
            "actual_digit",
            "architecture_a_prediction",
            "architecture_b_prediction",
            "architecture_a_cycles",
            "architecture_b_cycles",
            "speedup",
            "logits_identical"
        ]

        for digit in range(10):
            columns.extend([
                f"architecture_a_logit_{digit}",
                f"architecture_b_logit_{digit}"
            ])

        try:

            with open(path, "w", newline="", encoding="utf-8") as file:

                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()

                for record in self.history:

                    row = {
                        "image_index": record["index"],
                        "actual_digit": record["actual"],
                        "architecture_a_prediction": record["prediction_a"],
                        "architecture_b_prediction": record["prediction_b"],
                        "architecture_a_cycles": record["cycles_a"],
                        "architecture_b_cycles": record["cycles_b"],
                        "speedup": f"{record['speedup']:.4f}",
                        "logits_identical": record["equivalent"]
                    }

                    for digit in range(10):
                        row[f"architecture_a_logit_{digit}"] = (
                            record["logits_a"][digit]
                        )

                        row[f"architecture_b_logit_{digit}"] = (
                            record["logits_b"][digit]
                        )

                    writer.writerow(row)

            messagebox.showinfo(
                "Export Complete",
                f"Benchmark results saved to:\n{path}"
            )

        except Exception as error:
            messagebox.showerror("CSV Export Error", str(error))

    def set_status(self, text):

        self.root.after(
            0,
            lambda: self.status.configure(text=text)
        )


if __name__ == "__main__":

    root = tk.Tk()

    app = AcceleratorGUI(root)

    root.mainloop()