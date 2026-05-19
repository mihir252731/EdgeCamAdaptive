# gui_app.py
# EdgeCamAdaptive++ Control Center (Tkinter GUI)
#
# - Start/stop live runs (Selector / RL / Learned / Frozen) with tunable network params
# - One-click training (predictor / selector / RL)
# - Analyze offload, compare policies, display generated plots inline
# - Open logs folder and final report
#
# Requirements: pip install pillow matplotlib pandas
# (You already have sklearn, joblib, torch, etc.)

import os
import sys
import subprocess
import threading
import queue
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# -------------------------------------------------------------------
# PROJECT ROOT + LOGS
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent  # e.g. D:\EdgeCamAdaptive
LOGS = PROJECT_ROOT / "logs"
LOGS.mkdir(exist_ok=True)

PY = sys.executable  # current Python interpreter


def run_cmd_async(cmd, output_cb, done_cb=None, cwd=None):
    """Run a shell command in a thread and stream stdout to output_cb."""
    def worker():
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=cwd or PROJECT_ROOT,
            )
            for line in iter(proc.stdout.readline, ""):
                if not line:
                    break
                output_cb(line.rstrip())
            proc.wait()
            if done_cb:
                done_cb(proc.returncode)
        except Exception as e:
            output_cb(f"[ERROR] {e}")
            if done_cb:
                done_cb(-1)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return t


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EdgeCamAdaptive++ Control Center")
        self.geometry("1100x720")

        # left = controls, right = console + plots
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.proc = None  # live run process handler
        self.console_lines = queue.Queue()

        self._build_controls()
        self._build_console_and_plots()
        self._pump_console()

    # ------------------------------------------------------------------
    # UI layout
    # ------------------------------------------------------------------
    def _build_controls(self):
        panel = ttk.Frame(self, padding=10)
        panel.grid(row=0, column=0, sticky="ns")

        # Run mode
        ttk.Label(panel, text="Run Mode", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        self.mode_var = tk.StringVar(value="selector")
        for i, (label, val) in enumerate(
            [("Selector", "selector"), ("RL", "rl"), ("Learned", "learned"), ("Frozen", "frozen")]
        ):
            ttk.Radiobutton(panel, text=label, value=val, variable=self.mode_var).grid(
                row=1, column=i, sticky="w"
            )

        # Frozen config
        row = 2
        ttk.Label(panel, text="Frozen tier:").grid(row=row, column=0, sticky="w")
        self.frozen_tier = tk.StringVar(value="n")
        ttk.Combobox(
            panel, textvariable=self.frozen_tier, values=["n", "s", "m"], width=4, state="readonly"
        ).grid(row=row, column=1, sticky="w")
        ttk.Label(panel, text="size:").grid(row=row, column=2, sticky="e")
        self.frozen_size = tk.StringVar(value="640")
        ttk.Entry(panel, textvariable=self.frozen_size, width=6).grid(
            row=row, column=3, sticky="w"
        )

        ttk.Separator(panel).grid(row=row + 1, column=0, columnspan=4, pady=8, sticky="ew")

        # Network / offloading knobs
        ttk.Label(
            panel, text="Offloading / Network", font=("Segoe UI", 10, "bold")
        ).grid(row=row + 2, column=0, columnspan=4, sticky="w", pady=(0, 6))
        row += 3

        self.jpeg_ratio = tk.StringVar(value="0.05")
        ttk.Label(panel, text="JPEG ratio").grid(row=row, column=0, sticky="w")
        ttk.Entry(panel, textvariable=self.jpeg_ratio, width=8).grid(
            row=row, column=1, sticky="w"
        )

        row += 1
        ttk.Label(panel, text="Fog uplink Mbps").grid(row=row, column=0, sticky="w")
        self.fog_up = tk.StringVar(value="20")
        ttk.Entry(panel, textvariable=self.fog_up, width=8).grid(
            row=row, column=1, sticky="w"
        )
        ttk.Label(panel, text="Fog downlink Mbps").grid(row=row, column=2, sticky="e")
        self.fog_down = tk.StringVar(value="50")
        ttk.Entry(panel, textvariable=self.fog_down, width=8).grid(
            row=row, column=3, sticky="w"
        )

        row += 1
        ttk.Label(panel, text="Fog RTT ms").grid(row=row, column=0, sticky="w")
        self.fog_rtt = tk.StringVar(value="15")
        ttk.Entry(panel, textvariable=self.fog_rtt, width=8).grid(
            row=row, column=1, sticky="w"
        )
        ttk.Label(panel, text="Fog proc ms").grid(row=row, column=2, sticky="e")
        self.fog_proc = tk.StringVar(value="28")
        ttk.Entry(panel, textvariable=self.fog_proc, width=8).grid(
            row=row, column=3, sticky="w"
        )

        row += 1
        ttk.Label(panel, text="Cloud uplink Mbps").grid(row=row, column=0, sticky="w")
        self.cloud_up = tk.StringVar(value="50")
        ttk.Entry(panel, textvariable=self.cloud_up, width=8).grid(
            row=row, column=1, sticky="w"
        )
        ttk.Label(panel, text="Cloud downlink Mbps").grid(row=row, column=2, sticky="e")
        self.cloud_down = tk.StringVar(value="200")
        ttk.Entry(panel, textvariable=self.cloud_down, width=8).grid(
            row=row, column=3, sticky="w"
        )

        row += 1
        ttk.Label(panel, text="Cloud RTT ms").grid(row=row, column=0, sticky="w")
        self.cloud_rtt = tk.StringVar(value="45")
        ttk.Entry(panel, textvariable=self.cloud_rtt, width=8).grid(
            row=row, column=1, sticky="w"
        )
        ttk.Label(panel, text="Cloud proc ms").grid(row=row, column=2, sticky="e")
        self.cloud_proc = tk.StringVar(value="20")
        ttk.Entry(panel, textvariable=self.cloud_proc, width=8).grid(
            row=row, column=3, sticky="w"
        )

        ttk.Separator(panel).grid(row=row + 1, column=0, columnspan=4, pady=8, sticky="ew")

        # Start / Stop buttons
        row += 2
        ttk.Button(panel, text="▶ Start Run", command=self.start_run).grid(
            row=row, column=0, columnspan=2, sticky="ew"
        )
        ttk.Button(panel, text="■ Stop Run", command=self.stop_run).grid(
            row=row, column=2, columnspan=2, sticky="ew"
        )
        row += 1

        # Training section
        ttk.Label(panel, text="Training", font=("Segoe UI", 10, "bold")).grid(
            row=row, column=0, columnspan=4, sticky="w", pady=(10, 6)
        )
        row += 1
        ttk.Button(
            panel, text="Train Latency Predictor", command=self.train_predictor
        ).grid(row=row, column=0, columnspan=4, sticky="ew")
        row += 1
        ttk.Button(panel, text="Train Selector", command=self.train_selector).grid(
            row=row, column=0, columnspan=4, sticky="ew"
        )
        row += 1
        ttk.Button(panel, text="Train RL Policy", command=self.train_rl).grid(
            row=row, column=0, columnspan=4, sticky="ew"
        )
        row += 1
        ttk.Button(
            panel, text="Online Retrain (once)", command=self.online_retrain_once
        ).grid(row=row, column=0, columnspan=4, sticky="ew")
        row += 1

        ttk.Separator(panel).grid(row=row, column=0, columnspan=4, pady=8, sticky="ew")
        row += 1

        # Analysis section
        ttk.Label(panel, text="Analysis", font=("Segoe UI", 10, "bold")).grid(
            row=row, column=0, columnspan=4, sticky="w", pady=(0, 6)
        )
        row += 1
        ttk.Button(
            panel, text="Analyze Latest Offload", command=self.analyze_offload
        ).grid(row=row, column=0, columnspan=4, sticky="ew")
        row += 1
        ttk.Button(
            panel, text="Compare Policies (pick files)", command=self.compare_policies
        ).grid(row=row, column=0, columnspan=4, sticky="ew")
        row += 1

        ttk.Separator(panel).grid(row=row, column=0, columnspan=4, pady=8, sticky="ew")
        row += 1

        # Utils
        ttk.Button(
            panel, text="Open Logs Folder", command=lambda: self.open_path(LOGS)
        ).grid(row=row, column=0, columnspan=4, sticky="ew")
        row += 1
        pdf = LOGS / "final_project_report.pdf"
        ttk.Button(
            panel, text="Open Final Report", command=lambda: self.open_path(pdf)
        ).grid(row=row, column=0, columnspan=4, sticky="ew")
        row += 1

    def _build_console_and_plots(self):
        right = ttk.Frame(self, padding=(10, 10, 10, 10))
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        # Console
        ttk.Label(right, text="Console", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        self.console = tk.Text(right, height=12, wrap="word")
        self.console.grid(row=1, column=0, sticky="nsew")
        self.console.configure(state="disabled")

        # Plots viewer
        ttk.Label(right, text="Plots", font=("Segoe UI", 10, "bold")).grid(
            row=2, column=0, sticky="w", pady=(10, 0)
        )
        self.plot_canvas = tk.Label(right, background="#222")
        self.plot_canvas.grid(row=3, column=0, sticky="nsew")
        right.rowconfigure(3, weight=1)

        # Plot controls
        tools = ttk.Frame(right)
        tools.grid(row=4, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(
            tools, text="Show Latest Offload Plot", command=self.show_latest_offload_plot
        ).pack(side="left")
        ttk.Button(
            tools,
            text="Show Compare Hist",
            command=lambda: self.show_plot(LOGS / "compare_latency_hist.png"),
        ).pack(side="left")
        ttk.Button(
            tools,
            text="Show Compare CDF",
            command=lambda: self.show_plot(LOGS / "compare_latency_cdf.png"),
        ).pack(side="left")
        ttk.Button(
            tools,
            text="Show Compare Offload Bars",
            command=lambda: self.show_plot(LOGS / "compare_offload_bars.png"),
        ).pack(side="left")

    # ------------------------------------------------------------------
    # Console streaming
    # ------------------------------------------------------------------
    def _append_console(self, line: str):
        self.console_lines.put(line)

    def _pump_console(self):
        try:
            while True:
                line = self.console_lines.get_nowait()
                self.console.configure(state="normal")
                self.console.insert("end", line + "\n")
                self.console.see("end")
                self.console.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(80, self._pump_console)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def start_run(self):
        if self.proc is not None:
            messagebox.showinfo("Run", "A run is already in progress.")
            return

        mode = self.mode_var.get()  # selector / rl / learned / frozen

        # This is the crucial part: use the SAME CLI as your working manual runs.
        # Example: python run_realtime.py --mode selector ...
        args = [
            PY,
            str(PROJECT_ROOT / "run_realtime.py"),
            "--mode",
            mode,
            "--jpeg-ratio",
            self.jpeg_ratio.get(),
            "--fog-uplink",
            self.fog_up.get(),
            "--fog-downlink",
            self.fog_down.get(),
            "--fog-rtt",
            self.fog_rtt.get(),
            "--fog-proc",
            self.fog_proc.get(),
            "--cloud-uplink",
            self.cloud_up.get(),
            "--cloud-downlink",
            self.cloud_down.get(),
            "--cloud-rtt",
            self.cloud_rtt.get(),
            "--cloud-proc",
            self.cloud_proc.get(),
            "--log-prefix",
            mode,
        ]

        if mode == "frozen":
            args += [
                "--frozen-tier",
                self.frozen_tier.get(),
                "--frozen-size",
                self.frozen_size.get(),
            ]

        cmd_str = " ".join(args)
        self._append_console(f">>> {cmd_str}")

        try:
            # Run as subprocess so OpenCV window can open independently
            self.proc = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=PROJECT_ROOT,
            )

            def reader():
                for line in iter(self.proc.stdout.readline, ""):
                    if not line:
                        break
                    self._append_console(line.rstrip())
                self.proc.wait()
                self._append_console(f"[run exited {self.proc.returncode}]")
                self.proc = None

            threading.Thread(target=reader, daemon=True).start()
        except Exception as e:
            self._append_console(f"[ERROR starting run] {e}")
            self.proc = None

    def stop_run(self):
        if self.proc is None:
            messagebox.showinfo("Run", "No active run.")
            return
        try:
            self.proc.terminate()
        except Exception:
            pass
        self._append_console("[sent terminate]")

    # Training commands
    def train_predictor(self):
        self._append_console(">>> Train latency predictor")
        run_cmd_async(
            [PY, str(PROJECT_ROOT / "train_latency_predictor.py")],
            self._append_console,
        )

    def train_selector(self):
        self._append_console(">>> Train adaptive selector")
        run_cmd_async(
            [PY, str(PROJECT_ROOT / "train_adaptive_selector.py")],
            self._append_console,
        )

    def train_rl(self):
        self._append_console(">>> Train RL policy")
        run_cmd_async(
            [PY, str(PROJECT_ROOT / "train_rl_controller.py")],
            self._append_console,
        )

    def online_retrain_once(self):
        self._append_console(">>> Online retrain (once)")
        run_cmd_async(
            [PY, str(PROJECT_ROOT / "control" / "online_trainer.py"), "--once"],
            self._append_console,
        )

    # Analysis
    def analyze_offload(self):
        self._append_console(">>> Analyze latest offload")

        def done(_):
            # hook for auto-showing a generated plot if needed
            pass

        run_cmd_async(
            [PY, str(PROJECT_ROOT / "analyze_offload.py")],
            self._append_console,
            done_cb=done,
        )

    def compare_policies(self):
        files = filedialog.askopenfilenames(
            title="Select 2–3 CSV log files",
            initialdir=str(LOGS),
            filetypes=[("CSV", "*.csv")],
        )
        if not files:
            return
        args = [PY, str(PROJECT_ROOT / "compare_policies.py")] + list(files)
        self._append_console(">>> " + " ".join(args))

        def done(_):
            # auto-show a plot after it finishes
            self.show_plot(LOGS / "compare_latency_cdf.png")

        run_cmd_async(args, self._append_console, done_cb=done)

    # Misc helpers
    def open_path(self, p: Path):
        p = Path(p)
        if not p.exists():
            messagebox.showerror("Open", f"Path not found:\n{p}")
            return
        try:
            if p.is_dir():
                if os.name == "nt":
                    os.startfile(p)
                else:
                    subprocess.run(["open", str(p)])
            else:
                if os.name == "nt":
                    os.startfile(p)
                else:
                    subprocess.run(["open", str(p)])
        except Exception as e:
            messagebox.showerror("Open", str(e))

    # ------------------------------------------------------------------
    # Plot helpers
    # ------------------------------------------------------------------
    def show_latest_offload_plot(self):
        # If you later save a figure from analyze_offload, load it here.
        p = LOGS / "compare_latency_cdf.png"
        if p.exists():
            self.show_plot(p)
        else:
            messagebox.showinfo(
                "Plots", "Run a comparison first to generate plots."
            )

    def show_plot(self, path: Path):
        p = Path(path)
        if not p.exists():
            messagebox.showerror("Plot", f"File not found:\n{p}")
            return
        try:
            img = Image.open(p)
            # Fit to right panel size
            w = self.plot_canvas.winfo_width() or 800
            h = self.plot_canvas.winfo_height() or 400
            img = img.copy()
            img.thumbnail((w, h))
            self._img = ImageTk.PhotoImage(img)
            self.plot_canvas.configure(image=self._img)
        except Exception as e:
            messagebox.showerror("Plot", str(e))


if __name__ == "__main__":
    App().mainloop()
