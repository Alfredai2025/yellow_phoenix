#!/usr/bin/env python3
"""
Yellow Phoenix PC Benchmark (Windows GUI)

Usage:
    python bench_gui.py

Package to a single .exe on Windows:
    pip install pyinstaller
    pyinstaller --onefile --windowed bench_gui.py
    # The .exe will be in dist/bench_gui.exe
"""

import mmap
import os
import random
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HASH_LEN = 32


class BenchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Yellow Phoenix PC Benchmark")
        self.root.geometry("500x420")
        self.root.resizable(False, False)

        self.file_path = None

        ttk.Label(root, text="Yellow Phoenix PC Benchmark", font=("Arial", 16, "bold")).pack(pady=10)

        self.status = ttk.Label(root, text="No mesh file selected", foreground="gray")
        self.status.pack(pady=5)

        ttk.Button(root, text="Select mesh file (.bin)", command=self.select_file).pack(pady=5)

        self.info = ttk.Label(root, text="")
        self.info.pack(pady=5)

        ttk.Button(root, text="Run Benchmark", command=self.run_benchmark).pack(pady=10)

        self.result = tk.Text(root, height=12, width=55, state="disabled", bg="#f5f5f5")
        self.result.pack(pady=10)

    def log(self, text):
        self.result.config(state="normal")
        self.result.delete("1.0", tk.END)
        self.result.insert(tk.END, text)
        self.result.config(state="disabled")

    def select_file(self):
        path = filedialog.askopenfilename(
            title="Select a Yellow Phoenix mesh file",
            filetypes=[("Mesh files", "*.bin"), ("All files", "*.*")],
        )
        if not path:
            return
        self.file_path = path
        size = os.path.getsize(path)
        n = size // HASH_LEN
        self.status.config(text=f"Selected: {os.path.basename(path)}", foreground="green")
        self.info.config(text=f"Records: {n:,}  |  File size: {size / (1024 * 1024):.1f} MB")
        self.log("Click 'Run Benchmark' to start.")

    def run_benchmark(self):
        if not self.file_path:
            messagebox.showwarning("No file", "Please select a mesh file first.")
            return

        try:
            self.status.config(text="Running benchmark...", foreground="blue")
            self.root.update()

            size = os.path.getsize(self.file_path)
            n = size // HASH_LEN
            if n == 0 or size % HASH_LEN != 0:
                raise ValueError("Invalid mesh file size")

            samples = 1000
            with open(self.file_path, "rb") as f:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    rng = random.Random(42)

                    # Warmup
                    for _ in range(min(100, samples)):
                        idx = rng.randint(0, n - 1)
                        _ = mm[idx * HASH_LEN : (idx + 1) * HASH_LEN]

                    times = []
                    for _ in range(samples):
                        idx = rng.randint(0, n - 1)
                        start = time.perf_counter_ns()
                        _ = mm[idx * HASH_LEN : (idx + 1) * HASH_LEN]
                        elapsed = time.perf_counter_ns() - start
                        times.append(elapsed)

            times.sort()
            p50 = times[samples // 2]
            p99 = times[int(samples * 0.99)]
            total = sum(times)
            mem_mb = size / (1024 * 1024)

            report = (
                f"Mesh: {os.path.basename(self.file_path)}\n"
                f"Records: {n:,}\n"
                f"Samples: {samples:,}\n"
                f"P50 latency: {p50 / 1000:.3f} µs\n"
                f"P99 latency: {p99 / 1000:.3f} µs\n"
                f"Total time: {total / 1_000_000:.3f} ms\n"
                f"File memory: {mem_mb:.1f} MB\n"
            )
            self.log(report)
            self.status.config(text="Benchmark complete", foreground="green")
        except Exception as e:
            self.status.config(text="Benchmark failed", foreground="red")
            messagebox.showerror("Error", str(e))


def main():
    root = tk.Tk()
    app = BenchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
