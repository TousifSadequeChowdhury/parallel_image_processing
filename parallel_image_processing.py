import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
import multiprocessing as mp
import time
import os
import psutil


cv2.setNumThreads(1)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def apply_filter(img, filter_name):
    if filter_name == "Gaussian":
        result = img.copy()
        for _ in range(50):
            result = cv2.GaussianBlur(result, (21, 21), 5)
        return result

    if filter_name == "Sobel":
        result = img.copy()
        for _ in range(30):
            gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
            mag = cv2.magnitude(sx, sy)
            mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            result = cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)
        return result

    if filter_name == "Laplacian":
        result = img.copy()
        for _ in range(30):
            gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=5)
            lap = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            result = cv2.cvtColor(lap, cv2.COLOR_GRAY2BGR)
        return result

    return img


def process_chunk(args):
    chunk, filter_name, top_ghost, bottom_ghost = args
    processed = apply_filter(chunk, filter_name)

    if top_ghost and bottom_ghost:
        return processed[1:-1, :]
    if top_ghost:
        return processed[1:, :]
    if bottom_ghost:
        return processed[:-1, :]
    return processed


def split_with_ghost(img, workers, filter_name):
    h = img.shape[0]
    chunk_size = h // workers
    chunks = []

    for i in range(workers):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i != workers - 1 else h

        top_ghost = i != 0
        bottom_ghost = i != workers - 1

        g_start = start - 1 if top_ghost else start
        g_end = end + 1 if bottom_ghost else end

        chunk = img[g_start:g_end, :]
        chunks.append((chunk, filter_name, top_ghost, bottom_ghost))

    return chunks


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Parallel Image Processing Toolkit (Physical Core Edition)")
        self.root.geometry("1300x820")
        self.root.configure(bg="#121212")

        self.file_path = None
        self.physical_cores = psutil.cpu_count(logical=False) or 1
        self.logical_processors = psutil.cpu_count(logical=True) or self.physical_cores
        self.threads_per_core = max(1, self.logical_processors // self.physical_cores)

        tk.Label(
            root,
            text="Parallel Image Processing Toolkit",
            bg="#1f1f1f",
            fg="white",
            font=("Segoe UI", 18, "bold"),
            pady=10,
        ).pack(fill="x")

        tk.Label(
            root,
            text=(
                f"CPU |  "
                f"Physical Cores: {self.physical_cores}  |  "
                f"Logical Processors: {self.logical_processors}  |  "
                f"Method: Python Multiprocessing"
            ),
            bg="#1f1f1f",
            fg="#aaa",
            font=("Segoe UI", 9),
        ).pack()

        control = tk.Frame(root, bg="#1a1a1a")
        control.pack(fill="x", pady=5)

        tk.Button(
            control,
            text="Upload Image",
            command=self.upload_image,
            bg="#0078D7",
            fg="white",
            font=("Segoe UI", 10),
        ).pack(side="left", padx=10)

        tk.Label(control, text="Filter:", bg="#1a1a1a", fg="white").pack(side="left")
        self.filter_box = ttk.Combobox(
            control, values=["Gaussian", "Sobel", "Laplacian"], width=12
        )
        self.filter_box.current(0)
        self.filter_box.pack(side="left", padx=5)

        available_workers = self.build_worker_options()
        tk.Label(control, text="Physical Cores:", bg="#1a1a1a", fg="white").pack(side="left")
        self.core_box = ttk.Combobox(control, values=available_workers, width=5)
        self.core_box.current(min(1, len(available_workers) - 1))
        self.core_box.pack(side="left", padx=5)

        tk.Button(
            control,
            text="Run",
            command=self.run_parallel,
            bg="#28a745",
            fg="white",
            font=("Segoe UI", 10),
        ).pack(side="left", padx=10)

        tk.Button(
            control,
            text="Compare Filters",
            command=self.compare_filters,
            bg="#fd7e14",
            fg="white",
            font=("Segoe UI", 10),
        ).pack(side="left", padx=5)

        tk.Button(
            control,
            text="Compare Physical Cores",
            command=self.compare_cores,
            bg="#6f42c1",
            fg="white",
            font=("Segoe UI", 10),
        ).pack(side="left", padx=5)

        main = tk.Frame(root, bg="#121212")
        main.pack(fill="both", expand=True)

        left_frame = tk.Frame(main, bg="#2a2a2a")
        left_frame.pack(side="left", expand=True, fill="both", padx=10, pady=10)
        tk.Label(left_frame, text="Original Image", bg="#2a2a2a", fg="#aaa").pack()
        self.left_img = tk.Label(left_frame, bg="#2a2a2a")
        self.left_img.pack(expand=True, fill="both")

        right_frame = tk.Frame(main, bg="#2a2a2a")
        right_frame.pack(side="left", expand=True, fill="both", padx=10, pady=10)
        tk.Label(right_frame, text="Processed Output", bg="#2a2a2a", fg="#aaa").pack()
        self.right_img = tk.Label(right_frame, bg="#2a2a2a")
        self.right_img.pack(expand=True, fill="both")

        metrics_frame = tk.Frame(root, bg="#111")
        metrics_frame.pack(fill="x", padx=10)

        tk.Label(
            metrics_frame,
            text="Benchmark Results",
            bg="#111",
            fg="#0f0",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        self.metrics = tk.Text(
            metrics_frame, height=8, bg="#111", fg="#0f0", font=("Courier", 10)
        )
        self.metrics.pack(fill="x")

        self.status = tk.Label(
            root,
            text="Ready - Upload an image to begin",
            bg="#000",
            fg="white",
            font=("Segoe UI", 9),
        )
        self.status.pack(fill="x")

    def build_worker_options(self):
        values = {1}
        power = 1
        while power <= self.physical_cores:
            values.add(power)
            power *= 2
        values.add(self.physical_cores)
        return [str(v) for v in sorted(values)]

    def show_image(self, img, label):
        if len(img.shape) == 3 and img.shape[2] == 3:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = img
        pil_img = Image.fromarray(img_rgb.astype(np.uint8))
        pil_img = pil_img.resize((400, 300))
        imgtk = ImageTk.PhotoImage(pil_img)
        label.imgtk = imgtk
        label.config(image=imgtk)

    def upload_image(self):
        self.file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff")]
        )
        if not self.file_path:
            return
        img = cv2.imread(self.file_path)
        h, w = img.shape[:2]
        self.show_image(img, self.left_img)
        self.status.config(text=f"Loaded: {os.path.basename(self.file_path)} - {w}x{h} px")
        self.log(f"[IMAGE] {os.path.basename(self.file_path)} - {w}x{h} pixels\n")

    def log(self, text):
        self.metrics.insert(tk.END, text)
        self.metrics.see(tk.END)

    def open_cpu_popup(self):
        self.monitoring = True
        self.cpu_window = tk.Toplevel(self.root)
        self.cpu_window.title("Live Physical Core Usage")
        self.cpu_window.geometry("350x360")
        self.cpu_window.configure(bg="#111")

        tk.Label(
            self.cpu_window,
            text="Physical Core Usage (Estimated)",
            bg="#111",
            fg="white",
            font=("Segoe UI", 11, "bold"),
        ).pack(pady=5)

        self.cpu_bars = []
        self.cpu_labels = []

        for i in range(self.physical_cores):
            frame = tk.Frame(self.cpu_window, bg="#111")
            frame.pack(fill="x", padx=10, pady=2)
            tk.Label(frame, text=f"Core {i}", bg="#111", fg="white", width=8).pack(side="left")
            bar = ttk.Progressbar(frame, length=180, maximum=100)
            bar.pack(side="left", padx=5)
            lbl = tk.Label(frame, text="0%", bg="#111", fg="#0f0", width=5)
            lbl.pack(side="right")
            self.cpu_bars.append(bar)
            self.cpu_labels.append(lbl)

        self.update_cpu_popup()

    def update_cpu_popup(self):
        if not getattr(self, "monitoring", False):
            return

        logical_usage = psutil.cpu_percent(percpu=True)
        physical_usage = []

        for i in range(self.physical_cores):
            start = i * self.threads_per_core
            end = min(start + self.threads_per_core, len(logical_usage))
            group = logical_usage[start:end] or [0.0]
            physical_usage.append(sum(group) / len(group))

        for i, usage in enumerate(physical_usage):
            self.cpu_bars[i]["value"] = usage
            self.cpu_labels[i].config(text=f"{usage:.0f}%")

        self.root.after(500, self.update_cpu_popup)

    def close_cpu_popup(self):
        self.monitoring = False
        if hasattr(self, "cpu_window"):
            self.cpu_window.destroy()

    def run_parallel(self):
        if not self.file_path:
            self.status.config(text="Please upload an image first!")
            return

        workers = int(self.core_box.get())
        workers = min(workers, self.physical_cores)

        filter_name = self.filter_box.get()
        img = cv2.imread(self.file_path)

        self.open_cpu_popup()
        self.status.config(
            text=f"Processing - {filter_name} | {workers} physical core(s)..."
        )
        self.root.update()

        t1_start = time.perf_counter()
        seq = apply_filter(img, filter_name)
        t1 = time.perf_counter() - t1_start

        chunks = split_with_ghost(img, workers, filter_name)
        tN_start = time.perf_counter()
        with mp.Pool(processes=workers) as pool:
            results = pool.map(process_chunk, chunks)
        par = np.vstack(results)
        tN = time.perf_counter() - tN_start

        self.close_cpu_popup()

        speedup = t1 / tN if tN > 0 else 0
        efficiency = (speedup / workers) * 100

        try:
            diff = np.max(np.abs(seq.astype(np.float32) - par.astype(np.float32)))
        except Exception:
            diff = -1

        self.show_image(par, self.right_img)

        self.metrics.delete("1.0", tk.END)
        self.log(f"=== {filter_name} | {workers} Physical Core(s) ===\n")
        self.log(f"Sequential : {t1:.4f}s\n")
        self.log(f"Parallel   : {tN:.4f}s\n")
        self.log(
            f"Speedup    : {speedup:.3f}x  "
            f"{'Faster!' if speedup > 1 else 'Overhead dominates'}\n"
        )
        self.log(f"Efficiency : {efficiency:.1f}%\n")
        self.log(
            f"Max Diff   : {diff:.2f}  "
            f"{'Accurate' if diff < 5 else 'Check output'}\n"
        )

        self.status.config(
            text=(
                f"Done | Speedup: {speedup:.3f}x | "
                f"Efficiency: {efficiency:.1f}% | Diff: {diff:.2f}"
            )
        )

    def compare_filters(self):
        if not self.file_path:
            self.status.config(text="Please upload an image first!")
            return

        workers = int(self.core_box.get())
        workers = min(workers, self.physical_cores)
        img = cv2.imread(self.file_path)

        self.metrics.delete("1.0", tk.END)
        self.log(f"=== Filter Comparison | {workers} Physical Core(s) ===\n")
        self.log("(Heavy filters - please wait...)\n")
        self.root.update()

        for filter_name in ["Gaussian", "Sobel", "Laplacian"]:
            t1 = time.perf_counter()
            apply_filter(img, filter_name)
            t1 = time.perf_counter() - t1

            chunks = split_with_ghost(img, workers, filter_name)
            tN = time.perf_counter()
            with mp.Pool(processes=workers) as pool:
                pool.map(process_chunk, chunks)
            tN = time.perf_counter() - tN

            speedup = t1 / tN if tN > 0 else 0
            eff = (speedup / workers) * 100
            status = "OK" if speedup > 1 else "WARN"
            self.log(
                f"[{filter_name:10}] Seq={t1:.3f}s | Par={tN:.3f}s | "
                f"Speedup={speedup:.3f}x | Eff={eff:.1f}% {status}\n"
            )

        self.status.config(text="Filter comparison done!")

    def compare_cores(self):
        if not self.file_path:
            self.status.config(text="Please upload an image first!")
            return

        filter_name = self.filter_box.get()
        img = cv2.imread(self.file_path)

        self.metrics.delete("1.0", tk.END)
        self.log(f"=== Physical Core Comparison | {filter_name} ===\n")
        self.log("(Heavy filter - please wait...)\n")
        self.root.update()

        t1 = time.perf_counter()
        apply_filter(img, filter_name)
        t1 = time.perf_counter() - t1
        self.log(f"[1 Core ] Sequential = {t1:.4f}s (baseline)\n")

        for workers in [int(v) for v in self.build_worker_options() if int(v) > 1]:
            chunks = split_with_ghost(img, workers, filter_name)
            tN = time.perf_counter()
            with mp.Pool(processes=workers) as pool:
                pool.map(process_chunk, chunks)
            tN = time.perf_counter() - tN

            speedup = t1 / tN if tN > 0 else 0
            eff = (speedup / workers) * 100
            status = "OK" if speedup > 1 else "WARN"
            self.log(
                f"[{workers} Cores] Par={tN:.4f}s | "
                f"Speedup={speedup:.3f}x | Eff={eff:.1f}% {status}\n"
            )

        self.status.config(text="Physical core comparison done!")


if __name__ == "__main__":
    mp.freeze_support()
    root = tk.Tk()
    app = App(root)
    root.mainloop()
