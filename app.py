"""Low-Light Image Enhancement System - desktop GUI (Tkinter).

    python app.py                         # start the program
    python app.py --open data/real_LIME/1.bmp --method "Ours (LIME-AE-DN)"   # open + enhance at start

Features
  * open any JPG/PNG/BMP photo, choose an algorithm, tune its parameters
  * side-by-side view of the original and the enhanced image + brightness histograms
  * quality metrics (brightness, entropy, colourfulness, LOE, run time;
    PSNR/SSIM too when a normal-light reference image is loaded)
  * "Compare all" window showing every algorithm on the current image
  * save the result
"""
import argparse
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from lowlight.methods import METHODS, enhance
from lowlight.metrics import psnr, ssim, loe, entropy, mean_brightness, colorfulness

# parameters exposed for each method: (name, label, from, to, resolution, default)
PARAMS = {
    "Gamma (adaptive)": [],
    "Histogram Eq.": [],
    "CLAHE": [("clip_limit", "Clip limit", 1.0, 8.0, 0.5, 3.0), ("tile", "Tile grid", 2, 16, 1, 8)],
    "MSRCR": [],
    "LIME": [("alpha", "Smoothness alpha", 0.05, 1.0, 0.05, 0.15), ("gamma", "Gamma", 0.3, 1.0, 0.05, 0.8)],
    "Ours (LIME-AE-DN)": [("target", "Target brightness", 0.25, 0.65, 0.01, 0.40),
                          ("denoise_k", "Denoise strength", 0.0, 2.5, 0.1, 1.2),
                          ("alpha", "Smoothness alpha", 0.05, 1.0, 0.05, 0.15)],
}
INT_PARAMS = {"tile"}
VIEW_W, VIEW_H = 430, 330


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, img):
    ext = "." + path.rsplit(".", 1)[-1] if "." in path else ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def to_tk(img_bgr, w=VIEW_W, h=VIEW_H):
    ih, iw = img_bgr.shape[:2]
    s = min(w / iw, h / ih)
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (max(1, int(iw * s)), max(1, int(ih * s))),
                                  interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


def histogram_image(img_bgr, w=VIEW_W, h=90):
    """Small RGB histogram drawn with OpenCV."""
    canvas = np.full((h, w, 3), 250, np.uint8)
    hists = [cv2.calcHist([img_bgr], [c], None, [128], [0, 256]).ravel() for c in range(3)]
    peak = max(hh[1:-1].max() for hh in hists) + 1e-6  # ignore the clipped end bins when scaling
    for hist, col in zip(hists, [(255, 0, 0), (0, 160, 0), (0, 0, 255)]):
        hist = np.minimum(hist / peak, 1.0) * (h - 6)
        pts = np.array([[int(i * w / 128), h - 3 - int(v)] for i, v in enumerate(hist)], np.int32)
        cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
    return canvas


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Low-Light Image Enhancement System")
        self.geometry("1200x700")
        self.minsize(1180, 690)
        self.src = None
        self.ref = None
        self.result = None
        self.param_vars = {}
        self._tk_refs = []
        self._build()

    # ---------------- layout ----------------
    def _build(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Helvetica", 15, "bold"))
        style.configure("Head.TLabel", font=("Helvetica", 11, "bold"))

        side = ttk.Frame(self, padding=10)
        side.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(side, text="Low-Light Enhancement", style="Title.TLabel").pack(anchor="w", pady=(0, 10))

        ttk.Button(side, text="Open image…", command=self.open_image).pack(fill=tk.X, pady=2)
        ttk.Button(side, text="Load reference (optional)…", command=self.open_reference).pack(fill=tk.X, pady=2)

        ttk.Label(side, text="Algorithm", style="Head.TLabel").pack(anchor="w", pady=(14, 2))
        self.method = tk.StringVar(value="Ours (LIME-AE-DN)")
        cb = ttk.Combobox(side, textvariable=self.method, values=list(METHODS), state="readonly", width=26)
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", lambda e: self._build_params())

        ttk.Label(side, text="Parameters", style="Head.TLabel").pack(anchor="w", pady=(14, 2))
        self.param_frame = ttk.Frame(side)
        self.param_frame.pack(fill=tk.X)
        self._build_params()

        self.btn_run = ttk.Button(side, text="Enhance  ▶", command=self.run)
        self.btn_run.pack(fill=tk.X, pady=(16, 2))
        ttk.Button(side, text="Compare all algorithms", command=self.compare_all).pack(fill=tk.X, pady=2)
        ttk.Button(side, text="Save result…", command=self.save).pack(fill=tk.X, pady=2)

        ttk.Label(side, text="Quality metrics", style="Head.TLabel").pack(anchor="w", pady=(16, 2))
        self.metrics = tk.Text(side, width=32, height=11, font=("Courier", 10), relief=tk.FLAT,
                               background="#f4f4f4")
        self.metrics.pack(fill=tk.X)
        self.metrics.insert("1.0", "Open an image to start.")
        self.metrics.configure(state=tk.DISABLED)

        main = ttk.Frame(self, padding=(0, 10, 10, 10))
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        for col, title in enumerate(["Original", "Enhanced"]):
            ttk.Label(main, text=title, style="Head.TLabel").grid(row=0, column=col, pady=(0, 4))
            blank = ImageTk.PhotoImage(Image.new("RGB", (VIEW_W, VIEW_H), (34, 34, 34)))
            self._tk_refs.append((-1, blank))
            panel = tk.Label(main, image=blank, bg="#222")
            panel.grid(row=1, column=col, padx=4)
            hist = tk.Label(main, bg="#fafafa")
            hist.grid(row=2, column=col, padx=4, pady=4)
            setattr(self, f"panel{col}", panel)
            setattr(self, f"hist{col}", hist)
        self.status = tk.StringVar(value="Ready")
        ttk.Label(main, textvariable=self.status, foreground="#555").grid(row=3, column=0, columnspan=2,
                                                                          sticky="w", pady=(6, 0))
        self.progress = ttk.Progressbar(main, mode="indeterminate", length=300)
        self.progress.grid(row=3, column=1, sticky="e")

    def _build_params(self):
        for w in self.param_frame.winfo_children():
            w.destroy()
        self.param_vars = {}
        specs = PARAMS.get(self.method.get(), [])
        if not specs:
            ttk.Label(self.param_frame, text="(automatic – no parameters)", foreground="#777").pack(anchor="w")
        for name, text, lo, hi, res, default in specs:
            var = tk.DoubleVar(value=default)
            row = ttk.Frame(self.param_frame)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=text).pack(anchor="w")
            val = ttk.Label(row, text=f"{default:g}", width=5)
            val.pack(side=tk.RIGHT)
            sc = tk.Scale(row, from_=lo, to=hi, resolution=res, orient=tk.HORIZONTAL, variable=var,
                          showvalue=False, length=190)
            sc.pack(side=tk.LEFT, fill=tk.X, expand=True)
            var.trace_add("write", lambda *a, v=var, l=val: l.configure(text=f"{v.get():g}"))
            self.param_vars[name] = var

    # ---------------- actions ----------------
    def open_image(self, path=None):
        path = path or filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        img = read_image(path)
        if img is None:
            messagebox.showerror("Error", f"Cannot read {path}")
            return
        self.src, self.result, self.ref = img, None, None
        self._show(0, img)
        blank = ImageTk.PhotoImage(Image.new("RGB", (VIEW_W, VIEW_H), (34, 34, 34)))
        self._tk_refs.append((1, blank))
        self.panel1.configure(image=blank)
        self.hist1.configure(image="")
        self.status.set(f"Loaded {path}  ({img.shape[1]}×{img.shape[0]})")
        self._set_metrics(self._metric_text(img, None, None))

    def open_reference(self):
        if self.src is None:
            messagebox.showinfo("Info", "Open the low-light image first.")
            return
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            ref = read_image(path)
            if ref is not None:
                self.ref = cv2.resize(ref, (self.src.shape[1], self.src.shape[0]))
                self.status.set("Reference loaded – PSNR/SSIM will be shown")

    def run(self):
        if self.src is None:
            messagebox.showinfo("Info", "Please open an image first.")
            return
        params = {k: (int(v.get()) if k in INT_PARAMS else float(v.get())) for k, v in self.param_vars.items()}
        method = self.method.get()
        self.btn_run.state(["disabled"])
        self.progress.start(10)
        self.status.set(f"Running {method}…")

        def work():
            try:
                out, sec = enhance(self.src, method, **params)
                self.after(0, self._done, out, sec, method)
            except Exception as exc:  # show any error in the UI instead of crashing
                self.after(0, self._fail, exc)

        threading.Thread(target=work, daemon=True).start()

    def _done(self, out, sec, method):
        self.progress.stop()
        self.btn_run.state(["!disabled"])
        self.result = out
        self._show(1, out)
        self.status.set(f"{method} finished in {sec:.2f} s")
        self._set_metrics(self._metric_text(self.src, out, sec))

    def _fail(self, exc):
        self.progress.stop()
        self.btn_run.state(["!disabled"])
        messagebox.showerror("Error", str(exc))

    def save(self):
        if self.result is None:
            messagebox.showinfo("Info", "Nothing to save yet.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path and write_image(path, self.result):
            self.status.set(f"Saved {path}")

    def compare_all(self):
        if self.src is None:
            messagebox.showinfo("Info", "Please open an image first.")
            return
        win = tk.Toplevel(self)
        win.title("All algorithms")
        ttk.Label(win, text="Running all algorithms…").grid(row=0, column=0, padx=20, pady=20)
        small = self.src
        h, w = small.shape[:2]
        if max(h, w) > 900:
            s = 900 / max(h, w)
            small = cv2.resize(small, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

        def work():
            outs = [("Original", small, 0.0)] + [(m,) + enhance(small, m) for m in METHODS]
            self.after(0, self._show_grid, win, outs)

        threading.Thread(target=work, daemon=True).start()

    def _show_grid(self, win, outs):
        for wdg in win.winfo_children():
            wdg.destroy()
        refs = []
        for i, (name, img, sec) in enumerate(outs):
            r, c = divmod(i, 4)
            ph = to_tk(img, 290, 220)
            refs.append(ph)
            tk.Label(win, image=ph, bg="#222").grid(row=2 * r, column=c, padx=4, pady=(6, 0))
            txt = name if sec == 0 else f"{name}  ({sec:.2f}s, Y={mean_brightness(img):.0f})"
            ttk.Label(win, text=txt).grid(row=2 * r + 1, column=c)
        win._refs = refs

    # ---------------- helpers ----------------
    def _show(self, col, img):
        ph = to_tk(img)
        hist = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(histogram_image(img), cv2.COLOR_BGR2RGB)))
        getattr(self, f"panel{col}").configure(image=ph)
        getattr(self, f"hist{col}").configure(image=hist)
        self._tk_refs = [r for r in self._tk_refs if r[0] != col] + [(col, ph), (col, hist)]

    def _metric_text(self, src, out, sec):
        lines = [f"{'':14s}{'input':>8s}{'output':>9s}"]
        rows = [("Brightness", mean_brightness), ("Entropy", entropy), ("Colourful.", colorfulness)]
        for name, fn in rows:
            o = f"{fn(out):9.2f}" if out is not None else f"{'-':>9s}"
            lines.append(f"{name:14s}{fn(src):8.2f}{o}")
        if out is not None:
            lines.append(f"{'LOE':14s}{'':8s}{loe(src, out):9.1f}")
            lines.append(f"{'Time (s)':14s}{'':8s}{sec:9.2f}")
            if self.ref is not None:
                lines.append(f"{'PSNR (dB)':14s}{psnr(self.ref, src):8.2f}{psnr(self.ref, out):9.2f}")
                lines.append(f"{'SSIM':14s}{ssim(self.ref, src):8.3f}{ssim(self.ref, out):9.3f}")
        return "\n".join(lines)

    def _set_metrics(self, text):
        self.metrics.configure(state=tk.NORMAL)
        self.metrics.delete("1.0", tk.END)
        self.metrics.insert("1.0", text)
        self.metrics.configure(state=tk.DISABLED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", help="image to open at start-up")
    ap.add_argument("--method", help="algorithm to run at start-up")
    ap.add_argument("--reference", help="normal-light reference image")
    ap.add_argument("--compare", action="store_true", help="open the compare-all window at start-up")
    args = ap.parse_args()
    app = App()
    if args.open:
        app.open_image(args.open)
        if args.reference:
            ref = read_image(args.reference)
            app.ref = cv2.resize(ref, (app.src.shape[1], app.src.shape[0]))
        if args.method:
            app.method.set(args.method)
            app._build_params()
            app.after(300, app.run)
        if args.compare:
            app.after(500, app.compare_all)
    app.mainloop()


if __name__ == "__main__":
    main()
