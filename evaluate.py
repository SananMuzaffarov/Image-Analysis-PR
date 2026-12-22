"""Step 2: running every method on OUR test images, computing metrics and saving figures.

    python make_dataset.py     # step 1: my_dataset/normal -> my_dataset/pairs/gt + low
    python evaluate.py         # step 2: everything goes into results/

reads   my_dataset/pairs/gt + my_dataset/pairs/low   -> PSNR, SSIM, ablation, sensitivity
        my_dataset/real_dark/  (optional) real dark photos -> brightness, entropy, colourfulness, LOE
Either part is skipped if its folder is missing or empty.

Other folders:  python evaluate.py --pairs data/kodak24_pairs --real data/real_LIME data/real_DICM --out results_kodak
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np

from lowlight.methods import METHODS, enhance, lime, lime_dn
from lowlight.metrics import psnr, ssim, loe, entropy, mean_brightness, colorfulness

OUT = "results"
PAIRS = "my_dataset/pairs"
REAL_DIRS = ["my_dataset/real_dark"]
MAX_SIDE = 800


def imread(path):
    """cv2.imread that also works with non-English file names on Windows."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buf.tofile(path)
    return ok


def list_images(d):
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))


def limit_size(img, side=MAX_SIDE):
    h, w = img.shape[:2]
    s = min(1.0, side / max(h, w))
    return img if s == 1.0 else cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def grid(images, titles, cols, cell_w=360):
    cells = []
    for im, t in zip(images, titles):
        h, w = im.shape[:2]
        im = cv2.resize(im, (cell_w, int(h * cell_w / w)))
        cells.append(label(im, t))
    ch = max(c.shape[0] for c in cells)
    cells = [cv2.copyMakeBorder(c, 0, ch - c.shape[0], 0, 0, cv2.BORDER_CONSTANT) for c in cells]
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack([cv2.copyMakeBorder(c, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                       for c in cells[i:i + cols]]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarise(per_image, keys):
    out = []
    for m in per_image:
        row = {"method": m}
        for k in keys:
            row[k] = round(float(np.mean([r[k] for r in per_image[m]])), 4)
        out.append(row)
    return out


def paired_experiment():
    gt_dir, low_dir = os.path.join(PAIRS, "gt"), os.path.join(PAIRS, "low")
    names = list_images(low_dir)
    show = set(names[:2])  # comparison figures for the first two images
    methods = ["Input (low-light)"] + list(METHODS)
    per = {m: [] for m in methods}
    examples = {}
    for n in names:
        low = imread(os.path.join(low_dir, n))
        gt = imread(os.path.join(gt_dir, n))
        for m in methods:
            if m == "Input (low-light)":
                out, sec = low, 0.0
            else:
                out, sec = enhance(low, m)
            per[m].append({"image": n, "psnr": psnr(gt, out), "ssim": ssim(gt, out),
                           "loe": loe(gt, out), "time": sec})
            if n in show:
                examples.setdefault(n, {})[m] = out
        if n in examples:
            examples[n]["GT"] = gt
        print("paired", n)
    rows = summarise(per, ["psnr", "ssim", "loe", "time"])
    write_csv(f"{OUT}/paired_summary.csv", rows)
    write_csv(f"{OUT}/paired_per_image.csv",
              [dict(method=m, **r) for m in per for r in per[m]])
    for n, ex in examples.items():
        order = ["Input (low-light)"] + list(METHODS) + ["GT"]
        imwrite(f"{OUT}/fig_paired_{os.path.splitext(n)[0]}.jpg",
                    grid([ex[k] for k in order], [k.replace(" (low-light)", "") for k in order], 4))
    return rows


def ablation_experiment():
    gt_dir, low_dir = os.path.join(PAIRS, "gt"), os.path.join(PAIRS, "low")
    variants = {
        "A. LIME (fixed gamma 0.8)": lambda x: lime(x, gamma=0.8),
        "B. + adaptive exposure": lambda x: lime_dn(x, denoise_k=0.0),
        "C. + adaptive denoising (full)": lambda x: lime_dn(x),
    }
    per = {v: [] for v in variants}
    for n in list_images(low_dir):
        low = imread(os.path.join(low_dir, n))
        gt = imread(os.path.join(gt_dir, n))
        for v, fn in variants.items():
            out = fn(low)
            per[v].append({"psnr": psnr(gt, out), "ssim": ssim(gt, out)})
    rows = summarise(per, ["psnr", "ssim"])
    write_csv(f"{OUT}/ablation.csv", rows)
    sens = []
    names = list_images(low_dir)
    for target in (0.35, 0.40, 0.45, 0.50, 0.55):
        p = [psnr(imread(os.path.join(gt_dir, n)), lime_dn(imread(os.path.join(low_dir, n)), target=target))
             for n in names]
        sens.append({"target": target, "psnr": round(float(np.mean(p)), 3)})
    write_csv(f"{OUT}/sensitivity_target.csv", sens)
    return rows, sens


def real_experiment():
    per = {m: [] for m in METHODS}
    per["Input"] = []
    for d in REAL_DIRS:
        names = list_images(d)
        for n in names:
            low = limit_size(imread(os.path.join(d, n)))
            outs = {"Input": low}
            per["Input"].append({"loe": 0.0, "entropy": entropy(low), "brightness": mean_brightness(low),
                                 "colorfulness": colorfulness(low), "time": 0.0})
            for m in METHODS:
                out, sec = enhance(low, m)
                outs[m] = out
                per[m].append({"loe": loe(low, out), "entropy": entropy(out), "brightness": mean_brightness(out),
                               "colorfulness": colorfulness(out), "time": sec})
            if n in names[:3]:  # comparison figures for the first three photos
                imwrite(f"{OUT}/fig_real_{os.path.basename(d)}_{n.split('.')[0]}.jpg",
                            grid(list(outs.values()), list(outs.keys()), 4))
            print("real", d, n)
    if not per["Input"]:
        return None
    order = ["Input"] + list(METHODS)
    rows = summarise({m: per[m] for m in order}, ["loe", "entropy", "brightness", "colorfulness", "time"])
    write_csv(f"{OUT}/real_noref_summary.csv", rows)
    return rows


def illumination_figure():
    cands = [os.path.join(d, n) for d in REAL_DIRS for n in list_images(d)]
    cands += [os.path.join(PAIRS, "low", n) for n in list_images(os.path.join(PAIRS, "low"))]
    if not cands:
        return
    img = limit_size(imread(cands[0]))
    out, info = lime_dn(img, return_info=True)
    t_hat = img.max(axis=2)
    t = (info["illumination"] * 255).astype(np.uint8)
    cells = [img, cv2.cvtColor(t_hat, cv2.COLOR_GRAY2BGR), cv2.cvtColor(t, cv2.COLOR_GRAY2BGR), out]
    titles = ["Input", "Initial map max(R,G,B)", "Refined illumination T", "Output"]
    imwrite(f"{OUT}/fig_illumination.jpg", grid(cells, titles, 4))


def md_table(rows):
    keys = list(rows[0].keys())
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=PAIRS, help="folder containing gt/ and low/")
    ap.add_argument("--real", nargs="*", default=REAL_DIRS, help="folder(s) of real dark photos")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    PAIRS, REAL_DIRS, OUT = a.pairs, a.real, a.out
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    n_pairs = len(list_images(os.path.join(PAIRS, "low")))
    n_real = sum(len(list_images(d)) for d in REAL_DIRS)
    print(f"{n_pairs} test pairs in {PAIRS}, {n_real} real dark photos in {REAL_DIRS}")
    if n_pairs == 0 and n_real == 0:
        print("Nothing to evaluate. Put well-lit photos in my_dataset/normal and run make_dataset.py, "
              "and/or put dark photos in my_dataset/real_dark.")
        raise SystemExit
    illumination_figure()
    parts = []
    if n_pairs:
        paired = paired_experiment()
        abl, sens = ablation_experiment()
        parts += [("Paired (synthetic low-light, with ground truth)", paired), ("Ablation", abl),
                  ("Exposure-target sensitivity", sens)]
    if n_real:
        real = real_experiment()
        if real:
            parts.append(("Real dark photos (no reference)", real))
    with open(f"{OUT}/summary.md", "w") as fh:
        for title, rows in parts:
            fh.write(f"## {title}\n\n" + md_table(rows) + "\n\n")
    print(open(f"{OUT}/summary.md").read())
    print(f"done in {time.time() - t0:.0f}s - everything is in {OUT}/")
