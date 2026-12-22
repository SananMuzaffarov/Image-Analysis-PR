"""Running every algorithm on my OWN photos and saving comparison pictures + a metrics table.

    python run_my_photos.py                       # uses the folder my_photos/
    python run_my_photos.py --src "D:/night pics" # any other folder

Results go to my_results/:
    compare_<photo name>.jpg   - all 6 methods side by side
    ours_<photo name>.png      - our method's output alone (full size)
    my_photos_metrics.csv      - brightness, entropy, colourfulness, LOE, time per photo and method
    my_photos_summary.csv      - the averages (same columns as real_noref_summary.csv)
"""
import argparse
import csv
import os

import cv2
import numpy as np

from lowlight.methods import METHODS, enhance
from lowlight.metrics import loe, entropy, mean_brightness, colorfulness
from evaluate import grid, limit_size, list_images


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buf.tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="my_photos", help="folder with your low-light photos")
    ap.add_argument("--dst", default="my_results", help="where to save the results")
    ap.add_argument("--max-side", type=int, default=1200,
                    help="photos are shrunk to this size first (phone photos are huge and slow)")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        os.makedirs(args.src)
        print(f"Created the folder '{args.src}'. Put your dark photos in it and run this again.")
        return
    names = list_images(args.src)
    if not names:
        print(f"No .jpg/.png/.bmp photos found in '{args.src}'.")
        return
    os.makedirs(args.dst, exist_ok=True)

    rows = []
    for n in names:
        img = read_image(os.path.join(args.src, n))
        if img is None:
            print("skipped (cannot read):", n)
            continue
        img = limit_size(img, args.max_side)
        base = os.path.splitext(n)[0]
        outs = {"Input": img}
        rows.append({"photo": n, "method": "Input", "brightness": round(mean_brightness(img), 2),
                     "entropy": round(entropy(img), 3), "colorfulness": round(colorfulness(img), 2),
                     "loe": 0.0, "time": 0.0})
        for m in METHODS:
            out, sec = enhance(img, m)
            outs[m] = out
            rows.append({"photo": n, "method": m, "brightness": round(mean_brightness(out), 2),
                         "entropy": round(entropy(out), 3), "colorfulness": round(colorfulness(out), 2),
                         "loe": round(loe(img, out), 1), "time": round(sec, 3)})
        write_image(os.path.join(args.dst, f"compare_{base}.jpg"), grid(list(outs.values()), list(outs.keys()), 4))
        write_image(os.path.join(args.dst, f"ours_{base}.png"), outs["Ours (LIME-AE-DN)"])
        print("done:", n)

    if not rows:
        return
    with open(os.path.join(args.dst, "my_photos_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    keys = ["brightness", "entropy", "colorfulness", "loe", "time"]
    summary = []
    for m in ["Input"] + list(METHODS):
        sel = [r for r in rows if r["method"] == m]
        summary.append({"method": m, **{k: round(float(np.mean([r[k] for r in sel])), 3) for k in keys}})
    with open(os.path.join(args.dst, "my_photos_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method"] + keys)
        w.writeheader()
        w.writerows(summary)
    print("\nAverages over your photos:")
    for s in summary:
        print(f"  {s['method']:20s} brightness {s['brightness']:7.1f}  entropy {s['entropy']:5.2f}  "
              f"colourful {s['colorfulness']:6.1f}  LOE {s['loe']:7.1f}")
    print(f"\nSaved pictures and tables in '{args.dst}/'")


if __name__ == "__main__":
    main()
