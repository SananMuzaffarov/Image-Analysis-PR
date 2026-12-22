"""Step 3: testing every method on the LOL dataset (Wei et al., BMVC 2018).

LOL is a public benchmark of 500 REAL low-light / normal-light photo pairs (400 x 600):
    our485  - 485 pairs that deep-learning methods use for training
    eval15  -  15 pairs, the standard test split used in published papers
None of the six methods in this project is trained, so all 500 pairs can be used for testing.

    python get_lol.py          # download the full dataset once (about 350 MB) into lol_dataset/
    python evaluate_lol.py     # eval15 + all 500 pairs, results go into results_lol/

    python evaluate_lol.py --only-eval15     # quick run, about 2 minutes (eval15 is shipped with the project)
    python evaluate_lol.py --workers 4       # more CPU cores for the 485 pairs

Outputs in results_lol/:
    lol_eval15_summary.csv       mean PSNR, SSIM, LOE, brightness and time on the 15 test pairs
    lol_all500_summary.csv       the same means on all 500 pairs (when our485 is present)
    lol_per_image.csv            every method on every pair
    lol_wins.csv                 on how many pairs each method has the best PSNR / SSIM
    lol_ablation.csv             LIME -> + adaptive exposure -> + adaptive denoising
    lol_sensitivity_target.csv   PSNR and SSIM of our method for five brightness targets (eval15)
    fig_lol_<name>.jpg           visual comparison for three eval15 pairs
    summary_lol.md               all tables in one file
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from evaluate import grid, imread, imwrite, list_images, md_table, write_csv
from lowlight.methods import METHODS, enhance, lime_dn
from lowlight.metrics import loe, mean_brightness, psnr, ssim

DATA = "lol_dataset"
OUT = "results_lol"
INPUT = "Input (low-light)"
ABL_B = "B. + adaptive exposure"
FIGURES = ["1.png", "22.png", "547.png"]  # eval15 pairs shown in the comparison figures
TARGETS = (0.35, 0.40, 0.45, 0.50, 0.55)


def pair_paths(split):
    low_dir, gt_dir = os.path.join(DATA, split, "low"), os.path.join(DATA, split, "high")
    return [(split, n, os.path.join(low_dir, n), os.path.join(gt_dir, n))
            for n in list_images(low_dir) if os.path.exists(os.path.join(gt_dir, n))]


def run_pair(job):
    """All methods on one pair. Returns the metric rows and, for figure pairs, the images."""
    split, name, low_path, gt_path = job
    low, gt = imread(low_path), imread(gt_path)
    rows, outs = [], {}
    for m in [INPUT] + list(METHODS):
        out, sec = (low, 0.0) if m == INPUT else enhance(low, m)
        rows.append({"split": split, "image": name, "method": m, "psnr": psnr(gt, out), "ssim": ssim(gt, out),
                     "loe": loe(gt, out), "brightness": mean_brightness(out), "time": sec})
        outs[m] = out
    b = lime_dn(low, denoise_k=0.0)  # ablation variant B: adaptive exposure without denoising
    rows.append({"split": split, "image": name, "method": ABL_B, "psnr": psnr(gt, b), "ssim": ssim(gt, b),
                 "loe": loe(gt, b), "brightness": mean_brightness(b), "time": 0.0})
    keep = split == "eval15" and name in FIGURES
    return rows, (outs if keep else None), (gt if keep else None), mean_brightness(gt)


def mean_rows(rows, methods, keys):
    out = []
    for m in methods:
        sel = [r for r in rows if r["method"] == m]
        out.append({"method": m, **{k: round(float(np.mean([r[k] for r in sel])), 4) for k in keys}})
    return out


def wins(rows):
    """Number of pairs on which each method has the best PSNR / SSIM of the six methods."""
    names = sorted({(r["split"], r["image"]) for r in rows})
    count = {m: {"best_psnr": 0, "best_ssim": 0} for m in METHODS}
    table = {(r["split"], r["image"], r["method"]): r for r in rows}
    for s, n in names:
        for key in ("psnr", "ssim"):
            best = max(METHODS, key=lambda m: table[(s, n, m)][key])
            count[best]["best_" + key] += 1
    return [{"method": m, **count[m], "pairs": len(names)} for m in METHODS]


def sensitivity(jobs):
    out = []
    for target in TARGETS:
        p, s = [], []
        for _, _, low_path, gt_path in jobs:
            res, gt = lime_dn(imread(low_path), target=target), imread(gt_path)
            p.append(psnr(gt, res))
            s.append(ssim(gt, res))
        out.append({"target": target, "psnr": round(float(np.mean(p)), 3), "ssim": round(float(np.mean(s)), 4)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA, help="folder containing eval15/ and our485/")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--only-eval15", action="store_true", help="skip the 485 extra pairs")
    ap.add_argument("--workers", type=int, default=2, help="processes used for the our485 pairs")
    a = ap.parse_args()
    DATA, OUT = a.data, a.out
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    test_jobs = pair_paths("eval15")
    if not test_jobs:
        raise SystemExit(f"No LOL pairs found in {DATA}/eval15. Run:  python get_lol.py")
    extra_jobs = [] if a.only_eval15 else pair_paths("our485")
    print(f"LOL: {len(test_jobs)} pairs in eval15, {len(extra_jobs)} pairs in our485")

    # eval15 runs one image at a time, so its run times are comparable with results/
    rows, gt_brightness = [], []
    for job in test_jobs:
        r, outs, gt, gb = run_pair(job)
        rows += r
        gt_brightness.append(gb)
        if outs is not None:
            order = [INPUT] + list(METHODS)
            imwrite(f"{OUT}/fig_lol_{os.path.splitext(job[1])[0]}.jpg",
                    grid([outs[k] for k in order] + [gt], [k.replace(" (low-light)", "") for k in order] + ["GT"], 4))
        print("eval15", job[1])
    if extra_jobs:
        with Pool(a.workers) as pool:
            for i, (r, _, _, gb) in enumerate(pool.imap(run_pair, extra_jobs, chunksize=4), 1):
                rows += r
                gt_brightness.append(gb)
                if i % 25 == 0:
                    print(f"our485 {i}/{len(extra_jobs)}  ({time.time() - t0:.0f}s)", flush=True)

    six = [INPUT] + list(METHODS)
    test_rows = [r for r in rows if r["split"] == "eval15"]
    main_rows = [r for r in rows if r["method"] != ABL_B]
    write_csv(f"{OUT}/lol_per_image.csv", main_rows)
    parts = []

    s15 = mean_rows(test_rows, six, ["psnr", "ssim", "loe", "brightness", "time"])
    write_csv(f"{OUT}/lol_eval15_summary.csv", s15)
    parts.append((f"LOL eval15: the standard test split ({len(test_jobs)} real pairs)", s15))
    if extra_jobs:
        s500 = mean_rows(rows, six, ["psnr", "ssim", "loe", "brightness"])
        write_csv(f"{OUT}/lol_all500_summary.csv", s500)
        parts.append((f"LOL all pairs: eval15 + our485 ({len(test_jobs) + len(extra_jobs)} real pairs)", s500))

    w = wins(main_rows)
    write_csv(f"{OUT}/lol_wins.csv", w)
    parts.append((f"Number of pairs where each method is best (out of {w[0]['pairs']})", w))

    abl_names = {"LIME": "A. LIME (fixed gamma 0.8)", ABL_B: ABL_B, "Ours (LIME-AE-DN)": "C. + adaptive denoising (full)"}
    abl = mean_rows(rows, list(abl_names), ["psnr", "ssim"])
    for r in abl:
        r["method"] = abl_names[r["method"]]
    write_csv(f"{OUT}/lol_ablation.csv", abl)
    parts.append((f"Ablation on LOL ({len(test_jobs) + len(extra_jobs)} pairs)", abl))

    sens = sensitivity(test_jobs)
    write_csv(f"{OUT}/lol_sensitivity_target.csv", sens)
    parts.append(("Brightness-target sensitivity of our method (eval15)", sens))

    with open(f"{OUT}/summary_lol.md", "w") as fh:
        fh.write("# Results on the LOL dataset\n\n")
        fh.write(f"Mean brightness of the ground-truth photos: {np.mean(gt_brightness):.1f} (0-255).\n\n")
        for title, tab in parts:
            fh.write(f"## {title}\n\n" + md_table(tab) + "\n\n")
    print(open(f"{OUT}/summary_lol.md").read())
    print(f"done in {time.time() - t0:.0f}s - everything is in {OUT}/")
