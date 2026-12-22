"""Step 1: make low-light test pairs from OUR normal (well-lit) photos.

    python make_dataset.py

reads   my_dataset/normal/      your well-lit photos (jpg/png/bmp, any size)
writes  my_dataset/pairs/gt/    the same photos, resized  (= ground truth)
        my_dataset/pairs/low/   darkened copies           (= low-light input)

Other folders:  python make_dataset.py --src data/kodak24_gt --dst data/kodak24_pairs

The darkening follows a simple camera model so the pairs look like real
under-exposed photos rather than just "dimmed" pictures:
  1. undo the sRGB curve            -> linear light
  2. multiply by an exposure k      -> k drawn from [0.04, 0.15]  (2.7-4.6 stops darker)
  3. add Poisson-Gaussian noise     -> shot noise + read noise, as in a real sensor
  4. re-apply the sRGB curve and quantise to 8 bits
"""
import argparse
import os

import cv2
import numpy as np


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def darken(img, k, rng, shot=0.0004, read=0.00001):
    lin = srgb_to_linear(img.astype(np.float64) / 255.0) * k
    noise_var = shot * lin + read
    lin = lin + rng.normal(0, 1, lin.shape) * np.sqrt(noise_var)
    return np.clip(linear_to_srgb(lin) * 255 + 0.5, 0, 255).astype(np.uint8)


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_png(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="my_dataset/normal", help="folder of well-lit photos")
    ap.add_argument("--dst", default="my_dataset/pairs", help="output folder (gt/ and low/ are made inside)")
    ap.add_argument("--max-side", type=int, default=1000, help="resize big phone photos to this size")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        os.makedirs(args.src)
        print(f"Created '{args.src}'. Put your well-lit photos in it and run this again.")
        return
    names = sorted(f for f in os.listdir(args.src) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    if not names:
        print(f"No photos in '{args.src}'.")
        return
    os.makedirs(os.path.join(args.dst, "gt"), exist_ok=True)
    os.makedirs(os.path.join(args.dst, "low"), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for name in names:
        img = read_image(os.path.join(args.src, name))
        if img is None:
            print("skipped (cannot read):", name)
            continue
        h, w = img.shape[:2]
        s = min(1.0, args.max_side / max(h, w))
        if s < 1.0:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        k = rng.uniform(0.04, 0.15)
        low = darken(img, k, rng)
        stem = os.path.splitext(name)[0] + ".png"
        write_png(os.path.join(args.dst, "gt", stem), img)
        write_png(os.path.join(args.dst, "low", stem), low)
        print(f"{name}: exposure x{k:.3f}, mean brightness {img.mean():.1f} -> {low.mean():.1f}")
    print(f"\nPairs saved in '{args.dst}/gt' and '{args.dst}/low'. Next: python evaluate.py")


if __name__ == "__main__":
    main()
