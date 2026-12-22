"""Downloading the full LOL dataset (Wei et al., "Deep Retinex Decomposition for Low-Light
Enhancement", BMVC 2018) into lol_dataset/.

    python get_lol.py

The project already ships lol_dataset/eval15 (the 15 standard test pairs). This script adds
lol_dataset/our485 (485 more pairs, about 350 MB download), so that evaluate_lol.py can test
on all 500 pairs.
"""
import os
import shutil
import urllib.request
import zipfile

URL = "https://github.com/soumik12345/enhance-me/releases/download/v0.1/lol_dataset.zip"
ZIP = "lol_dataset.zip"

if __name__ == "__main__":
    if os.path.isdir("lol_dataset/our485/low") and len(os.listdir("lol_dataset/our485/low")) >= 485:
        raise SystemExit("lol_dataset/our485 is already here. Run:  python evaluate_lol.py")
    print("downloading", URL)
    with urllib.request.urlopen(URL) as src, open(ZIP, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(".")  # the archive contains the folder lol_dataset/
    os.remove(ZIP)
    for split in ("eval15", "our485"):
        print(split, len(os.listdir(f"lol_dataset/{split}/low")), "pairs")
    print("done. Run:  python evaluate_lol.py")
