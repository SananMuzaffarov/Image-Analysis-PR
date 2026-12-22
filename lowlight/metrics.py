"""Image-quality metrics used in the experiments.

Full-reference (needs a normal-light ground truth):  PSNR, SSIM
No-reference (works on real low-light photos):      LOE, entropy, mean brightness, colourfulness
"""
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(ref, img):
    return float(peak_signal_noise_ratio(ref, img, data_range=255))


def ssim(ref, img):
    return float(structural_similarity(ref, img, channel_axis=2, data_range=255))


def mean_brightness(img):
    """Mean of the Y (luma) channel in [0, 255]."""
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def entropy(img):
    """Shannon entropy (bits) of the grey-level histogram; higher = more detail used."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def colorfulness(img):
    """Hasler & Suesstrunk (2003) colourfulness metric."""
    b, g, r = [c.astype(np.float64) for c in cv2.split(img)]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def loe(original, enhanced, side=100):
    """Lightness-Order-Error (Wang et al. 2013, used in the LIME paper).

    Measures how much the relative brightness order of pixel pairs is changed
    by the enhancement (lower = more natural). Computed on a down-sampled copy
    (side x side) as is common practice.
    """
    def light(x):
        x = cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA)
        return x.max(axis=2).astype(np.int16).ravel()

    l1, l2 = light(original), light(enhanced)
    n = l1.size
    err = 0
    for i in range(0, n, 500):  # chunked to limit memory
        a = l1[i:i + 500, None] >= l1[None, :]
        b = l2[i:i + 500, None] >= l2[None, :]
        err += np.count_nonzero(a ^ b)
    return float(err / n)
