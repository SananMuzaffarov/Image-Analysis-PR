"""
Low-light image enhancement algorithms.

All functions take an 8-bit BGR image (as returned by cv2.imread) and return
an 8-bit BGR image of the same size.

Implemented methods
-------------------
1. gamma_correction   - adaptive global gamma curve (baseline)
2. histogram_eq       - global histogram equalisation on the luminance channel
3. clahe              - contrast-limited adaptive histogram equalisation (Zuiderveld, 1994)
4. msrcr              - multi-scale Retinex with colour restoration (Jobson et al., TIP 1997)
5. lime               - LIME illumination-map estimation (Guo et al., TIP 2017)
6. lime_dn            - our full pipeline: LIME + adaptive exposure + adaptive denoising
"""
import time

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def to_float(img):
    return img.astype(np.float32) / 255.0


def to_uint8(img):
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# 1. adaptive gamma correction
# ----------------------------------------------------------------------------
def gamma_correction(img, gamma=None):
    """Global power-law curve out = in ** gamma.

    If gamma is None it is chosen automatically so that the mean brightness
    of the V channel is mapped to 0.5:  gamma = log(0.5) / log(mean).
    The same curve is applied to all three channels, so hue is kept.
    """
    f = to_float(img)
    if gamma is None:
        v = f.max(axis=2)
        mean = float(np.clip(v.mean(), 1e-3, 0.99))
        gamma = np.log(0.5) / np.log(mean)
        gamma = float(np.clip(gamma, 0.15, 1.0))
    return to_uint8(np.power(f, gamma))


# ----------------------------------------------------------------------------
# 2. histogram equalisation (luminance only)
# ----------------------------------------------------------------------------
def histogram_eq(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


# ----------------------------------------------------------------------------
# 3. CLAHE on the L channel of CIELAB
# ----------------------------------------------------------------------------
def clahe(img, clip_limit=3.0, tile=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ----------------------------------------------------------------------------
# 4. MSRCR
# ----------------------------------------------------------------------------
def _simplest_color_balance(img, low=0.01, high=0.99):
    out = np.empty_like(img, dtype=np.float32)
    for c in range(img.shape[2]):
        lo, hi = np.quantile(img[..., c], [low, high])
        out[..., c] = np.clip((img[..., c] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def msrcr(img, sigmas=(15, 80, 250), alpha=125.0, beta=46.0, low_clip=0.01, high_clip=0.99):
    """Multi-scale Retinex with colour restoration (Jobson, Rahman & Woodell 1997)."""
    f = img.astype(np.float32) + 1.0
    log_f = np.log(f)
    retinex = np.zeros_like(f)
    for s in sigmas:
        blur = cv2.GaussianBlur(f, (0, 0), s)
        retinex += log_f - np.log(blur)
    retinex /= len(sigmas)
    # colour restoration function
    crf = beta * (np.log(alpha * f) - np.log(f.sum(axis=2, keepdims=True)))
    out = retinex * crf
    out = _simplest_color_balance(out, low_clip, high_clip)
    return to_uint8(out)


# ----------------------------------------------------------------------------
# 5. LIME (Guo, Li & Ling, IEEE TIP 2017)
# ----------------------------------------------------------------------------
def _forward_diff_matrices(h, w):
    """Sparse forward-difference operators Dx, Dy for an h*w image (row-major)."""
    n = h * w
    idx = np.arange(n).reshape(h, w)
    # horizontal: (x+1) - x, zero on the last column
    r = idx[:, :-1].ravel()
    c1 = idx[:, 1:].ravel()
    dx = sparse.csr_matrix(
        (np.r_[np.ones(r.size), -np.ones(r.size)], (np.r_[r, r], np.r_[c1, r])), shape=(n, n))
    r = idx[:-1, :].ravel()
    c1 = idx[1:, :].ravel()
    dy = sparse.csr_matrix(
        (np.r_[np.ones(r.size), -np.ones(r.size)], (np.r_[r, r], np.r_[c1, r])), shape=(n, n))
    return dx, dy


def refine_illumination(t_hat, alpha=0.15, sigma=2.0, eps=1e-3):
    """Structure-aware refinement of the initial illumination map.

    Solves the 'sped-up' LIME problem
        (I + alpha * sum_d Dd^T diag(W~d) Dd) t = t_hat
    where W~d = Wd / (|grad_d t_hat| + eps) and Wd follows LIME's weighting
    strategy III:  Wd = 1 / (|G_sigma * grad_d t_hat| + eps).
    """
    h, w = t_hat.shape
    gx = np.zeros_like(t_hat)
    gy = np.zeros_like(t_hat)
    gx[:, :-1] = t_hat[:, 1:] - t_hat[:, :-1]
    gy[:-1, :] = t_hat[1:, :] - t_hat[:-1, :]
    wx = 1.0 / (np.abs(cv2.GaussianBlur(gx, (0, 0), sigma)) + eps)
    wy = 1.0 / (np.abs(cv2.GaussianBlur(gy, (0, 0), sigma)) + eps)
    wx = wx / (np.abs(gx) + eps)
    wy = wy / (np.abs(gy) + eps)

    dx, dy = _forward_diff_matrices(h, w)
    lap = dx.T @ sparse.diags(wx.ravel()) @ dx + dy.T @ sparse.diags(wy.ravel()) @ dy
    a = sparse.identity(h * w, format="csc") + alpha * lap.tocsc()
    t = spsolve(a, t_hat.ravel().astype(np.float64))
    return np.clip(t.reshape(h, w), 0, 1).astype(np.float32)


def estimate_illumination(img, alpha=0.15, sigma=2.0, work_side=480):
    """Initial map = max(R,G,B); refined on a down-scaled copy for speed,
    then up-sampled and edge-aligned with a guided filter."""
    f = to_float(img)
    t_hat = f.max(axis=2)
    h, w = t_hat.shape
    scale = min(1.0, work_side / max(h, w))
    if scale < 1.0:
        small = cv2.resize(t_hat, (max(2, int(w * scale)), max(2, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
        t_small = refine_illumination(small, alpha, sigma)
        t = cv2.resize(t_small, (w, h), interpolation=cv2.INTER_LINEAR)
        t = _guided_filter(t_hat, t, radius=8, eps=1e-3)
    else:
        t = refine_illumination(t_hat, alpha, sigma)
    return np.clip(t, 0, 1)


def _guided_filter(guide, src, radius=8, eps=1e-3):
    """He et al. guided filter (grey guide)."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k)
    m_i, m_p = mean(guide), mean(src)
    cov = mean(guide * src) - m_i * m_p
    var = mean(guide * guide) - m_i * m_i
    a = cov / (var + eps)
    b = m_p - a * m_i
    return mean(a) * guide + mean(b)


def lime(img, alpha=0.15, gamma=0.8, sigma=2.0, denoise=False, denoise_strength=7,
         return_maps=False):
    """LIME enhancement:  R = I / T^gamma  (same T for every channel -> hue kept).

    If denoise=True the result is denoised and re-composed as in the LIME paper:
        R_final = R * T + R_denoised * (1 - T)
    so dark (noisy, strongly amplified) regions use the denoised version while
    bright regions keep their detail.
    """
    f = to_float(img)
    t = estimate_illumination(img, alpha, sigma)
    t_g = np.power(np.clip(t, 0.02, 1.0), gamma)
    r = np.clip(f / t_g[..., None], 0, 1)
    out = to_uint8(r)
    if denoise:
        den = cv2.fastNlMeansDenoisingColored(out, None, float(denoise_strength),
                                              float(denoise_strength), 7, 21)
        tt = t_g[..., None]
        out = to_uint8(to_float(out) * tt + to_float(den) * (1 - tt))
    if return_maps:
        return out, t
    return out


def estimate_noise_sigma(img):
    """Fast noise standard-deviation estimate (Immerkaer, CVIU 1996), in 0-255 units."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    h, w = g.shape
    s = np.abs(cv2.filter2D(g, -1, m))[1:-1, 1:-1].sum()
    return float(s * np.sqrt(np.pi / 2) / (6 * (w - 2) * (h - 2)))


def auto_exposure_gamma(f, t, target=0.40, iters=14):
    """Find the illumination exponent gamma so that the mean of I / T^gamma
    equals `target` (0.40 by default, chosen on a validation subset). Bisection works
    because the output brightness increases monotonically with gamma."""
    t = np.clip(t, 0.02, 1.0)
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.clip(f / np.power(t, mid)[..., None], 0, 1).mean() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def lime_dn(img, alpha=0.15, target=0.40, denoise_k=1.2, return_info=False):
    """Our full pipeline.

    1. Illumination map T from LIME's structure-aware refinement.
    2. Adaptive exposure: gamma chosen per image so the output reaches a
       middle-grey mean brightness (fixes LIME's fixed gamma that over- or
       under-enhances depending on how dark the input is).
    3. Colour-preserving gain: every channel is divided by the same T^gamma,
       so the R:G:B ratios (hue and saturation) of each pixel are kept.
    4. Adaptive denoising: noise sigma of the brightened image is estimated
       and Non-Local-Means strength set to denoise_k * sigma; the denoised and
       original results are blended with T^gamma so dark, strongly amplified
       areas are cleaned while bright areas keep their fine detail.
    """
    f = to_float(img)
    t = estimate_illumination(img, alpha)
    gamma = auto_exposure_gamma(f, t, target)
    tg = np.power(np.clip(t, 0.02, 1.0), gamma)
    out = to_uint8(np.clip(f / tg[..., None], 0, 1))
    sigma = estimate_noise_sigma(out)
    h = float(denoise_k * sigma)
    if h > 1.0:
        den = cv2.fastNlMeansDenoisingColored(out, None, h, h, 7, 21)
        w = tg[..., None]
        out = to_uint8(to_float(out) * w + to_float(den) * (1 - w))
    if return_info:
        return out, {"illumination": t, "gamma": gamma, "noise_sigma": sigma, "nlm_h": h}
    return out


# ----------------------------------------------------------------------------
# registry used by the GUI and the evaluation script
# ----------------------------------------------------------------------------
METHODS = {
    "Gamma (adaptive)": gamma_correction,
    "Histogram Eq.": histogram_eq,
    "CLAHE": clahe,
    "MSRCR": msrcr,
    "LIME": lime,
    "Ours (LIME-AE-DN)": lime_dn,
}


def enhance(img, method, **params):
    """Run a method by name; returns (result, seconds)."""
    fn = METHODS[method]
    t0 = time.perf_counter()
    out = fn(img, **params)
    return out, time.perf_counter() - t0
