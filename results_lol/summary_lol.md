# Results on the LOL dataset

Mean brightness of the ground-truth photos: 116.9 (0-255).

## LOL eval15: the standard test split (15 real pairs)

| method | psnr | ssim | loe | brightness | time |
|---|---|---|---|---|---|
| Input (low-light) | 7.7733 | 0.1914 | 611.6283 | 15.2447 | 0.0 |
| Gamma (adaptive) | 16.5815 | 0.6387 | 590.2665 | 109.7112 | 0.0264 |
| Histogram Eq. | 14.2356 | 0.4252 | 924.3381 | 130.7932 | 0.0014 |
| CLAHE | 9.6548 | 0.4002 | 1371.8356 | 34.8936 | 0.0059 |
| MSRCR | 13.3546 | 0.476 | 1408.337 | 163.8232 | 0.5832 |
| LIME | 16.6751 | 0.4493 | 848.7996 | 115.6956 | 1.1225 |
| Ours (LIME-AE-DN) | 16.1291 | 0.7211 | 823.5038 | 103.3854 | 1.9018 |

## LOL all pairs: eval15 + our485 (500 real pairs)

| method | psnr | ssim | loe | brightness |
|---|---|---|---|---|
| Input (low-light) | 7.7433 | 0.1779 | 527.3874 | 15.4736 |
| Gamma (adaptive) | 17.2743 | 0.6215 | 483.7558 | 109.5827 |
| Histogram Eq. | 15.0823 | 0.4438 | 650.0656 | 130.8156 |
| CLAHE | 9.5665 | 0.3956 | 1128.365 | 34.0622 |
| MSRCR | 13.5921 | 0.4411 | 1291.4428 | 159.8446 |
| LIME | 15.8606 | 0.42 | 803.124 | 113.0827 |
| Ours (LIME-AE-DN) | 16.8427 | 0.7278 | 759.6086 | 104.0538 |

## Number of pairs where each method is best (out of 500)

| method | best_psnr | best_ssim | pairs |
|---|---|---|---|
| Gamma (adaptive) | 180 | 19 | 500 |
| Histogram Eq. | 72 | 2 | 500 |
| CLAHE | 14 | 8 | 500 |
| MSRCR | 59 | 1 | 500 |
| LIME | 65 | 0 | 500 |
| Ours (LIME-AE-DN) | 110 | 470 | 500 |

## Ablation on LOL (500 pairs)

| method | psnr | ssim |
|---|---|---|
| A. LIME (fixed gamma 0.8) | 15.8606 | 0.42 |
| B. + adaptive exposure | 16.0704 | 0.4473 |
| C. + adaptive denoising (full) | 16.8427 | 0.7278 |

## Brightness-target sensitivity of our method (eval15)

| target | psnr | ssim |
|---|---|---|
| 0.35 | 15.888 | 0.7128 |
| 0.4 | 16.129 | 0.7211 |
| 0.45 | 16.02 | 0.7178 |
| 0.5 | 15.736 | 0.7059 |
| 0.55 | 15.121 | 0.693 |

