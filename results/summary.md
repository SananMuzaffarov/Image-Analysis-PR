## Paired (synthetic low-light, with ground truth)

| method | psnr | ssim | loe | time |
|---|---|---|---|---|
| Input (low-light) | 8.6484 | 0.3805 | 146.7198 | 0.0 |
| Gamma (adaptive) | 16.1479 | 0.5931 | 194.6234 | 0.1105 |
| Histogram Eq. | 17.6795 | 0.54 | 638.1647 | 0.0051 |
| CLAHE | 12.8709 | 0.5516 | 1603.3458 | 0.0082 |
| MSRCR | 10.5092 | 0.5253 | 1612.5249 | 4.9813 |
| LIME | 16.6494 | 0.4658 | 908.0755 | 2.5286 |
| Ours (LIME-AE-DN) | 17.1023 | 0.6866 | 604.8834 | 4.3221 |

## Ablation

| method | psnr | ssim |
|---|---|---|
| A. LIME (fixed gamma 0.8) | 16.6494 | 0.4658 |
| B. + adaptive exposure | 16.3312 | 0.5427 |
| C. + adaptive denoising (full) | 17.1023 | 0.6866 |

## Exposure-target sensitivity

| target | psnr |
|---|---|
| 0.35 | 15.473 |
| 0.4 | 17.102 |
| 0.45 | 18.431 |
| 0.5 | 18.693 |
| 0.55 | 17.846 |

## Real dark photos (no reference)

| method | loe | entropy | brightness | colorfulness | time |
|---|---|---|---|---|---|
| Input | 0.0 | 6.3559 | 43.148 | 28.9705 | 0.0 |
| Gamma (adaptive) | 115.234 | 6.8774 | 106.3827 | 29.0545 | 0.0868 |
| Histogram Eq. | 459.8809 | 6.0913 | 130.4878 | 25.5469 | 0.0037 |
| CLAHE | 910.5603 | 6.9113 | 65.3756 | 29.2381 | 0.0057 |
| MSRCR | 1662.2027 | 7.4507 | 132.3756 | 28.19 | 2.4656 |
| LIME | 971.2246 | 7.4646 | 129.7609 | 62.0154 | 2.6445 |
| Ours (LIME-AE-DN) | 673.9914 | 7.4942 | 104.548 | 55.5039 | 3.6732 |

