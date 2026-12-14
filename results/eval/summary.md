# Evaluation summary

Integer (_hw) pipeline, clip 2, K = 8. 10 real images; each value is averaged over 5 noise seed(s) per image, then mean ± sample std across images.


## Real images, noise sigma = 8

| Measure | degraded | denoised | CLAHE | output |
|---|---|---|---|---|
| PSNR (dB) | 30.253 ± 0.123 | 36.838 ± 1.446 | 20.152 ± 1.369 | 20.098 ± 1.364 |
| SSIM | 0.559 ± 0.022 | 0.898 ± 0.030 | 0.751 ± 0.024 | 0.711 ± 0.025 |
| CNR (auto flat-pair boxes) | 16.350 ± 2.763 | 28.749 ± 7.884 | 20.042 ± 4.645 | 18.965 ± 4.194 |
| Global std | 66.831 ± 10.340 | 66.184 ± 10.506 | 70.647 ± 7.042 | 70.786 ± 6.998 |
| Entropy (bits) | 7.631 ± 0.135 | 7.546 ± 0.152 | 7.751 ± 0.091 | 7.788 ± 0.090 |

| Measure | change | mean | median | went up on |
|---|---|---|---|---|
| PSNR (dB) | degraded → denoised | +6.585 | +7.249 | 10/10 |
| PSNR (dB) | denoised → output | -16.741 | -17.991 | 0/10 |
| PSNR (dB) | degraded → output | -10.156 | -10.635 | 0/10 |
| SSIM | degraded → denoised | +0.339 | +0.344 | 10/10 |
| SSIM | denoised → output | -0.188 | -0.191 | 0/10 |
| SSIM | degraded → output | +0.152 | +0.148 | 10/10 |
| CNR (auto flat-pair boxes) | degraded → denoised | +12.399 | +12.240 | 10/10 |
| CNR (auto flat-pair boxes) | denoised → output | -9.784 | -8.452 | 1/10 |
| CNR (auto flat-pair boxes) | degraded → output | +2.615 | +1.689 | 7/10 |
| Global std | degraded → denoised | -0.647 | -0.593 | 0/10 |
| Global std | denoised → output | +4.602 | +5.416 | 9/10 |
| Global std | degraded → output | +3.956 | +4.662 | 9/10 |
| Entropy (bits) | degraded → denoised | -0.085 | -0.068 | 0/10 |
| Entropy (bits) | denoised → output | +0.242 | +0.240 | 10/10 |
| Entropy (bits) | degraded → output | +0.157 | +0.160 | 10/10 |

How to read this: PSNR/SSIM judge restoration and should rise from degraded to denoised, then fall (enhancement changes the image on purpose). Contrast claims rest on the std/entropy rows and on the per-stage CNR, read together (see the project report, Section 4.8).
