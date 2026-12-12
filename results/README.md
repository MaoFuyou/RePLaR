# RePLaR forecasting results

## Whole-volume benchmark

These tables reproduce Table 1 of the manuscript. All 13 methods use the same held-out pairs within each cohort. Metrics are computed inside the brain mask and averaged first within each participant and then across participants. PSNR and 3D SSIM use a fixed range of 5 SUVR.

Brackets give 95% confidence intervals from 10,000 participant-level bootstrap resamples. Higher PSNR and 3D SSIM and lower MAE indicate closer agreement with the observed follow-up scan.

[ADNI](#adni-tau) · [AIBL](#aibl-pib) · [OASIS-3](#oasis-3-av45) · [Regional tau PET](#regional-tau-pet) · [Benchmark CSV](benchmark.csv)

### ADNI tau

| Method | PSNR ↑ (dB) | 3D SSIM ↑ | MAE ↓ (SUVR) |
| --- | ---: | ---: | ---: |
| Conditional DDPM | 10.53 [10.5, 10.6] | 0.072 [0.071, 0.073] | 1.389 [1.377, 1.400] |
| Conditional LDM | 12.98 [12.9, 13.0] | 0.083 [0.081, 0.084] | 0.924 [0.920, 0.928] |
| Residual DDPM | 22.84 [22.6, 23.1] | 0.297 [0.286, 0.307] | 0.295 [0.287, 0.303] |
| Residual U-Net | 23.59 [23.4, 23.8] | 0.692 [0.684, 0.700] | 0.264 [0.256, 0.272] |
| PET synthesis GAN | 16.39 [16.3, 16.5] | 0.392 [0.387, 0.397] | 0.636 [0.625, 0.646] |
| Latent residual regression | 28.04 [27.8, 28.3] | 0.801 [0.793, 0.809] | 0.146 [0.141, 0.153] |
| BRLP | 19.45 [19.3, 19.6] | 0.214 [0.212, 0.216] | 0.436 [0.428, 0.444] |
| TADM-3D | 23.49 [23.2, 23.8] | 0.589 [0.577, 0.601] | 0.266 [0.257, 0.275] |
| PASTA | 22.23 [21.8, 22.6] | 0.519 [0.502, 0.535] | 0.348 [0.331, 0.366] |
| SiM2P | 18.33 [18.1, 18.6] | 0.655 [0.648, 0.662] | 0.597 [0.582, 0.613] |
| FICD | 9.43 [9.36, 9.50] | 0.063 [0.061, 0.064] | 1.586 [1.572, 1.599] |
| Population mean progression | 29.88 [29.6, 30.2] | 0.755 [0.745, 0.765] | 0.135 [0.128, 0.142] |
| **RePLaR** | 29.93 [29.6, 30.3] | 0.807 [0.799, 0.815] | 0.127 [0.120, 0.133] |

### AIBL PiB

| Method | PSNR ↑ (dB) | 3D SSIM ↑ | MAE ↓ (SUVR) |
| --- | ---: | ---: | ---: |
| Conditional DDPM | 10.61 [10.5, 10.8] | 0.047 [0.045, 0.049] | 1.319 [1.291, 1.345] |
| Conditional LDM | 12.04 [12.0, 12.1] | 0.065 [0.064, 0.066] | 1.028 [1.023, 1.033] |
| Residual DDPM | 17.06 [16.9, 17.2] | 0.099 [0.094, 0.103] | 0.568 [0.557, 0.580] |
| Residual U-Net | 20.90 [20.4, 21.3] | 0.599 [0.585, 0.612] | 0.364 [0.344, 0.386] |
| PET synthesis GAN | 18.88 [18.5, 19.2] | 0.461 [0.453, 0.470] | 0.470 [0.445, 0.495] |
| Latent residual regression | 27.33 [26.9, 27.7] | 0.745 [0.734, 0.756] | 0.177 [0.167, 0.190] |
| BRLP | 16.49 [16.3, 16.6] | 0.114 [0.112, 0.115] | 0.621 [0.610, 0.633] |
| TADM-3D | 17.49 [17.2, 17.8] | 0.361 [0.349, 0.372] | 0.579 [0.560, 0.599] |
| PASTA | 22.12 [21.7, 22.6] | 0.510 [0.498, 0.522] | 0.341 [0.323, 0.360] |
| SiM2P | 22.12 [21.4, 22.9] | 0.657 [0.644, 0.669] | 0.404 [0.365, 0.444] |
| FICD | 8.23 [8.10, 8.37] | 0.036 [0.035, 0.036] | 1.804 [1.772, 1.836] |
| Population mean progression | 27.24 [26.9, 27.6] | 0.665 [0.653, 0.675] | 0.180 [0.169, 0.193] |
| **RePLaR** | 28.34 [27.9, 28.8] | 0.749 [0.738, 0.760] | 0.161 [0.150, 0.174] |

### OASIS-3 AV45

| Method | PSNR ↑ (dB) | 3D SSIM ↑ | MAE ↓ (SUVR) |
| --- | ---: | ---: | ---: |
| Conditional DDPM | 9.99 [9.90, 10.08] | 0.044 [0.043, 0.045] | 1.421 [1.403, 1.439] |
| Conditional LDM | 13.01 [12.9, 13.1] | 0.091 [0.090, 0.092] | 0.912 [0.905, 0.920] |
| Residual DDPM | 15.45 [15.3, 15.6] | 0.074 [0.071, 0.078] | 0.682 [0.667, 0.698] |
| Residual U-Net | 25.32 [24.8, 25.9] | 0.810 [0.794, 0.824] | 0.207 [0.193, 0.220] |
| PET synthesis GAN | 25.24 [24.8, 25.7] | 0.802 [0.786, 0.817] | 0.206 [0.192, 0.220] |
| Latent residual regression | 30.67 [30.3, 31.1] | 0.897 [0.888, 0.905] | 0.117 [0.111, 0.123] |
| BRLP | 17.71 [17.6, 17.8] | 0.172 [0.169, 0.174] | 0.529 [0.523, 0.535] |
| TADM-3D | 23.07 [22.7, 23.4] | 0.761 [0.749, 0.772] | 0.310 [0.296, 0.324] |
| PASTA | 28.88 [28.5, 29.2] | 0.837 [0.828, 0.846] | 0.147 [0.141, 0.155] |
| SiM2P | 16.70 [16.5, 16.9] | 0.741 [0.732, 0.748] | 0.713 [0.698, 0.727] |
| FICD | 7.68 [7.56, 7.80] | 0.033 [0.032, 0.034] | 1.937 [1.906, 1.967] |
| Population mean progression | 32.36 [31.8, 33.0] | 0.909 [0.897, 0.920] | 0.099 [0.092, 0.107] |
| **RePLaR** | 32.44 [31.8, 33.1] | 0.911 [0.899, 0.922] | 0.099 [0.091, 0.115] |

## Regional tau PET

The plot summarizes Figure 4 of the manuscript. Spearman ρ measures the association between observed and predicted annualized changes in regional SUVR in ADNI. Horizontal bars show 95% confidence intervals.

![Regional tau change agreement with 95% intervals](../figures/regional-tau.png)

| Region | Spearman ρ | 95% CI |
| --- | ---: | ---: |
| Braak I–II | 0.241 | [0.078, 0.394] |
| Braak III–IV | 0.376 | [0.199, 0.540] |
| Braak V–VI | 0.295 | [0.112, 0.467] |

[Regional CSV](regional_tau.csv) · [Back to RePLaR](../README.md)
