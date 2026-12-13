# RePLaR

**Regional Progression-Guided Latent Residual Learning for Longitudinal PET Forecasting**

RePLaR predicts a 3D brain PET scan at a specified follow-up interval. It uses baseline PET, registered T1-weighted MRI, clinical variables and regional tracer uptake. The output is a map of standardized uptake value ratios (SUVR).

[Reproduction guide](docs/reproducing.md) · [Benchmark results](results/README.md) · [Model code](RePLaR/)

## Method

![RePLaR flowchart from baseline multimodal encoding to follow-up PET synthesis](figures/architecture.png)

- **(a) Baseline multimodal encoding.** Encode baseline PET, T1-weighted MRI, clinical variables and the requested interval. Extract baseline regional mean SUVR from PET.
- **(b) Time-conditioned residual prediction.** Scale the predicted latent change by the follow-up interval and modulate it using baseline regional uptake.
- **(c) Regional change and gating.** Estimate regional SUVR changes and combine them with baseline uptake and annualized rates to predict a gate, scale and shift.
- **(d) Gated calibration and follow-up PET synthesis.** Apply the gated correction, add the rescaled residual to the baseline PET latent and decode the follow-up scan.

The training objective supervises both the follow-up image and regional change, including the direction and annualized magnitude of uptake changes.

## Study cohorts

| Cohort | PET target | Tracer | Participants | Longitudinal pairs |
| --- | --- | --- | ---: | ---: |
| [ADNI](https://adni.loni.usc.edu/) | Tau | [¹⁸F]AV-1451 | 377 | 835 |
| [AIBL](https://aibl.org.au/) | Amyloid | [¹¹C]PiB | 161 | 546 |
| [OASIS-3](https://sites.wustl.edu/oasisbrains/home/oasis-3/) | Amyloid | [¹⁸F]AV-45 | 89 | 101 |

The three cohorts comprise 1,482 eligible longitudinal pairs from 627 participants. Five-fold cross-validation is performed separately within each cohort. All visits and pairs from a participant stay in the same fold.

## Results

RePLaR achieved the highest PSNR and 3D SSIM among 13 methods in all three cohorts. On AIBL, PSNR reached **28.34 dB**, 1.01 dB above the next highest result (latent residual regression, 27.33 dB).

| Cohort | PSNR ↑ (dB) | 3D SSIM ↑ | MAE ↓ (SUVR) |
| --- | ---: | ---: | ---: |
| ADNI tau | 29.93 | 0.807 | 0.127 |
| AIBL PiB | 28.34 | 0.749 | 0.161 |
| OASIS-3 AV45 | 32.44 | 0.911 | 0.099 |

[All 13 methods and 95% confidence intervals](results/README.md) · [Benchmark CSV](results/benchmark.csv)

### Regional tau PET change

In ADNI, predicted and observed annualized changes in SUVR were positively correlated in all three Braak regions. The strongest association was in Braak III–IV (Spearman ρ = 0.376, 95% CI 0.199–0.540).

![Spearman correlations and 95% confidence intervals for annualized regional tau PET change in ADNI](figures/regional-tau.png)

[Regional estimates](results/README.md#regional-tau-pet) · [Regional CSV](results/regional_tau.csv)

## Code and data

The [RePLaR package](RePLaR/) implements the v4 model with deterministic latent residual prediction. The [scripts](scripts/) cover fold-specific training, out-of-fold PET export and evaluation. See the [reproduction guide](docs/reproducing.md) for the input schema, training commands and checkpoint layout.

Request access to imaging and clinical data through the corresponding cohort links above.
