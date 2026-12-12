# RePLaR

**Regional Progression-Guided Latent Residual Learning for Longitudinal PET Forecasting**

RePLaR forecasts a three-dimensional follow-up brain PET scan from baseline PET, registered T1-weighted MRI, baseline clinical covariates and regional uptake, and a specified follow-up interval. The forecast is expressed in standardized uptake value ratio (SUVR).

## Method

1. Encode baseline PET and MRI on a shared spatial grid.
2. Predict a time-conditioned change in PET latent space relative to baseline.
3. Modulate the residual using baseline regional uptake, then calibrate it with the model's predicted regional changes.
4. Add the calibrated residual to the baseline representation and decode it to follow-up PET.

The training objective supervises both the follow-up image and regional change, including the direction and annualized magnitude of uptake changes.

## Study cohorts

| Cohort | PET target | Tracer | Participants | Longitudinal pairs |
| --- | --- | --- | ---: | ---: |
| [ADNI](https://adni.loni.usc.edu/) | Tau | [¹⁸F]AV-1451 | 377 | 835 |
| [AIBL](https://aibl.org.au/) | Amyloid | [¹¹C]PiB | 161 | 546 |
| [OASIS-3](https://sites.wustl.edu/oasisbrains/home/oasis-3/) | Amyloid | [¹⁸F]AV-45 | 89 | 101 |

Evaluation uses subject-level five-fold splits within each cohort. Each participant's visits and longitudinal pairs stay in one fold. The study includes 1,482 eligible pairs from 627 participants. The matched method comparison uses 1,456 pairs from 614 participants.

## Code and data

This repository contains the paper's v4 model, fold-specific training
launchers, and out-of-fold PET export and evaluation scripts.
The implementation retains the original `tautrajdiff` Python namespace.
The paper forecasts a deterministic latent residual conditioned on the baseline
visit and the requested time interval.

See the [reproduction guide](docs/reproducing.md) for the input schema,
training commands, checkpoint layout, and evaluation workflow.

Request access to imaging and clinical data through the corresponding cohort links above.
