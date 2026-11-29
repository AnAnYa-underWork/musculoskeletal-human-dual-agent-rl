# Stability evaluation

Selected checkpoint was tested deterministically at each supported command with two episodes, up to 500 steps. Every episode terminated from excessive pitch; none met the walking-success condition.

| Command (m/s) | Actual mean (m/s) | MAE (m/s) | RMSE (m/s) | Falls | Mean duration (s) | Walking successes |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | -0.189 | 0.389 | 0.521 | 2/2 | 0.595 | 0/2 |
| 0.3 | -0.198 | 0.498 | 0.607 | 2/2 | 0.635 | 0/2 |
| 0.5 | -0.188 | 0.688 | 0.769 | 2/2 | 0.590 | 0/2 |
| 0.7 | -0.196 | 0.896 | 0.961 | 2/2 | 0.625 | 0/2 |
| 0.8 | -0.197 | 0.997 | 1.058 | 2/2 | 0.625 | 0/2 |

Overall: 10/10 falls; mean duration 0.614s; mean MAE 0.694m/s. Videos and per-trial data are saved under `videos/` and `evaluation/`.
