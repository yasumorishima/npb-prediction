# Team forecasts of 2018–2025: result

Scored once on 2026-12-24 (cloud) after `PREREG.md` was merged (`50af369`); numbers from `result.json`. 2026 is not in it.

## Question 1: runs per OPS
| | mean absolute error, wins (96 team seasons) |
|---|---|
| S0, 1% more OPS = 1% more runs (until now) | 6.24 |
| S1, about 2% (fitted on the years before) | 5.97 |
| 71.5 wins for everybody | 6.65 |
| the season before | 8.02 |

S1 − S0 = -0.27 (95% -0.63 to +0.10): **indistinguishable**. By the registered rule S1 is adopted (mean not above 0, not worse), on the relation measured in the 132 team seasons and not on this test.

Reported, not decisions: S1 against 71.5 for everybody -0.67 (95% -1.61 to +0.26), against the season before -2.05 (95% -3.13 to -1.04); S1 − S0 with plain wins -0.19.

| | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | CL | PL |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 7.04 | 3.45 | 6.18 | 7.69 | 5.02 | 6.74 | 7.55 | 6.22 | 5.93 | 6.54 |
| S1 | 6.02 | 3.55 | 5.84 | 8.46 | 4.80 | 6.81 | 6.95 | 5.34 | 5.99 | 5.95 |
| const | 8.08 | 4.25 | 6.75 | 5.92 | 4.33 | 7.25 | 7.75 | 8.83 | 6.17 | 7.12 |
| prev | 11.00 | 8.50 | 4.92 | 10.19 | 5.25 | 7.42 | 9.92 | 7.00 | 7.88 | 8.17 |

In 2021 and 2022 both were further off than 71.5 wins for everybody; S1 was worse than S0 in 2019, 2021 and 2023, and about equal in the Central League as a whole.

## Question 2: width of the ranges (72 team seasons, 2020–2025)
| | inside 80% | inside 95% | mean 80% width | mean 95% width | interval score (lower = better) |
|---|---|---|---|---|---|
| S0, W0 | 25 | 48 | 9.9 | 15.15 | 50.7 |
| S0, W1 | 46 | 61 | 14.46 | 22.12 | 34.5 |
| S0, W2 | 54 | 67 | 18.14 | 27.74 | 31.5 |
| S1, W0 | 34 | 53 | 11.8 | 18.05 | 42.2 |
| S1, W1 | 50 | 66 | 15.82 | 24.19 | 31.2 |
| S1, W2 | 52 | 66 | 17.59 | 26.9 | 30.6 |

Of 72, 80% is 57.6 and 95% is 68.4. Adopted for S1: **W2**. It is still a little short of both at 52 and 66; teams of one league are not independent, so no more is read from it.

## In the code
`team_simulation.py`: `RUNS_EXP` = 2.02, `TEAM_NOISE_SD` = 5.7, passed by `main()` for the next forecast. `simulate()` without them is the frozen calculation (`repro_team_sim.py`: difference 0.0).

Data: baseball-data.com, npb.jp.
