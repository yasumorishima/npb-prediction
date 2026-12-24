# Team forecasts of 2018–2025, made only from the years before: runs per OPS, and the width of the ranges

Written on 2026-12-24, merged before `backtest.py --score` is run. The forecasts themselves were already made once with `--resolution`, which compares no forecast with any result (for each target it uses only earlier seasons). An independent review before the run (Opus) found players of the same name put on the wrong team, names lost through variant characters and unpinned inputs; all fixed before the freeze.

## Why
The simulation turns a team's OPS into runs one to one (1% more OPS = 1% more runs). In 132 team seasons 2015–2025 it is about 2% (`research/team_2026/audit/runs_per_ops.py`), so weak line-ups are forecast too strong and strong ones too weak. The 2026 verdict also found the ranges too narrow. Both were noticed after the 2026 season.

## What was known before
The relation of 2.02 over 2015–2025; the 2026 results; the accuracy of the older Marcel forecasts on the site for 2018–2025 (another calculation). Not known: any result of this calculation for a past season. **2026 is not scored here and is not used to choose anything**, because both defects were found on it.

## Forecasts
For each season 2018–2025: Marcel (`marcel_hitter`, `marcel_pitcher`) from the three seasons before; players on the roster table of that season (one name on several rosters: the player's own last team, otherwise left out; 0 to 3 names a year), names in one spelling (NFKC), PA and IP scaled to the team totals; park factors of the year before; `team_simulation.simulate`, seed 42, 10,000 draws; forecast = median wins.
- **S0**: as the simulation is now (exponent 1).
- **S1**: runs ∝ (team OPS / average of the 12 teams)^b, b fitted on team seasons from 2015 to the year before the target.

Limits, the same for S0 and S1: the roster table is of the season, not of opening day (players who joined later are in it); players without a season in the three years before (first-year foreign players, rookies, farm players: 273 to 368 roster names a year) are left out and their playing time goes to the others; two players of one name are mixed, and a player traded in mid-season counts with one of his two rows; the average of all 12 teams is held, not that of each league, so one league can come out about a win above the other (more in S1); the real forecast uses the Bayes-corrected values, which cannot be made causally for past years. So this tests the step from players to wins, not the whole forecast.

## Result compared with
Wins with a tie as half a win, over 143 games: (W + D/2) / G × 143 (2020 had 120 games, 2021 had 102 ties). The difference with plain wins per 143 games is reported too (2021 sits low there because of its ties).

## Question 1 (primary, the only decision with an interval)
Mean absolute error, S1 − S0, 96 team seasons, 95% interval from 10,000 draws of the 16 league seasons (seed 20261224). Entirely below 0 = better, entirely above = worse, otherwise **indistinguishable**.
- Resolution: the two forecasts differ by 1.74 wins on average, so the half-width is about 0.4 wins at most if team seasons were independent; differences smaller than that will read as indistinguishable. The two leagues of a year share one slope and one average, so the interval may be somewhat too narrow.
- **Adopted for the next forecast**: S1 if the mean difference is 0 or below and the reading is not "worse"; otherwise S0 stays. An indistinguishable S1 is adopted on the relation measured in the 132 team seasons, not on this test, and is described so.
- Also reported, not decisions: S1 against 71.5 wins for everybody and against the season before; every year and both leagues.

## Question 2: the width of the ranges (2020–2025, 72 team seasons)
Range = median ± 1.2816 / 1.96 × √(sd of the draws² + added²). Added, always from the years before the target:
- **W0** nothing (as now); **W1** what runs scored and allowed leave open (Pythagorean residual); **W2** what the errors of the forecasts since 2018 leave open.

Adopted: the lowest mean interval score (mean of the 80% and 95% Winkler scores) for the centre adopted in question 1. A comparison without a test; the counts k80 and k95 of 72 are reported for all three and both centres. No word such as "calibrated" is used: teams of one league are not independent. The simulation adds the width as independent noise per team, which also changes the chances of first and last place; those are not tested here.

## After the run
`result.json` is written once; the script refuses a second run. The adopted exponent and added width, refitted on 2015–2025 (W2: on the forecast errors of 2018–2025, there are none before), go into `team_simulation.py` for the next forecast. The frozen 2026 forecast, its verdict and all committed forecasts stay as they are.

Data: baseball-data.com (player tables and standings; not redistributed), npb.jp (rosters).
