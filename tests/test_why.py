"""research/team_2026/why.py: the explanation of the forecast adds up, and the next forecast counts foreign first-years inside the team total."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import team_simulation as T  # noqa: E402

WHY = json.loads((ROOT / "research/team_2026/why_2026.json").read_text(encoding="utf-8"))
SIM = pd.read_csv(ROOT / "data/projections/team_sim_2026.csv", encoding="utf-8-sig").set_index("team")
ST = pd.read_csv(ROOT / "research/team_2026/standings_2026.csv").set_index("team")


def test_the_parts_add_up():
    for t, w in WHY["teams"].items():
        assert w["frozen"]["med"] == SIM.median_wins[t] and w["real"]["W"] == ST.W[t]
        for k in ("frozen", "fixed"):
            assert abs(WHY["avg"] + w[k]["bat"] + w[k]["pit"] - w[k]["med"]) < 0.5, (t, k)
        r = w["real"]
        assert abs(WHY["avg_real"] + r["bat"] + r["pit"] + r["rest"] - r["W"]) < 0.01, t
    for k in ("frozen", "fixed"):
        assert abs(sum(w[k]["p1"] for w in WHY["teams"].values()) - 2) < 0.02


def test_runs_scored_are_runs_allowed():
    q = [w["real"] for w in WHY["teams"].values()]
    assert sum(r["RS"] for r in q) == sum(r["RA"] for r in q)


def test_foreign_first_years_count_inside_the_team_total():
    h = pd.DataFrame({"team": ["A", "A", "B"], "PA": [300.0, 500.0, 600.0]})
    p = pd.DataFrame({"team": ["A", "B", "B"], "IP": [100.0, 90.0, 30.0]})
    fh = pd.DataFrame({"team": ["A", "A"], "bayes_OPS": [0.700, 0.600]})
    fp = pd.DataFrame({"team": ["B", "B"], "bayes_ERA": [3.5, 4.5]})
    pa = T.normalize_pa(h.copy(), fh).groupby("team").PA.sum()
    ip = T.normalize_ip(p.copy(), fp).groupby("team").IP.sum()
    assert abs(pa["A"] + 400 - T.NPB_TARGET_PA) < 1e-6 and abs(pa["B"] - T.NPB_TARGET_PA) < 1e-6
    assert abs(ip["B"] + 120 - T.NPB_TARGET_IP) < 1e-6 and abs(ip["A"] - T.NPB_TARGET_IP) < 1e-6


def test_runs_follow_ops_and_the_added_width():
    """The next forecast: a team 2% above the average in OPS scores about 4% more; the width is added without moving the middle; the defaults stay the frozen calculation."""
    teams = [t for q in T.LEAGUES.values() for t in q]
    h = pd.DataFrame({"team": teams, "PA": 5300.0, "bayes_OPS": [0.714] + [0.700] * 11, "marcel_OPS": 0.7})
    p = pd.DataFrame({"team": teams, "IP": 1287.0, "bayes_ERA": 3.5, "marcel_ERA": 3.5})
    run = lambda **k: pd.DataFrame(T.simulate(h, p, pd.DataFrame(), pd.DataFrame(), n_sim=20000, **k))
    old, new, wide = run(), run(runs_exp=2.0), run(runs_exp=2.0, noise_sd=5.0)
    up = [d[teams[0]].median() - d[teams[1:]].median().mean() for d in (old, new, wide)]
    assert 1.7 < up[1] / up[0] < 2.3 and abs(up[2] - up[1]) < 0.6
    assert abs((wide.var() - new.var()).mean() - 25) < 3


def test_the_next_forecast_uses_the_registered_result():
    q = json.loads((ROOT / "research/team_backtest/result.json").read_text())
    assert (T.RUNS_EXP, T.TEAM_NOISE_SD) == (q["next"]["runs_exp"], q["next"]["noise_sd"])
    assert "runs_exp=RUNS_EXP, noise_sd=TEAM_NOISE_SD" in (ROOT / "team_simulation.py").read_text(encoding="utf-8")
