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
