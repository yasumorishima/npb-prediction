"""Players the frozen 2026 team simulation never saw (found 2026-12-24, after the verdict).

`bayes_projection._filter_roster` of commit f32c36a compared names with the roster on one side only
(the roster had 﨑/髙/… already written as 崎/高/…), so rostered players whose names carry such a character
fell out of bayes_{hitters,pitchers}_2026.csv, the input of team_simulation. This prints who they are and
how the *forecast* moves when they are added with their published Marcel value. It reads no 2026 result,
writes nothing, and the verdict in data/backtest/2026_team_result.md stays as it is.
    python research/team_2026/audit/dropped_players.py"""
import os, sys
os.environ["NPB_DATA_END_YEAR"] = "2025"
sys.path.insert(0, ".")
import pandas as pd
import roster_current as R
import team_simulation as T

ROSTER = R.get_all_roster_names()


def dropped(kind):
    have = set(pd.read_csv(f"data/projections/bayes_{kind}_2026.csv", encoding="utf-8-sig").player.map(R._fuzzy))
    m = pd.read_csv(f"data/projections/marcel_{kind}_2026.csv", encoding="utf-8-sig")
    m = m[[R._fuzzy(p) in ROSTER and R._fuzzy(p) not in have for p in m.player]].copy()
    m["team"] = [R.get_team_for_player(p) for p in m.player]
    return m


def run(h, p, inside=False):
    """inside: the foreign first-years count inside the team total of PA / IP (the frozen forecast added them on top)."""
    fh, fp = T.load_foreign_hitters(), T.load_foreign_pitchers()
    res = T.compute_probabilities(T.simulate(T.normalize_pa(h, fh if inside else None), T.normalize_ip(p, fp if inside else None), fh, fp, park_factors=T.load_park_factors()))
    return pd.DataFrame(res).T[["median_wins", "p_pennant", "p_last"]].astype(float)


if __name__ == "__main__":
    dh, dp = dropped("hitters"), dropped("pitchers")
    for name, d, n in (("hitters", dh, "PA"), ("pitchers", dp, "IP")):
        d = d.sort_values(n, ascending=False)
        print(name, len(d), " ".join(f"{p}({t} {v:.0f})" for p, t, v in zip(d.player.str.replace("\u3000", ""), d.team, d[n])))
    h, p = T.load_bayes_hitters(), T.load_bayes_pitchers()
    a = run(h, p)
    b = run(pd.concat([h, dh.rename(columns={"OPS": "marcel_OPS"})]), pd.concat([p, dp.rename(columns={"ERA": "marcel_ERA"})]))
    out = a.join(b, rsuffix="_with"); out["d_wins"] = b.median_wins - a.median_wins
    print(out.round(3).to_string())
    print("largest move", out.d_wins.abs().max().round(1), "mean move", out.d_wins.abs().mean().round(2))
