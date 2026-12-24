"""The static site's data (site_build/build.py) equals what the Streamlit app shows.

The build imports streamlit_app with NPB_APP_BASE_URL = this checkout, so both
read the same files; these tests compare the exported JSON with the app's own
frames, the published forecast files and the registered scoring. The lists that
the page builds itself (order, places) are checked in test_site_front.py.
Offline: nothing is fetched.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
import pandas as pd  # noqa: E402

from site_build import build as B  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return B.load_app()


@pytest.fixture(scope="module")
def out(app):
    return B.build(app)


@pytest.fixture(scope="module")
def frames(app):
    data = app.load_all()
    mh = app._ensure_hitter_saber(data["marcel_hitters"], data).reset_index(drop=True)
    mp = app._ensure_pitcher_saber(data["marcel_pitchers"]).reset_index(drop=True)
    return data, mh, mp


def test_season_is_the_apps(app, out):
    import config
    years = config.displayed_years(lambda n: (ROOT / "data" / "projections" / n).exists())
    assert out["year"] == years[1] == app.TARGET_YEAR


def test_players_are_the_apps_rows(app, out, frames):
    _, mh, mp = frames
    assert len(out["h"]) == len(mh) > 100 and len(out["p"]) == len(mp) > 100
    for recs, df, cols, stat in ((out["h"], mh, B.HITTER_COLS, "OPS"), (out["p"], mp, B.PITCHER_COLS, "ERA")):
        with_ci = 0
        for rec, (_, row) in zip(recs, df.iterrows()):
            assert (rec["p"], rec["team"], rec["dy"], rec["fz"]) == (row["player"], row["team"], int(row["data_years"]), app._fuzzy(row["player"]))
            assert set(rec["v"]) - {"main"} == {c for c in cols if pd.notna(row[c])}
            for c in set(rec["v"]) - {"main"}:
                n, text = rec["v"][c]
                assert n == row[c] and float(text) == float(f"{row[c]:{cols[c]}}") and not text.startswith("0." if cols[c] == ".3f" else "x")
            b = row[f"bayes_{stat}"]
            assert rec["v"]["main"][0] == (b if pd.notna(b) else row[stat])
            if rec["ci"]:
                with_ci += 1
                assert rec["ci"] == [row[f"bayes_{stat}_{k}"] for k in ("lo95", "lo80", "hi80", "hi95")]
                assert rec["ci"] == sorted(rec["ci"])
        assert with_ci == int(df[f"bayes_{stat}_lo80"].notna().sum()) > 100


def test_team_forecast_is_the_published_file(out):
    df = pd.read_csv(ROOT / f"data/projections/team_sim_{out['year']}.csv").set_index("team")
    assert len(out["forecast"]) == 12
    for t in out["forecast"]:
        r = df.loc[t["team"]]
        assert [t["lg"], t["med"], *t["r80"], *t["r95"], t["p1"], t["p3"], t["p6"]] == \
            [r[c] for c in ("league", "median_wins", "wins_80ci_lo", "wins_80ci_hi", "wins_95ci_lo", "wins_95ci_hi", "p_pennant", "p_cs", "p_last")]


def test_result_is_the_registered_scoring():
    r = B.season_result(2026)
    st = pd.read_csv(ROOT / "research/team_2026/standings_2026.csv").set_index("team")
    f = pd.read_csv(ROOT / "data/projections/team_sim_2026.csv").set_index("team")
    assert len(r["teams"]) == 12
    for t in r["teams"]:
        assert [t["rank"], t["W"], t["L"], t["T"]] == st.loc[t["team"], ["rank", "W", "L", "T"]].tolist()
        assert t["med"] == f.loc[t["team"], "median_wins"] and t["r80"] == f.loc[t["team"], ["wins_80ci_lo", "wins_80ci_hi"]].tolist()
    # recomputed here, not read
    assert r["mae"]["model"] == pytest.approx(sum(abs(t["W"] - t["med"]) for t in r["teams"]) / 12)
    assert r["k80"] == sum(t["r80"][0] <= t["W"] <= t["r80"][1] for t in r["teams"])
    assert r["k95"] == sum(t["r95"][0] <= t["W"] <= t["r95"][1] for t in r["teams"])


def test_a_season_without_scoring_has_no_result(tmp_path):
    assert B.season_result(2027, tmp_path) is None


def test_scoring_that_disagrees_with_the_standings_stops_the_build(tmp_path):
    d = tmp_path / "research/team_2026"
    d.mkdir(parents=True)
    src = ROOT / "research/team_2026"
    (d / "standings_2026.csv").write_text((src / "standings_2026.csv").read_text())
    s = json.loads((src / "score2026.json").read_text())
    s["per_team"][0]["W"] += 1
    (d / "score2026.json").write_text(json.dumps(s))
    with pytest.raises(RuntimeError, match="disagree"):
        B.season_result(2026, tmp_path)


def test_history(app, out, frames):
    data, _, _ = frames
    assert min(out["hist"]) == "2015" and len(out["hist"]) >= 11
    for year, rows in out["hist"].items():
        df, has_marcel = app.historical_year(data, int(year))
        df = df.set_index("team")
        assert len(rows) == 12
        for r in rows:
            e = df.loc[r["team"]]
            assert [r["W"], r["L"], r["rs"], r["ra"], r["pyth"]] == [e["W"], e["L"], e["RS"], e["RA"], e["pyth_W_npb"]]
            assert r["pred"] == (e["pred_W"] if has_marcel else None)
            better = df[df["league"] == e["league"]]["actual_WPCT"]
            assert 1 + sum(better > e["actual_WPCT"]) <= r["rank"] <= sum(better >= e["actual_WPCT"])
        assert [r["rank"] for r in rows] == [1, 2, 3, 4, 5, 6] * 2
    assert [r["team"] for r in out["hist"]["2022"] if r["rank"] == 1] == ["ヤクルト", "オリックス"]   # level on wins, decided by head-to-head
    assert out["hist"]["2015"][0]["pred"] is None and out["hist"]["2018"][0]["pred"] is not None


def test_foreign_and_missing(app, out, frames):
    data, _, _ = frames
    want = data["foreign_hitters"]["player"].tolist() + data["foreign_pitchers"]["player"].tolist()
    assert [r["p"] for r in out["first"]] == want
    assert [r["main"][0] for r in out["first"]] == data["foreign_hitters"]["bayes_OPS"].tolist() + data["foreign_pitchers"]["bayes_ERA"].tolist()
    missing = app._get_missing_players(data)
    assert out["missing"] == {k: missing.get(k, []) for k in app.TEAMS}


def test_no_actual_player_results_in_the_public_file(out):
    """Player tables of the season itself may not be redistributed: only forecasts are in the file."""
    assert set(out) == {"year", "teams", "variant", "forecast", "results", "hist", "h", "p", "first", "missing", "why"}
    for w in out["why"]["teams"].values():  # forecast values only
        assert all(set(r) == {"k", "p", "v", "n", "gain"} for r in w["who"]) and all(set(r) == {"k", "p", "n", "v"} for r in w["back"])
    assert all(set(r) == {"p", "fz", "team", "dy", "age", "ci", "v"} for r in out["h"] + out["p"])
