"""What the page says (site/logic.js, run in Node) equals the registered verdict, the app's rankings and a
recomputation in pandas; every text exists in both languages. Needs node."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

from site_build import build as B  # noqa: E402


def season(champ_ok, model):
    """Two leagues of three teams; the favourite wins only where champ_ok says so."""
    teams = []
    for lg, ok in zip(("CL", "PL"), champ_ok):
        for i in range(3):
            teams.append({"team": f"{lg}{i}", "lg": lg, "rank": i + 1, "W": 80 - 10 * i, "med": 70, "r80": [70, 80], "r95": [60, 90],
                          "p1": .5 if (i == 0) == ok and i < 2 else .1, "p6": .6 if i == 2 else .2})
    return {"teams": teams, "k80": 4, "k95": 6, "mae": {"model": model, "pyth": 5, "prev": 6, "const": 7}}


@pytest.fixture(scope="module")
def app():
    return B.load_app()


@pytest.fixture(scope="module")
def got(app, tmp_path_factory):
    f = tmp_path_factory.mktemp("front") / "data.json"
    f.write_text(json.dumps(B.build(app), ensure_ascii=False), encoding="utf-8")
    made = [season((True, True), 4), season((True, False), 5), season((False, False), 6.5)]
    r = subprocess.run(["node", str(ROOT / "tests/site_front_check.js"), str(f), json.dumps(made)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_verdict_of_2026_is_the_registered_one(got):
    s = json.loads((ROOT / "research/team_2026/score2026.json").read_text())
    v = got["real"]["2026"]
    fav = {lg: max((t for t in s["per_team"] if t["league"] == lg), key=lambda t: t["p_pennant"])["team"] for lg in ("CL", "PL")}
    worst = {lg: max((t for t in s["per_team"] if t["league"] == lg), key=lambda t: t["p_last"])["team"] for lg in ("CL", "PL")}
    assert v["champHits"] == len(set(fav.values()) & set(s["champions"])) == 2
    assert v["lastHits"] == len(set(worst.values()) & set(s["last_places"])) == 0
    assert 12 - len(v["outside"]) == s["T5_k_inside_80"]
    assert sorted(v["outside"]) == sorted(["阪神", "ソフトバンク", "広島", "中日", "オリックス", "楽天"])   # named in 2026_team_result.md
    assert v["exact"] == [t["team"] for t in sorted(s["per_team"], key=lambda t: t["league"]) if round(t["median_wins"]) == t["W"]] == ["DeNA", "ヤクルト"]   # "right to the win" on the first page
    assert v["beats"] == ["prev", "const"]                      # not better than the Pythagorean floor (R2 not met)
    assert [m[0] for m in v["miss"][:3]] == ["オリックス", "中日", "ソフトバンク"]
    assert sum(abs(m[1]) for m in v["miss"]) / 12 == pytest.approx(s["T1_mae_median_wins"])


def test_other_outcomes(got):
    a, b, c = got["made"]
    assert [x["champHits"] for x in (a, b, c)] == [2, 1, 0]
    assert a["beats"] == ["pyth", "prev", "const"] and b["beats"] == ["prev", "const"] and c["beats"] == ["const"]   # equal is not better
    assert a["lastHits"] == 2 and a["outside"] == ["CL2", "PL2"]    # a team on the edge of its range is inside
    assert got["narrow"] == [True, False]                           # registered acceptance region: 7-12 of 12


def test_player_order_is_the_apps_ranking(app, got):
    data = app.load_all()
    mh = app._ensure_hitter_saber(data["marcel_hitters"], data)
    mp = app._ensure_pitcher_saber(data["marcel_pitchers"])
    for key, rows in got["order"].items():
        g, col = key.split(".")
        if col == "main":
            continue
        df = app.hitter_ranking(mh, col, 1000) if g == "h" else app.pitcher_ranking(mp, col, 1000, relievers=g == "r")
        assert len(rows) == len(df) > 20
        assert [r[2] for r in rows] == df[col].tolist(), key
        assert {(r[0], r[1]) for r in rows} == set(zip(df["player"], df["team"]))
    assert [r[2] for r in got["order"]["h.main"]] == sorted((r[2] for r in got["order"]["h.main"]), reverse=True)
    assert [r[2] for r in got["order"]["s.main"]] == sorted(r[2] for r in got["order"]["s.main"])


def test_places(got):
    for key, rows in got["order"].items():
        vals = [r[2] for r in rows]
        assert [p["rank"] for p in got["place"][key]] == [1 + vals.index(v) for v in vals] and {p["n"] for p in got["place"][key]} == {len(vals)}
    assert got["none"] and set(map(str, got["none"])) == {"None"}   # few plate appearances: no place


def test_season_average(app, got):
    data = app.load_all()
    for y, v in got["season"].items():
        df, has = app.historical_year(data, int(y))
        assert v == (pytest.approx((df["W"] - df["pred_W"]).abs().mean()) if has else None)


def test_name_search_uses_the_apps_rule(app, got):
    assert got["fuzzy"] == [app._fuzzy("近藤　健介"), app._fuzzy("髙橋 宏斗")]


def test_texts_exist_in_both_languages():
    code = "const m={};new Function('m',require('fs').readFileSync('site/text.js','utf8')+';m.T=TXT')(m);" \
           "const k=(o,p)=>typeof o==='object'?Object.entries(o).flatMap(([a,b])=>k(b,p+'.'+a)):[p+':'+typeof o];console.log(JSON.stringify([k(m.T.ja,''),k(m.T.en,'')]))"
    ja, en = json.loads(subprocess.run(["node", "-e", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert sorted(ja) == sorted(en)
    src = (ROOT / "site/app.js").read_text(encoding="utf-8")
    used = set(re.findall(r"\b(?:x|X\(\))\.([a-z_0-9]+)", src))
    top = {k.split(".")[1].split(":")[0] for k in ja}
    assert used <= top and top - used == set(), (used - top, top - used)
