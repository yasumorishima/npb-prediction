"""選手の最終採点（research/player_2026/score_players.py）の検算。作った表だけを使い、実際の成績は読まない。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "player_2026"))
import score_players as Q  # noqa: E402

POST = json.loads((ROOT / "data/bayes/posteriors.json").read_text(encoding="utf-8"))
SPEC = [("hitter", "OPS", 0.6619, 400.0), ("pitcher", "ERA", 2.7317, 80.0)]


def made(role, st, floor, n, err=0.0):
    """全員が『予測 + err』だった年と、平均がちょうど床になる前の年。"""
    f = pd.read_csv(ROOT / f"data/projections/bayes_{role}s_2026.csv", encoding="utf-8-sig")
    now = pd.DataFrame({"player": f["player"], "team": f["team"], "key": f["player"].map(Q.key), "n": n, st: f[f"bayes_{st}"] + err})
    return f, now, now.assign(**{st: floor})


@pytest.mark.parametrize("role,st,floor,n", SPEC)
def test_known_answer(role, st, floor, n):
    f, now, prev = made(role, st, floor, n)
    r = Q.role_score(role, now, prev, POST)
    a = r["all"]
    assert a["n"] == len(f) and a["mae"]["bayes"] < 1e-12
    gap = (f[f"bayes_{st}"] - f[f"marcel_{st}"]).abs()
    assert a["mae"]["marcel"] == pytest.approx(gap.mean()) and a["bayes_minus_marcel"]["mean"] == pytest.approx(-gap.mean())
    assert r["reading"] == "Marcel より良い" and a["bayes_minus_marcel"]["worse"] == 0
    c = a["coverage"]
    assert c["frozen_80"]["n"] == 225 and c["frozen_80"]["k"] == 225 and c["sigma_model_80"]["read"] == "広すぎる"   # 区間の無い行は数えない
    assert r["slices"]["補正なし（Marcel のまま）"]["bayes_minus_marcel"] == {"n": len(f) - 225}


@pytest.mark.parametrize("role,st,floor,n", SPEC)
def test_marcel_wins_when_it_is_right(role, st, floor, n):
    f, now, prev = made(role, st, floor, n)
    now[st] = f[f"marcel_{st}"]
    assert Q.role_score(role, now, prev, POST)["reading"] == "Marcel より悪い"


def test_new_sigma_is_the_shipped_formula():
    import bayes_projection as B
    for role, _, _, _ in SPEC:
        for pt in (20.0, 100.0, 500.0):
            assert Q.new_sigma(role, pt, POST) == pytest.approx(B.resolve_sigma(POST[f"jpn_{role}"], pt) * Q.ROLE[role]["scale"])


def test_same_name_twice_and_low_playing_time():
    f, now, prev = made("hitter", "OPS", 0.6619, 400.0)
    now.loc[0, "n"] = 99
    other = now.iloc[[1]].assign(team="別", n=150.0, OPS=2.0)
    r = Q.role_score("hitter", pd.concat([now, other], ignore_index=True), prev, POST)
    c = r["counts"]
    assert c["scored"] == len(f) - 2 and c["names_with_two_rows"] == 1 and c["qualified_dropped_two_rows"] == 2
    assert r["sensitivity_two_rows_by_team"]["n"] == len(f) - 1 and r["sensitivity_two_rows_by_team"]["mae"]["bayes"] < 1e-12


def test_other_spelling_and_moved_player():
    assert Q.key("伊藤　大\ufa45") == Q.key("伊藤　大海") and Q.key("髙橋　宏斗") == Q.key("高橋宏斗")
    f, now, prev = made("hitter", "OPS", 0.6619, 400.0)
    now.loc[0, "team"] = "別"
    r = Q.role_score("hitter", now[now.index != 1], prev, POST)
    assert r["sensitivity_two_rows_by_team"]["n"] == len(f) - 1 and r["sensitivity_same_team_only"]["n"] == len(f) - 2
    assert r["counts"]["forecast_name_not_on_page"] == 1


def test_wrong_floor_stops():
    _, now, prev = made("hitter", "OPS", 0.70, 400.0)
    with pytest.raises(SystemExit):
        Q.role_score("hitter", now, prev, POST)


def test_innings():
    assert Q.innings(10.2) == pytest.approx(10 + 2 / 3) and Q.innings(7.0) == 7
    with pytest.raises(SystemExit):
        Q.innings(10.4)


def test_coverage_reading():
    y = pd.Series(np.zeros(100))
    for k, w in ((95, "広すぎる"), (80, "ずれを検出できない"), (60, "狭すぎる")):
        lo = pd.Series([-1.0] * k + [1.0] * (100 - k))
        assert Q.cover(y, lo, lo + 2, 0.8)["read"] == w


def year(tmp_path):
    s = pd.read_csv(ROOT / "research/team_2026/standings_2026.csv", encoding="utf-8-sig")
    h = pd.DataFrame({"team": s["team"], "G": 143, "HR": 100, "PA": 5300})
    p = pd.DataFrame({"team": s["team"], "G": 60, "HRA": 100, "BF": 5447, "W": s["W"], "L": s["L"]})
    return h, p, ROOT / "research/team_2026/standings_2026.csv"


def test_gate(tmp_path):
    h, p, s = year(tmp_path)
    assert Q.gate(h, p, s) == []
    late = p.copy(); late.loc[3, "W"] -= 1
    assert len(Q.gate(h, late, s)) == 1                       # 1 試合遅れた表
    assert Q.gate(h.assign(G=142), p, s) and Q.gate(h.assign(HR=99), p, s) and Q.gate(h.assign(PA=5200), p, s) and Q.gate(h[1:], p, s)


def test_published_numbers_come_from_the_result():
    sys.path.insert(0, str(ROOT / "research/player_2026"))
    import report
    r = json.loads((ROOT / "research/player_2026/score_players_2026.json").read_text(encoding="utf-8"))
    assert report.tables(r) in (ROOT / "data/backtest/2026_player_final_result.md").read_text(encoding="utf-8")
    readme, site = (ROOT / "README.md").read_text(encoding="utf-8"), (ROOT / "site/text.js").read_text(encoding="utf-8")
    for role, ja, d in (("hitter", "打者", 4), ("pitcher", "投手", 3)):
        a, c = r[role]["all"], r[role]["all"]["coverage"]
        q = a["bayes_minus_marcel"]
        assert f"| {a['n']} | {a['mae']['bayes']:.{d}f} | {a['mae']['marcel']:.{d}f} | {report.s(q['mean'], d + 1)}（{report.ci(q['ci975'], d + 1)}） | **{r[role]['reading']}** |" in readme
        assert f"| {c['frozen_80']['share']:.3f} / {c['frozen_95']['share']:.3f} | **{c['sigma_model_80']['share']:.3f} / {c['sigma_model_95']['share']:.3f}** |" in readme
        assert f"{ja}では、8割のはずが約{100 * c['frozen_80']['share']:.0f}%" in site and r[role]["reading"] == "区別できない" and a["prev"]["bayes_minus_prev"]["ci95"][1] < 0
