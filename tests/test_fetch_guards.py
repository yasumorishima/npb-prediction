"""The fetchers must not save a partial table over a full one, and the annual
run must not rebuild a forecast whose season has started."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import fetch_npb_data as fd  # noqa: E402
import fetch_npb_detailed as fdet  # noqa: E402
import fetch_npb_games as fg  # noqa: E402
from config import season_gaps  # noqa: E402
from refuse_frozen_forecast import frozen  # noqa: E402


def table(years, teams=12, per_team=25):
    return pd.DataFrame([{"player": f"p{i}", "team": f"t{t}", "year": y}
                         for y in years for t in range(teams) for i in range(per_team)])


def test_season_gaps():
    assert season_gaps(table([2024, 2025]), [2024, 2025]) == []
    assert season_gaps(table([2024]), [2024, 2025]) == ["2025: 0 rows, 0 teams"]
    assert season_gaps(table([2025], teams=11), [2025]) == ["2025: 275 rows, 11 teams"]
    assert season_gaps(pd.DataFrame(), [2025]) == ["2025: 0 rows, 0 teams"]


@pytest.mark.parametrize("missing", ["hitter", "pitcher"])
def test_a_missing_last_season_stops_the_fetch(monkeypatch, tmp_path, missing):
    monkeypatch.setattr(fd, "YEARS", [2024, 2025])
    monkeypatch.setattr(fd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    monkeypatch.setattr(fd, "fetch_stats", lambda year, kind:
                        None if (year, kind) == (2025, missing) else table([year]))
    with pytest.raises(SystemExit) as e:
        fd.main()
    assert "2025: 0 rows" in str(e.value)
    assert not list(tmp_path.glob(f"npb_{missing}s_*.csv"))


def test_detailed_batting_missing_a_team_is_not_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(fdet, "YEARS", [2025])
    monkeypatch.setattr(fdet, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fdet, "fetch_all_batting", lambda: table([2025], teams=11))
    with pytest.raises(SystemExit):
        fdet.main()
    assert not list(tmp_path.iterdir())


def games(n):
    return pd.DataFrame({"date": range(n), "home_team": "a", "away_team": "b"})


@pytest.mark.parametrize("n_new,n_after", [(60, 876), (400, 876), (880, 880)])
def test_a_partial_fetch_keeps_the_saved_games(monkeypatch, tmp_path, n_new, n_after):
    path = tmp_path / "npb_games_2024.csv"
    games(876).to_csv(path, index=False)
    monkeypatch.setattr(fg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fg, "fetch_games_baseball_data", lambda y: games(n_new))
    monkeypatch.setattr(fg, "fetch_games_npb_jp", lambda y: games(0))
    assert fg.fetch_year(2024) is (n_new == n_after)
    assert len(pd.read_csv(path)) == n_after


def test_first_fetch_of_a_year_is_saved_even_if_short(monkeypatch, tmp_path):
    monkeypatch.setattr(fg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fg, "fetch_games_baseball_data", lambda y: games(60))
    monkeypatch.setattr(fg, "fetch_games_npb_jp", lambda y: games(0))
    fg.fetch_year(2024)
    assert len(pd.read_csv(tmp_path / "npb_games_2024.csv")) == 60


def test_frozen(tmp_path):
    (tmp_path / "team_sim_2026.csv").touch()
    assert frozen(2026, date(2026, 12, 25), tmp_path)
    assert not frozen(2026, date(2026, 3, 1), tmp_path)
    assert not frozen(2027, date(2027, 4, 2), tmp_path)
