"""Exit 1 when the run would overwrite a forecast whose season has started.

The forecast for TARGET_YEAR is fixed before opening day and scored after the
season. annual_update.yml calls this before it fetches anything.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import PROJECTIONS_DIR, TARGET_YEAR  # noqa: E402


def frozen(target_year: int, today: date, projections: Path) -> bool:
    return (today >= date(target_year, 4, 1)
            and (projections / f"team_sim_{target_year}.csv").exists())


if __name__ == "__main__":
    if frozen(TARGET_YEAR, date.today(), PROJECTIONS_DIR):
        sys.exit(f"ERROR: the {TARGET_YEAR} forecast was fixed before the season "
                 "started; this run would overwrite it. Leave data_end_year blank "
                 "for the coming season.")
    print(f"{TARGET_YEAR}: OK to build")
