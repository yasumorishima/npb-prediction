"""README figures. The chart is drawn only from the committed 2026 team scoring.

    python docs/make_readme_figs.py      # run from the repo root

Reads research/team_2026/score2026.json (per-team frozen forecast of
data/projections/team_sim_2026.csv + final 2026 wins) and writes
docs/images/team_wins_2026.png: each team's forecast median wins with its
80% / 95% range against the actual wins. The counts of teams inside each range
are recomputed and checked against T5_k_inside_80 / _95 of the json.

    python docs/make_readme_figs.py --app-gif <frame dir>

also joins the frames taken by docs/app_gif.js (the public site)
into docs/images/app_tour.gif.
"""
import sys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "research" / "team_2026" / "score2026.json"
OUT = ROOT / "docs" / "images" / "team_wins_2026.png"

for f in font_manager.findSystemFonts():
    if "wqy-zenhei" in f.lower():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

score = json.loads(SRC.read_text(encoding="utf-8"))
teams = score["per_team"]
k = {lvl: sum(t[f"wins_{lvl}ci_lo"] <= t["W"] <= t[f"wins_{lvl}ci_hi"] for t in teams) for lvl in (80, 95)}
assert k[80] == score["T5_k_inside_80"] and k[95] == score["T5_k_inside_95"], k

BAND95, BAND80, MED = "#c6dcf5", "#5a9be6", "#1d4f91"
IN, OUT_C, INK, MUTED = "#191919", "#ec4647", "#191919", "#666666"
fig, axes = plt.subplots(1, 2, figsize=(9, 5.6), dpi=150, sharex=True)
for ax, (lg, name) in zip(axes, (("CL", "セ・リーグ"), ("PL", "パ・リーグ"))):
    rows = sorted([t for t in teams if t["league"] == lg], key=lambda t: t["W"])
    for y, t in enumerate(rows):
        ax.plot([t["wins_95ci_lo"], t["wins_95ci_hi"]], [y, y], color=BAND95, lw=11, solid_capstyle="butt")
        ax.plot([t["wins_80ci_lo"], t["wins_80ci_hi"]], [y, y], color=BAND80, lw=11, solid_capstyle="butt")
        ax.plot([t["median_wins"]] * 2, [y - 0.22, y + 0.22], color=MED, lw=2)
        inside = t["wins_80ci_lo"] <= t["W"] <= t["wins_80ci_hi"]
        ax.scatter(t["W"], y, s=60, zorder=5, color=IN if inside else OUT_C,
                   marker="o" if inside else "D", edgecolor="white", linewidth=1.2)
        ax.text(t["W"] + (1.2 if t["W"] >= t["median_wins"] else -1.2), y + 0.32, f"{t['W']}勝",
                fontsize=8, color=INK, ha="left" if t["W"] >= t["median_wins"] else "right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([t["team"] for t in rows], fontsize=10)
    ax.set_title(name, fontsize=11, loc="left")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("勝利数（143 試合）", fontsize=9)
axes[0].set_xlim(52, 96)
fig.legend(handles=[Patch(color=BAND80, label="予想の 80% 範囲"), Patch(color=BAND95, label="予想の 95% 範囲"),
                    Line2D([], [], color=MED, lw=2, label="予想の中央値"),
                    Line2D([], [], color=IN, marker="o", lw=0, label="実際（80% 範囲の内）"),
                    Line2D([], [], color=OUT_C, marker="D", lw=0, label="実際（80% 範囲の外）")],
           loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.055))
fig.suptitle(f"2026 年：開幕前の予想と実際の勝数\n80% 範囲に入ったのは 12 球団中 {k[80]} 球団、95% 範囲でも {k[95]} 球団 → 予想の幅が狭すぎた",
             fontsize=12, x=0.02, ha="left", y=0.985)
fig.text(0.02, 0.01, "予想は開幕前（2026-03-23）に凍結した data/projections/team_sim_2026.csv。採点は research/team_2026/score2026.json。"
         "\n出典：baseball-data.com（プロ野球データFreak）、npb.jp（日本野球機構）", fontsize=7.5, color=MUTED)
fig.subplots_adjust(left=0.11, right=0.98, top=0.83, bottom=0.27, wspace=0.35)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print("wrote", OUT, k)

if "--app-gif" in sys.argv:
    from PIL import Image
    frames_dir = Path(sys.argv[sys.argv.index("--app-gif") + 1])
    files = sorted(frames_dir.glob("app_*.png"))
    last = {f.name[:5]: f for f in files}                       # the last frame of each page is held
    shots = [Image.open(f).convert("RGB") for f in files]
    shots = [im.resize((800, round(im.height * 800 / im.width)), Image.LANCZOS) for im in shots]
    pal = [im.quantize(colors=112, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in shots]
    gif = ROOT / "docs" / "images" / "app_tour.gif"
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=[3200 if f in last.values() else 140 for f in files], loop=0, optimize=True)
    print("wrote", gif, gif.stat().st_size)
