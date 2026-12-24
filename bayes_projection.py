"""
ベイズ予測モジュール（Phase 1: 日本人選手 + Phase 2: 外国人選手）

研究リポ(npb-bayes-projection)で検証済みのStan事後分布を用いて、
Marcel予測にRidge補正を適用し、信頼区間（CI）付き予測を生成する。

日本人選手:
  Layer 1: Marcel（基盤 — 変更なし）
  Layer 2: Stan補正（事前計算済み事後分布）
  Layer 3: ML（XGBoost/LightGBM — ml_projection.py）
  Layer 4: BMA（ベイズモデル平均）

外国人選手（NPB初年度）:
  前リーグ成績 × 換算係数 + Stan v2補正
  前リーグ成績なし → リーグ別平均値で代替

ランタイム設計:
  - Stan学習はGitHub Actionsのみ（cmdstanpy不要）
  - posteriors.json（beta/sigma/standardization）をロード
  - CIは正規分布の分位点を閉じた形で算出（サンプリングしない）
  - RPi5 4GB RAM対応

Data sources:
- プロ野球データFreak (https://baseball-data.com)
- 日本野球機構 NPB (https://npb.jp)
"""

import json
import sys
import time

import numpy as np
import pandas as pd
from datetime import date
from pathlib import Path

from config import (
    BAYES_DIR, DATA_END_YEAR, PROJECTIONS_DIR, TARGET_YEAR,
)
from marcel_projection import load_birthdays, calc_age
from roster_current import _VARIANT_MAP, get_all_roster_names, get_team_for_player

DATA_DIR = Path(__file__).parent / "data"
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = PROJECTIONS_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# resolve_sigma が平の sigma_residual へ落ちた回数。黙って落ちると区間が
# 旧来の広すぎる幅へ戻るので、走行の最後に必ず印字する。
SIGMA_FALLBACKS = {
    "used_sigma_model": 0,
    "no_sigma_model": 0,
    "no_playing_time": 0,
    "bad_playing_time": 0,
    "broken_sigma_model": 0,
    "non_finite_sigma": 0,
}

Z80 = 1.2815515655446004   # 正規分布の 80% 区間
Z95 = 1.959963984540054    # 正規分布の 95% 区間
PEAK_AGE = 29
MIN_PA_HITTER = 30
MIN_IP_PITCHER = 10


def _log_elapsed(label: str, start: float, budget_min: int = 180):
    elapsed_min = (time.time() - start) / 60
    print(f"  [{label}] elapsed: {elapsed_min:.1f} min / {budget_min} min budget")
    if elapsed_min > budget_min * 0.8:
        print(f"  WARNING: {label} used {elapsed_min:.0f}/{budget_min} min "
              f"({elapsed_min / budget_min * 100:.0f}%) -- timeout risk!")


# ── Posterior Store ──────────────────────────────────────────────────────────

class PosteriorStore:
    """posteriors.json をロードし、モデルパラメータを提供する。"""

    def __init__(self, path: Path | None = None):
        if path is None:
            path = BAYES_DIR / "posteriors.json"
        with open(path, encoding="utf-8") as f:
            self._data = json.load(f)

    @property
    def version(self) -> str:
        return self._data["version"]

    def jpn_hitter(self) -> dict:
        return self._data["jpn_hitter"]

    def jpn_pitcher(self) -> dict:
        return self._data["jpn_pitcher"]

    def model_weights(self, category: str) -> dict:
        return self._data["model_weights"].get(category, {})

    def conversion_factors(self) -> dict:
        return self._data.get("conversion_factors", {})

    def foreign_hitter(self) -> dict:
        return self._data.get("foreign_hitter", {})

    def foreign_pitcher(self) -> dict:
        return self._data.get("foreign_pitcher", {})


# ── Data loaders ─────────────────────────────────────────────────────────────

def _norm_name(name: str) -> str:
    return str(name).replace("\u3000", " ").strip()


def _parse_ip(ip_val) -> float:
    try:
        s = str(ip_val)
        if "." in s:
            parts = s.split(".")
            return int(parts[0]) + int(parts[1]) / 3.0
        return float(s)
    except (ValueError, IndexError):
        return 0.0


def load_sabermetrics() -> pd.DataFrame:
    path = OUT_DIR / f"npb_sabermetrics_2015_{DATA_END_YEAR}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["player_norm"] = df["player"].apply(_norm_name)
    return df


def load_raw_pitchers() -> pd.DataFrame:
    path = RAW_DIR / f"npb_pitchers_2015_{DATA_END_YEAR}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    for col in ["ERA", "WHIP", "IP", "ER", "HA", "SO", "BB", "HBP", "HRA", "BF"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["IP_num"] = df["IP"].apply(_parse_ip)
    return df


def load_marcel_hitters() -> pd.DataFrame:
    path = OUT_DIR / f"marcel_hitters_{TARGET_YEAR}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def load_marcel_pitchers() -> pd.DataFrame:
    path = OUT_DIR / f"marcel_pitchers_{TARGET_YEAR}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def load_ml_hitters() -> pd.DataFrame:
    path = OUT_DIR / f"ml_hitters_{TARGET_YEAR}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def load_ml_pitchers() -> pd.DataFrame:
    path = OUT_DIR / f"ml_pitchers_{TARGET_YEAR}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


# ── Feature extraction ───────────────────────────────────────────────────────

def extract_hitter_features(saber_df: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """前年のK%/BB%/BABIP/age_from_peakを抽出。"""
    if len(saber_df) == 0:
        return pd.DataFrame()

    birthdays = load_birthdays()
    prev_year = target_year - 1
    prev = saber_df[saber_df["year"] == prev_year].copy()
    prev = prev[prev["PA"] >= MIN_PA_HITTER]

    # 選手名正規化（全角スペース→半角）でMarcelとのマッチ率を上げる
    prev["player_join"] = prev["player"].apply(_norm_name)

    # K%, BB%
    prev["K_pct"] = prev["SO"] / prev["PA"]
    prev["BB_pct"] = prev["BB"] / prev["PA"]

    # BABIP = (H - HR) / (AB - SO - HR + SF)
    denom = (prev["AB"] - prev["SO"] - prev["HR"] + prev["SF"]).clip(lower=1)
    prev["BABIP"] = (prev["H"] - prev["HR"]) / denom

    # age_from_peak
    ages = []
    for _, row in prev.iterrows():
        bday = birthdays.get(row["player"])
        if bday is None:
            bday = birthdays.get(row["player_join"])
        if bday is not None:
            age = calc_age(bday, target_year)
            ages.append(age - PEAK_AGE if not np.isnan(age) else np.nan)
        else:
            ages.append(np.nan)
    prev["age_from_peak"] = ages

    # NaNを列平均で埋める
    for col in ["K_pct", "BB_pct", "BABIP", "age_from_peak"]:
        col_mean = prev[col].mean()
        prev[col] = prev[col].fillna(col_mean if not pd.isna(col_mean) else 0.0)

    return prev[["player", "player_join", "K_pct", "BB_pct", "BABIP", "age_from_peak"]].copy()


def extract_pitcher_features(pitchers_df: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """前年のK%/BB%/K/9/BB/9/age_from_peakを抽出。"""
    if len(pitchers_df) == 0:
        return pd.DataFrame()

    birthdays = load_birthdays()
    prev_year = target_year - 1
    prev = pitchers_df[pitchers_df["year"] == prev_year].copy()
    prev = prev[prev["IP_num"] >= MIN_IP_PITCHER]
    prev = prev[prev["BF"] > 0]

    # 選手名正規化
    prev["player_join"] = prev["player"].apply(_norm_name)

    prev["K_pct"] = prev["SO"] / prev["BF"]
    prev["BB_pct"] = prev["BB"] / prev["BF"]
    prev["K_per_9"] = prev["SO"] * 9.0 / prev["IP_num"].clip(lower=0.1)
    prev["BB_per_9"] = prev["BB"] * 9.0 / prev["IP_num"].clip(lower=0.1)

    ages = []
    for _, row in prev.iterrows():
        bday = birthdays.get(row["player"])
        if bday is None:
            bday = birthdays.get(row["player_join"])
        if bday is not None:
            age = calc_age(bday, target_year)
            ages.append(age - PEAK_AGE if not np.isnan(age) else np.nan)
        else:
            ages.append(np.nan)
    prev["age_from_peak"] = ages

    for col in ["K_pct", "BB_pct", "K_per_9", "BB_per_9", "age_from_peak"]:
        col_mean = prev[col].mean()
        prev[col] = prev[col].fillna(col_mean if not pd.isna(col_mean) else 0.0)

    return prev[["player", "player_join", "K_pct", "BB_pct", "K_per_9", "BB_per_9", "age_from_peak"]].copy()


# ── Stan correction ──────────────────────────────────────────────────────────

def resolve_sigma(model_params: dict, playing_time: float | None) -> float:
    """予測区間の σ を返す。

    `sigma_model` があり出場機会（打者=予測PA・投手=予測IP）が渡されていれば
    σ = sigma_base * exp(gamma * z_log_pt) を使う。無ければ従来の平の
    `sigma_residual` に落ちる。

    平の σ は 2018-2025 の全出場機会水準で fit した残差なので、出場機会で絞った
    選手に当てると区間が広くなりすぎる（8 シーズンすべてで実測残差 sd ÷ σ が
    打者 0.531-0.698・投手 0.561-0.701。出場機会の多い三分位に限ると σ は実測
    残差 sd の 1.60-2.56 倍（打者）/ 1.89-2.69 倍（投手）。
    詳細は posteriors.json の sigma_model。
    """
    flat = model_params["sigma_residual"]
    sm = model_params.get("sigma_model")
    if not isinstance(sm, dict):
        SIGMA_FALLBACKS["no_sigma_model"] += 1
        return flat
    if playing_time is None:
        SIGMA_FALLBACKS["no_playing_time"] += 1
        return flat

    # sigma_model 側が壊れていても pipeline を止めず、幅ゼロの区間も出さない。
    # （キー欠落で KeyError、log_sd=0 で sigma=0 になる経路を明示的に塞ぐ）
    try:
        base = float(sm["sigma_base"]); gamma = float(sm["gamma"])
        mean = float(sm["log_mean"]); sd = float(sm["log_sd"])
        floor_pt = float(sm["pt_floor"])      # 必須。係数はこの clamp 込みで fit してある
    except (KeyError, TypeError, ValueError):
        SIGMA_FALLBACKS["broken_sigma_model"] += 1
        return flat
    if (not all(np.isfinite(v) for v in (base, gamma, mean, sd, floor_pt))
            or sd <= 0 or base <= 0 or floor_pt <= 0):
        SIGMA_FALLBACKS["broken_sigma_model"] += 1
        return flat

    try:
        pt = float(playing_time)
    except (TypeError, ValueError):
        SIGMA_FALLBACKS["bad_playing_time"] += 1
        return flat
    if not np.isfinite(pt) or pt <= 0:
        SIGMA_FALLBACKS["bad_playing_time"] += 1
        return flat

    # fit の台（打者 PA>=100 / 投手 IP>=30）より下は外挿になる。台の下端で
    # 頭打ちにして、検証していない領域へ exp で外挿しない。
    # 係数はこの clamp を当てた上で fit してあるので、ここを外すと fit と
    # 当てる変換が食い違う。
    pt = max(pt, floor_pt)

    z = (np.log(pt) - mean) / sd
    sigma = float(base * np.exp(gamma * z))
    if not np.isfinite(sigma) or sigma <= 0:
        SIGMA_FALLBACKS["non_finite_sigma"] += 1
        return flat
    SIGMA_FALLBACKS["used_sigma_model"] += 1
    return sigma


def apply_stan_correction(
    marcel_value: float,
    features: dict[str, float],
    model_params: dict,
    playing_time: float | None = None,
) -> tuple[float, float, float, float, float]:
    """
    Marcel予測値にStan Ridge補正を適用し、点推定+CIを返す。

    playing_time: 予測PA（打者）/ 予測IP（投手）。渡すと区間幅が出場機会に応じて
    狭くなる。渡さなければ従来どおり平の sigma_residual。

    Returns:
        (stan_pred, ci80_lo, ci80_hi, ci95_lo, ci95_hi)
    """
    beta = model_params["beta"]
    std_info = model_params["standardization"]
    sigma = resolve_sigma(model_params, playing_time)

    # z-score standardization
    delta = 0.0
    for feat_name in model_params["features"]:
        raw = features.get(feat_name, 0.0)
        mean = std_info["means"][feat_name]
        std = std_info["stds"][feat_name]
        z = (raw - mean) / std if std > 0 else 0.0
        delta += beta[feat_name] * z

    stan_pred = marcel_value + delta

    # 正規分布の分位点は閉じた形で出る。以前は固定 seed の 5,000 draws を
    # np.percentile に通していたが、seed が全選手共通なので標本分位点のずれ
    # （seed 42 では 2.5%点 -1.9892 / 97.5%点 +1.9509）が全員に同じ向きで乗り、
    # 区間が点推定から系統的に -0.0018 OPS ずれていた。
    ci80_lo, ci80_hi = stan_pred - Z80 * sigma, stan_pred + Z80 * sigma
    ci95_lo, ci95_hi = stan_pred - Z95 * sigma, stan_pred + Z95 * sigma

    return stan_pred, ci80_lo, ci80_hi, ci95_lo, ci95_hi


# ── BMA ensemble ─────────────────────────────────────────────────────────────

def bma_predict(
    marcel_val: float | None,
    stan_val: float | None,
    ml_val: float | None,
    weights: dict,
) -> float | None:
    """ベイズモデル平均。使用可能なモデルの重みを再正規化。"""
    components = {}
    if marcel_val is not None and "marcel" in weights:
        components["marcel"] = (marcel_val, weights["marcel"])
    if stan_val is not None and "stan" in weights:
        components["stan"] = (stan_val, weights["stan"])
    if ml_val is not None and "ml" in weights:
        components["ml"] = (ml_val, weights["ml"])

    if not components:
        return None

    total_w = sum(w for _, w in components.values())
    if total_w == 0:
        return None

    return sum(val * w / total_w for val, w in components.values())


# ── OPS ↔ wOBA 変換 ─────────────────────────────────────────────────────────

def woba_to_ops_approx(woba: float) -> float:
    """wOBA→OPS近似変換（NPBリーグ平均付近で線形近似）。
    NPB 2015-2025平均: wOBA≈0.310 → OPS≈0.690, wOBA≈0.400 → OPS≈0.900
    slope ≈ 2.33
    """
    return 0.690 + (woba - 0.310) * 2.33


# ── Main predictions ─────────────────────────────────────────────────────────

def predict_hitters(store: PosteriorStore) -> pd.DataFrame:
    """日本人打者のベイズ予測を生成。"""
    marcel_df = load_marcel_hitters()
    if len(marcel_df) == 0:
        print("WARNING: Marcel hitter projections not found")
        return pd.DataFrame()

    saber_df = load_sabermetrics()
    features_df = extract_hitter_features(saber_df, TARGET_YEAR)
    ml_df = load_ml_hitters()
    model_params = store.jpn_hitter()

    # Marcel OPS → wOBA近似（逆変換）: wOBA ≈ 0.310 + (OPS - 0.690) / 2.33
    def ops_to_woba_approx(ops):
        return 0.310 + (ops - 0.690) / 2.33

    results = []
    for _, row in marcel_df.iterrows():
        player = row["player"]
        team = row["team"]
        marcel_ops = row["OPS"]
        marcel_pa = row.get("PA", 0)

        # Marcel OPS → wOBA
        marcel_woba = ops_to_woba_approx(marcel_ops)

        # 特徴量取得（全角/半角スペース両方で検索）
        player_norm = _norm_name(player)
        feat_row = features_df[features_df["player"] == player]
        if len(feat_row) == 0:
            feat_row = features_df[features_df["player_join"] == player_norm]
        if len(feat_row) == 0:
            # 特徴量なし → Stan補正なし、Marcel値をそのまま使用
            results.append({
                "player": player,
                "team": team,
                "PA": marcel_pa,
                "marcel_OPS": round(marcel_ops, 3),
                "stan_wOBA": None,
                "stan_OPS": None,
                "bayes_OPS": round(marcel_ops, 3),
                "bayes_OPS_lo80": None,
                "bayes_OPS_hi80": None,
                "bayes_OPS_lo95": None,
                "bayes_OPS_hi95": None,
                "stan_delta": None,
                "method": "marcel_only",
            })
            continue

        feat = feat_row.iloc[0]
        features = {
            "K_pct": feat["K_pct"],
            "BB_pct": feat["BB_pct"],
            "BABIP": feat["BABIP"],
            "age_from_peak": feat["age_from_peak"],
        }

        # Stan correction (wOBA空間で)
        stan_woba, ci80_lo, ci80_hi, ci95_lo, ci95_hi = apply_stan_correction(
            marcel_woba, features, model_params, playing_time=marcel_pa
        )
        stan_ops = woba_to_ops_approx(stan_woba)
        ops_ci80_lo = woba_to_ops_approx(ci80_lo)
        ops_ci80_hi = woba_to_ops_approx(ci80_hi)
        ops_ci95_lo = woba_to_ops_approx(ci95_lo)
        ops_ci95_hi = woba_to_ops_approx(ci95_hi)

        # ML予測取得（名前正規化してマッチ）
        ml_ops = None
        if len(ml_df) > 0:
            ml_row = ml_df[ml_df["player"] == player]
            if len(ml_row) == 0 and "player" in ml_df.columns:
                ml_df_norm = ml_df["player"].apply(_norm_name)
                ml_row = ml_df[ml_df_norm == player_norm]
            if len(ml_row) > 0:
                ml_ops = float(ml_row.iloc[0]["pred_OPS"])

        # BMA重み選択（PA >= 200: regular, それ以外: bench）
        category = "jpn_regular" if marcel_pa >= 200 else "jpn_bench"
        weights = store.model_weights(category)
        bayes_ops = bma_predict(marcel_ops, stan_ops, ml_ops, weights)
        if bayes_ops is None:
            bayes_ops = stan_ops

        # CIはstan空間で作ったので、公表する点推定（BMA合成のbayes_OPS）を中心に
        # 置き直す。区間は「隣に載っている数値」の周りに無いと意味が取れない。
        ci_shift = bayes_ops - stan_ops
        ops_ci80_lo += ci_shift
        ops_ci80_hi += ci_shift
        ops_ci95_lo += ci_shift
        ops_ci95_hi += ci_shift

        results.append({
            "player": player,
            "team": team,
            "PA": marcel_pa,
            "marcel_OPS": round(marcel_ops, 3),
            "stan_wOBA": round(stan_woba, 4),
            "stan_OPS": round(stan_ops, 3),
            "bayes_OPS": round(bayes_ops, 3),
            "bayes_OPS_lo80": round(ops_ci80_lo, 3),
            "bayes_OPS_hi80": round(ops_ci80_hi, 3),
            "bayes_OPS_lo95": round(ops_ci95_lo, 3),
            "bayes_OPS_hi95": round(ops_ci95_hi, 3),
            "stan_delta": round(stan_woba - marcel_woba, 5),
            "method": "bma_jpn" if ml_ops is not None else "stan_marcel",
        })

    return pd.DataFrame(results)


def predict_pitchers(store: PosteriorStore) -> pd.DataFrame:
    """日本人投手のベイズ予測を生成。"""
    marcel_df = load_marcel_pitchers()
    if len(marcel_df) == 0:
        print("WARNING: Marcel pitcher projections not found")
        return pd.DataFrame()

    pitchers_df = load_raw_pitchers()
    features_df = extract_pitcher_features(pitchers_df, TARGET_YEAR)
    ml_df = load_ml_pitchers()
    model_params = store.jpn_pitcher()

    results = []
    for _, row in marcel_df.iterrows():
        player = row["player"]
        team = row["team"]
        marcel_era = row["ERA"]
        marcel_ip = row.get("IP", 0)

        player_norm = _norm_name(player)
        feat_row = features_df[features_df["player"] == player]
        if len(feat_row) == 0:
            feat_row = features_df[features_df["player_join"] == player_norm]
        if len(feat_row) == 0:
            results.append({
                "player": player,
                "team": team,
                "IP": marcel_ip,
                "marcel_ERA": round(marcel_era, 2),
                "stan_ERA": None,
                "bayes_ERA": round(marcel_era, 2),
                "bayes_ERA_lo80": None,
                "bayes_ERA_hi80": None,
                "bayes_ERA_lo95": None,
                "bayes_ERA_hi95": None,
                "stan_delta": None,
                "method": "marcel_only",
            })
            continue

        feat = feat_row.iloc[0]
        features = {
            "K_pct": feat["K_pct"],
            "BB_pct": feat["BB_pct"],
            "K_per_9": feat["K_per_9"],
            "BB_per_9": feat["BB_per_9"],
            "age_from_peak": feat["age_from_peak"],
        }

        # Stan correction (ERA空間で)
        stan_era_raw, ci80_lo, ci80_hi, ci95_lo, ci95_hi = apply_stan_correction(
            marcel_era, features, model_params, playing_time=marcel_ip
        )

        # ERA下限クリップ（負のERAは物理的にありえない）。
        # 区間はクリップ前の stan_era_raw の周りに作られているので、
        # 再センタリング量にもクリップ前の値を使う（クリップ後の値を使うと
        # 生の stan_ERA が負のとき区間の中心が点推定からずれる）。
        # 区間下限のクリップは再センタリングの後で行う。
        stan_era = max(0.0, stan_era_raw)

        # ML予測取得（名前正規化してマッチ）
        ml_era = None
        if len(ml_df) > 0:
            ml_row = ml_df[ml_df["player"] == player]
            if len(ml_row) == 0 and "player" in ml_df.columns:
                ml_df_norm = ml_df["player"].apply(_norm_name)
                ml_row = ml_df[ml_df_norm == player_norm]
            if len(ml_row) > 0:
                ml_era = float(ml_row.iloc[0]["pred_ERA"])

        # BMA重み選択（IP >= 50: regular, それ以外: bench）
        ip_num = float(marcel_ip) if not pd.isna(marcel_ip) else 0
        category = "jpn_regular" if ip_num >= 50 else "jpn_bench"
        weights = store.model_weights(category)
        bayes_era = bma_predict(marcel_era, stan_era, ml_era, weights)
        if bayes_era is None:
            bayes_era = stan_era

        # CIはstan空間で作ったので、公表する点推定（bayes_ERA）を中心に置き直す。
        # 下限クリップは移動後にやり直す（移動で負に出ることがある）。
        ci_shift = bayes_era - stan_era_raw
        ci80_lo = max(0.0, ci80_lo + ci_shift)
        ci80_hi = ci80_hi + ci_shift
        ci95_lo = max(0.0, ci95_lo + ci_shift)
        ci95_hi = ci95_hi + ci_shift

        results.append({
            "player": player,
            "team": team,
            "IP": marcel_ip,
            "marcel_ERA": round(marcel_era, 2),
            "stan_ERA": round(stan_era, 2),
            "bayes_ERA": round(bayes_era, 2),
            "bayes_ERA_lo80": round(ci80_lo, 2),
            "bayes_ERA_hi80": round(ci80_hi, 2),
            "bayes_ERA_lo95": round(ci95_lo, 2),
            "bayes_ERA_hi95": round(ci95_hi, 2),
            "stan_delta": round(stan_era - marcel_era, 4),
            "method": "bma_jpn" if ml_era is not None else "stan_marcel",
        })

    return pd.DataFrame(results)


# ── Foreign player predictions ───────────────────────────────────────────────

FOREIGN_DIR = DATA_DIR / "foreign"


def load_foreign_master() -> pd.DataFrame:
    path = FOREIGN_DIR / "foreign_players_master.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8")


def load_foreign_prev_stats() -> pd.DataFrame:
    path = FOREIGN_DIR / "foreign_prev_stats.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8")


def predict_foreign_hitters(store: PosteriorStore) -> pd.DataFrame:
    """外国人打者のベイズ予測を生成。"""
    master = load_foreign_master()
    prev_stats = load_foreign_prev_stats()
    model = store.foreign_hitter()
    cf = store.conversion_factors()

    if len(master) == 0 or not model:
        return pd.DataFrame()

    # 2026年の新外国人打者（NPB初年度 or Marcel予測なし）
    foreign_hitters = master[
        (master["npb_first_year"] == TARGET_YEAR) & (master["player_type"] == "hitter")
    ]

    params = model["params"]
    std = model["standardization"]
    lg_avg_woba = model.get("league_avg_woba", {})

    results = []

    for _, row in foreign_hitters.iterrows():
        npb_name = row["npb_name"]
        team = row["first_team"]
        league = row["origin_league"] if pd.notna(row["origin_league"]) else "Other"
        position = row.get("position", "")

        # 前リーグ成績を探す
        prev = prev_stats[prev_stats["npb_name"] == npb_name]
        has_prev = len(prev) > 0 and prev.iloc[0]["wOBA"] > 0 if len(prev) > 0 else False

        if has_prev:
            p = prev.iloc[0]
            prev_woba = float(p["wOBA"])
            prev_K = float(p["K_pct"]) if pd.notna(p.get("K_pct")) else std["K_mean"]
            prev_BB = float(p["BB_pct"]) if pd.notna(p.get("BB_pct")) else std["BB_mean"]
            prev_pa = float(p["PA"]) if pd.notna(p.get("PA")) else 100
        else:
            # リーグ平均で代替
            prev_woba = lg_avg_woba.get(league, 0.300)
            prev_K = std["K_mean"]
            prev_BB = std["BB_mean"]
            prev_pa = 100

        # NPBに換算: wOBA × conversion factor
        woba_cf = cf.get("MLB_to_NPB_wOBA", 1.235)
        if league not in ("MLB", "AAA"):
            woba_cf = 1.0  # 非MLB/AAAは換算不要（既にNPBスケール or 不明）
        npb_woba_base = prev_woba * woba_cf if league in ("MLB", "AAA") else prev_woba

        # z-score
        z_woba = (prev_woba - std["woba_mean"]) / std["woba_sd"]
        z_K = (prev_K - std["K_mean"]) / std["K_sd"]
        z_BB = (prev_BB - std["BB_mean"]) / std["BB_sd"]
        z_age = 0.0  # 年齢不明の場合は平均（z=0）
        z_log_pa = (np.log(prev_pa) - std["log_pa_mean"]) / std["log_pa_sd"]

        # リーグ別beta
        league_key = league if league in ("MLB", "AAA") else "Other"
        beta_woba = params[f"beta_woba_{league_key}"]["mean"]

        # Stan v2 prediction
        mu = (lg_avg_woba.get(league_key, 0.300)
              + beta_woba * z_woba
              + params["beta_K"]["mean"] * z_K
              + params["beta_BB"]["mean"] * z_BB
              + params["beta_woba_sq"]["mean"] * z_woba ** 2
              + params["beta_K_BB"]["mean"] * z_K * z_BB
              + params["beta_age"]["mean"] * z_age)

        # ポジション補正
        if position and "捕手" in str(position):
            mu += params["beta_catcher"]["mean"]
        elif position and ("内野" in str(position) or "遊撃" in str(position) or "二塁" in str(position)):
            mu += params["beta_middle_inf"]["mean"]

        # 異分散性: sigma = sigma_base * exp(gamma * z_log_pa)
        sigma = params["sigma_base"]["mean"] * np.exp(
            params["gamma_pa"]["mean"] * z_log_pa
        )

        # 分位点は閉じた形で（国内経路と同じ。標本分位点の雑音を入れない）
        ci80_lo, ci80_hi = mu - Z80 * sigma, mu + Z80 * sigma
        ci95_lo, ci95_hi = mu - Z95 * sigma, mu + Z95 * sigma

        # wOBA → OPS近似
        pred_ops = woba_to_ops_approx(mu)
        ops_ci80 = (woba_to_ops_approx(ci80_lo), woba_to_ops_approx(ci80_hi))
        ops_ci95 = (woba_to_ops_approx(ci95_lo), woba_to_ops_approx(ci95_hi))

        results.append({
            "player": npb_name,
            "team": team,
            "origin_league": league,
            "prev_wOBA": round(prev_woba, 4) if has_prev else None,
            "bayes_wOBA": round(mu, 4),
            "bayes_OPS": round(pred_ops, 3),
            "bayes_OPS_lo80": round(ops_ci80[0], 3),
            "bayes_OPS_hi80": round(ops_ci80[1], 3),
            "bayes_OPS_lo95": round(ops_ci95[0], 3),
            "bayes_OPS_hi95": round(ops_ci95[1], 3),
            "method": "stan_v2" if has_prev else "league_avg",
        })

    return pd.DataFrame(results)


def predict_foreign_pitchers(store: PosteriorStore) -> pd.DataFrame:
    """外国人投手のベイズ予測を生成。"""
    master = load_foreign_master()
    prev_stats = load_foreign_prev_stats()
    model = store.foreign_pitcher()
    cf = store.conversion_factors()

    if len(master) == 0 or not model:
        return pd.DataFrame()

    foreign_pitchers = master[
        (master["npb_first_year"] == TARGET_YEAR) & (master["player_type"] == "pitcher")
    ]

    params = model["params"]
    std = model["standardization"]
    lg_avg_era = model.get("league_avg_era", {})

    results = []

    for _, row in foreign_pitchers.iterrows():
        npb_name = row["npb_name"]
        team = row["first_team"]
        league = row["origin_league"] if pd.notna(row["origin_league"]) else "Other"

        # 前リーグ成績を探す
        prev = prev_stats[prev_stats["npb_name"] == npb_name]
        has_prev = len(prev) > 0 and pd.notna(prev.iloc[0].get("ERA")) if len(prev) > 0 else False

        if has_prev:
            p = prev.iloc[0]
            prev_era = float(p["ERA"])
            prev_fip = float(p["FIP"]) if pd.notna(p.get("FIP")) else std["fip_mean"]
            prev_K = float(p["K_pct"]) if pd.notna(p.get("K_pct")) else std["K_mean"]
            prev_BB = float(p["BB_pct"]) if pd.notna(p.get("BB_pct")) else std["BB_mean"]
            prev_ip = float(p["IP"]) if pd.notna(p.get("IP")) else 50
        else:
            prev_era = lg_avg_era.get(league, 4.50)
            prev_fip = std["fip_mean"]
            prev_K = std["K_mean"]
            prev_BB = std["BB_mean"]
            prev_ip = 50

        # z-score
        z_era = (prev_era - std["era_mean"]) / std["era_sd"]
        z_fip = (prev_fip - std["fip_mean"]) / std["fip_sd"]
        z_K = (prev_K - std["K_mean"]) / std["K_sd"]
        z_BB = (prev_BB - std["BB_mean"]) / std["BB_sd"]
        z_age = 0.0
        z_log_ip = (np.log(prev_ip) - std["log_ip_mean"]) / std["log_ip_sd"]

        # リーグ別beta
        league_key = league if league in ("MLB", "AAA") else "Other"
        beta_era = params[f"beta_era_{league_key}"]["mean"]

        # Stan v2 prediction
        mu = (lg_avg_era.get(league_key, 4.50)
              + beta_era * z_era
              + params["beta_fip"]["mean"] * z_fip
              + params["beta_K"]["mean"] * z_K
              + params["beta_BB"]["mean"] * z_BB
              + params["beta_era_sq"]["mean"] * z_era ** 2
              + params["beta_K_BB"]["mean"] * z_K * z_BB
              + params["beta_age"]["mean"] * z_age)

        # ERA下限クリップ
        mu = max(0.5, mu)

        # 異分散性
        sigma = params["sigma_base"]["mean"] * np.exp(
            params["gamma_ip"]["mean"] * z_log_ip
        )

        # 分位点は閉じた形で。非負クリップは分位点を取った後に当てる
        # （標本を先にクリップすると下側の分位点に別の偏りが乗る）
        ci80_lo, ci80_hi = max(0.0, mu - Z80 * sigma), mu + Z80 * sigma
        ci95_lo, ci95_hi = max(0.0, mu - Z95 * sigma), mu + Z95 * sigma

        results.append({
            "player": npb_name,
            "team": team,
            "origin_league": league,
            "prev_ERA": round(prev_era, 2) if has_prev else None,
            "bayes_ERA": round(mu, 2),
            "bayes_ERA_lo80": round(ci80_lo, 2),
            "bayes_ERA_hi80": round(ci80_hi, 2),
            "bayes_ERA_lo95": round(ci95_lo, 2),
            "bayes_ERA_hi95": round(ci95_hi, 2),
            "method": "stan_v2" if has_prev else "league_avg",
        })

    return pd.DataFrame(results)


def _filter_roster(df: pd.DataFrame) -> pd.DataFrame:
    """NPB公式ロースターに在籍する選手のみ残し、チーム名を公式に合わせる。"""
    if df.empty or "player" not in df.columns:
        return df
    roster_names = get_all_roster_names()
    # 全角/半角スペース除去 ＋ 異体字統一で比較
    def _fuzzy(s: str) -> str:
        # ⚠️ `get_all_roster_names()` は `_VARIANT_MAP`（﨑→崎 等）を当てた形で
        # 名前を返すので、こちら側でも当てないと**片側だけ変換された状態で比較**
        # することになる。ロースター 782 名のうち 41 名がこの差の対象。
        # 凍結した 2026 年の予測（f32c36a）ではこの差で支配下 31 名が落ちた
        # （research/team_2026/audit/dropped_players.py・2026-12-24 に判明）。
        return s.replace(" ", "").replace("\u3000", "").translate(_VARIANT_MAP)
    mask = df["player"].apply(lambda p: _fuzzy(p) in roster_names)
    filtered = df[mask].copy()
    # チーム名を公式ロースターに合わせる（移籍反映）
    for idx, row in filtered.iterrows():
        new_team = get_team_for_player(row["player"])
        if new_team:
            filtered.at[idx, "team"] = new_team
    removed = len(df) - len(filtered)
    if removed > 0:
        print(f"  Roster filter: {len(df)} → {len(filtered)} ({removed} removed)")
    return filtered


# ── Main ─────────────────────────────────────────────────────────────────────

def _check_sigma_health(frames) -> None:
    """区間の σ が意図どおり sigma_model から出たかを検査し、駄目なら止める。

    🔴 fail-closed の範囲＝**fallback は 1 件でも異常**として扱う。
    正常な走行では 0 件（実測）。「sigma_model が読めない」だけを見ていると、
    出場機会が取れない経路（列名変更で `row.get("PA", 0)` が 0 を返す等）で
    全行が平の広すぎる σ へ戻っても素通りする。実際それで 523 行が戻るのに
    rc=0 だった。
    """
    used = SIGMA_FALLBACKS["used_sigma_model"]
    fell_back = sum(v for k, v in SIGMA_FALLBACKS.items() if k != "used_sigma_model")
    # 出荷する枠から直接数える（カウンタの引き算で出さない。カウンタはロースター
    # 絞り込みの前に積まれるので、母集団が違う）
    with_ci, without_ci = 0, 0
    for df, col in frames:
        if len(df) == 0:
            continue
        has = df[col].notna()
        with_ci += int(has.sum())
        without_ci += int((~has).sum())
    print(f"\n[sigma] sigma_model 使用 {used} / 平の σ へ fallback {fell_back}"
          f"  （出荷する行のうち 区間あり {with_ci} / 区間なし {without_ci}）")
    if not fell_back:
        return
    detail = ", ".join(f"{k}={v}" for k, v in SIGMA_FALLBACKS.items()
                       if v and k != "used_sigma_model")
    print(f"[sigma] ERROR: 区間の σ が平の sigma_residual へ落ちた行が {fell_back} 件 ({detail})。"
          " その行の区間は出場機会に追従しておらず広すぎる。出荷してはいけない。")
    raise SystemExit(1)


def _finalize_outputs(hitters, hitters_path, pitchers, pitchers_path) -> None:
    """σ の検査を通してから、書き出す枠だけを書き出す。

    🔴 検査は**打者・投手のどちらが 0 行でも必ず 1 回走る**。片方のブロックの
    中に置くと、そちらが 0 行のときに fail-closed が丸ごと発動せず、もう片方が
    平の σ へ落ちていても rc=0 で通る（`c58feb7` で実際にそうなっていた）。
    「Saved:」は**実際に書き出した後にだけ**印字する（書けていないのに成功した
    と印字すると、上流の取得失敗が CI から見えなくなる）。
    """
    _check_sigma_health([(hitters, "bayes_OPS_lo80"), (pitchers, "bayes_ERA_lo80")])
    # 🔴 年次の走行に「片方だけ」という正常な形は無い。片方が空のまま進むと、
    # その枠は書かれず**出荷済みのもう片方だけが新しくなり、空いた側は前年の
    # CSV が現行として残る**（両方空で塞いだのと同じ失敗の型）。
    # ⚠️ `len(df) == 0` は `predict_*` が 0 行を返した場合だけでなく、行はあった
    # のに `_filter_roster` が全部落とした場合にも起きる。後者では保存先が
    # None にならないので、行数を見ないと**ヘッダだけの CSV で出荷中の予測を
    # 上書きして rc=0** になる（実測 97 バイト・1 行）。
    empty = [label for label, df in (("打者", hitters), ("投手", pitchers)) if len(df) == 0]
    if empty:
        print(f"[sigma] ERROR: {' と '.join(empty)}の枠が空（打者 {len(hitters)} 行 /"
              f" 投手 {len(pitchers)} 行）。上流の取得かロースター絞り込みが失敗している。"
              " 片方だけ書き出すと、空いた側は前年の CSV が現行として残る。")
        raise SystemExit(1)
    # 🔴 検査を全部通してから書き出す。書きながら検査すると、**先に書いた 1 本
    # だけが残って中途半端に更新された data/projections** になる。
    # ⚠️ `to_csv(None)` は例外を出さず CSV 文字列を返すだけなので、保存先が
    # None のまま進むと書かずに「Saved: None」と印字して rc=0 になる。
    for label, path in (("打者", hitters_path), ("投手", pitchers_path)):
        if path is None:
            print(f"[sigma] ERROR: {label}の保存先が決まっていない。")
            raise SystemExit(1)
    for df, path in ((hitters, hitters_path), (pitchers, pitchers_path)):
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"\nSaved: {path}")


def main():
    t0 = time.time()
    for _k in SIGMA_FALLBACKS:
        SIGMA_FALLBACKS[_k] = 0
    print("=" * 60)
    print(f"ベイズ予測 (target: {TARGET_YEAR})")
    print("=" * 60)

    store = PosteriorStore()
    print(f"Posteriors version: {store.version}")

    # 打者
    print(f"\n--- 打者ベイズ予測 ---")
    hitters = predict_hitters(store)
    _hitters_out_path = None
    if len(hitters) > 0:
        hitters = _filter_roster(hitters)
        n_stan = (hitters["method"] != "marcel_only").sum()
        n_bma = (hitters["method"] == "bma_jpn").sum()
        print(f"Total: {len(hitters)} players (Stan補正: {n_stan}, BMA: {n_bma})")

        top = hitters[hitters["PA"] >= 200].sort_values("bayes_OPS", ascending=False).head(20)
        print(f"\nTop 20 by bayes_OPS (PA >= 200):")
        cols = ["player", "team", "PA", "marcel_OPS", "stan_OPS", "bayes_OPS",
                "bayes_OPS_lo80", "bayes_OPS_hi80", "stan_delta", "method"]
        print(top[cols].to_string(index=False))

        # 保存先を決めるだけ。書き出しは σ の検査を通してから（下の共通ブロック）
        _hitters_out_path = OUT_DIR / f"bayes_hitters_{TARGET_YEAR}.csv"
    _log_elapsed("hitter_bayes", t0)

    # 投手
    print(f"\n--- 投手ベイズ予測 ---")
    pitchers = predict_pitchers(store)
    _pitchers_out_path = None
    if len(pitchers) > 0:
        pitchers = _filter_roster(pitchers)
        n_stan = (pitchers["method"] != "marcel_only").sum()
        n_bma = (pitchers["method"] == "bma_jpn").sum()
        print(f"Total: {len(pitchers)} players (Stan補正: {n_stan}, BMA: {n_bma})")

        top = pitchers[pitchers["IP"] >= 50].sort_values("bayes_ERA").head(20)
        print(f"\nTop 20 by bayes_ERA (IP >= 50):")
        cols = ["player", "team", "IP", "marcel_ERA", "stan_ERA", "bayes_ERA",
                "bayes_ERA_lo80", "bayes_ERA_hi80", "stan_delta", "method"]
        print(top[cols].to_string(index=False))

        _pitchers_out_path = OUT_DIR / f"bayes_pitchers_{TARGET_YEAR}.csv"
    _log_elapsed("pitcher_bayes", t0)

    _finalize_outputs(hitters, _hitters_out_path, pitchers, _pitchers_out_path)

    # 外国人打者
    print(f"\n--- 外国人打者ベイズ予測 ---")
    foreign_h = predict_foreign_hitters(store)
    if len(foreign_h) > 0:
        n_v2 = (foreign_h["method"] == "stan_v2").sum()
        n_avg = (foreign_h["method"] == "league_avg").sum()
        print(f"Total: {len(foreign_h)} players (Stan v2: {n_v2}, league_avg: {n_avg})")
        print(foreign_h[["player", "team", "origin_league", "prev_wOBA",
                         "bayes_wOBA", "bayes_OPS", "method"]].to_string(index=False))

        out_path = OUT_DIR / f"foreign_hitters_{TARGET_YEAR}.csv"
        foreign_h.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\nSaved: {out_path}")
    _log_elapsed("foreign_hitter_bayes", t0)

    # 外国人投手
    print(f"\n--- 外国人投手ベイズ予測 ---")
    foreign_p = predict_foreign_pitchers(store)
    if len(foreign_p) > 0:
        n_v2 = (foreign_p["method"] == "stan_v2").sum()
        n_avg = (foreign_p["method"] == "league_avg").sum()
        print(f"Total: {len(foreign_p)} players (Stan v2: {n_v2}, league_avg: {n_avg})")
        print(foreign_p[["player", "team", "origin_league", "prev_ERA",
                         "bayes_ERA", "method"]].to_string(index=False))

        out_path = OUT_DIR / f"foreign_pitchers_{TARGET_YEAR}.csv"
        foreign_p.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\nSaved: {out_path}")
    _log_elapsed("foreign_pitcher_bayes", t0)

    # サマリー
    print(f"\n{'=' * 60}")
    print("ベイズ予測サマリー")
    print(f"{'=' * 60}")
    if len(hitters) > 0:
        stan_h = hitters[hitters["stan_delta"].notna()]
        if len(stan_h) > 0:
            print(f"日本人打者 Stan delta: mean={stan_h['stan_delta'].mean():.5f}, "
                  f"std={stan_h['stan_delta'].std():.5f}, "
                  f"range=[{stan_h['stan_delta'].min():.5f}, {stan_h['stan_delta'].max():.5f}]")
    if len(pitchers) > 0:
        stan_p = pitchers[pitchers["stan_delta"].notna()]
        if len(stan_p) > 0:
            print(f"日本人投手 Stan delta: mean={stan_p['stan_delta'].mean():.4f}, "
                  f"std={stan_p['stan_delta'].std():.4f}, "
                  f"range=[{stan_p['stan_delta'].min():.4f}, {stan_p['stan_delta'].max():.4f}]")
    if len(foreign_h) > 0:
        print(f"外国人打者: {len(foreign_h)} players, mean bayes_OPS={foreign_h['bayes_OPS'].mean():.3f}")
    if len(foreign_p) > 0:
        print(f"外国人投手: {len(foreign_p)} players, mean bayes_ERA={foreign_p['bayes_ERA'].mean():.2f}")
    _log_elapsed("bayes_projection_total", t0)


if __name__ == "__main__":
    main()
