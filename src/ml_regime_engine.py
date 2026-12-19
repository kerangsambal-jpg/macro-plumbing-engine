import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import RobustScaler
from sklearn.mixture import GaussianMixture

RAW_PATH = "data/output/raw_macro_series.csv"
ML_OUTPUT_PATH = "data/output/ml_regime_states.csv"

FEATURES = (
    "Reserves_RRP_to_BankAssets_Pct",
    "SOFR_IORB_Spread_bps",
    "HY_Credit_Spread",
    "VIX_Index",
    "Broad_DXY",
    "UST_10Y"
)

def run_ml_regime_engine():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"File tidak ditemukan: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.sort_values(date_col).dropna(subset=[date_col]).reset_index(drop=True)

    active = [c for c in FEATURES if c in df.columns]
    if len(active) < 3:
        raise ValueError(f"Fitur ML kurang: {active}")

    df_feat = df[[date_col] + active].copy()
    for c in active:
        df_feat[c] = pd.to_numeric(df_feat[c], errors="coerce")
    df_feat = df_feat.ffill().bfill().dropna().reset_index(drop=True)

    X_scaled = RobustScaler().fit_transform(df_feat[active].values)
    n_states = min(4, max(2, len(df_feat) // 25))
    gmm = GaussianMixture(n_components=n_states, covariance_type="full", n_init=10, random_state=42)
    gmm.fit(X_scaled)

    c_ids = gmm.predict(X_scaled)
    c_probs = gmm.predict_proba(X_scaled)

    stress_scores = {}
    for cid in range(n_states):
        mask = (c_ids == cid)
        sub = df_feat.loc[mask, active]
        s = 0.0
        if "VIX_Index" in sub.columns:
            s += (sub["VIX_Index"].mean() - 18.0) / 5.0
        if "HY_Credit_Spread" in sub.columns:
            s += (sub["HY_Credit_Spread"].mean() - 3.5) / 0.8
        if "SOFR_IORB_Spread_bps" in sub.columns:
            s += sub["SOFR_IORB_Spread_bps"].mean() / 3.0
        if "Reserves_RRP_to_BankAssets_Pct" in sub.columns:
            s -= (sub["Reserves_RRP_to_BankAssets_Pct"].mean() - 12.0) / 1.0
        stress_scores[cid] = s

    sorted_cids = sorted(stress_scores.keys(), key=lambda k: stress_scores[k])
    names = (
        "STATE 1: ABUNDANT LIQUIDITY (Ekspansi Tenang)",
        "STATE 2: TIGHTENING EQUILIBRIUM (Ketat Terkendali)",
        "STATE 3: PRE-CRISIS FRICTION (Friksi Pipa & Kredit)",
        "STATE 4: SYSTEMIC LIQUIDITY SHOCK (Krisis Akut)"
    )
    cid_map = {cid: names[min(rank, len(names) - 1)] for rank, cid in enumerate(sorted_cids)}

    df_feat["ML_Cluster_ID"] = c_ids
    df_feat["ML_Regime_Label"] = [cid_map[c] for c in c_ids]
    df_feat["ML_Confidence_Pct"] = np.round(np.max(c_probs, axis=1) * 100.0, 1)

    high_cids = set(sorted_cids[len(sorted_cids) // 2:])
    stress_prob = sum(c_probs[:, cid] for cid in high_cids)
    df_feat["ML_Stress_Regime_Prob_Pct"] = np.round(stress_prob * 100.0, 1)

    prev_lbl = df_feat["ML_Regime_Label"].iloc[-6] if len(df_feat) > 6 else df_feat["ML_Regime_Label"].iloc[0]
    curr_lbl = df_feat["ML_Regime_Label"].iloc[-1]
    df_feat["ML_Regime_Shift"] = f"MUTASI ({prev_lbl} -> {curr_lbl})" if prev_lbl != curr_lbl else f"STABIL DI {curr_lbl}"
    df_feat["Updated_UTC"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    os.makedirs(os.path.dirname(ML_OUTPUT_PATH), exist_ok=True)
    df_feat.to_csv(ML_OUTPUT_PATH, index=False)
    print(f"[OK] Modul 6 ML selesai: {curr_lbl} | Stress Prob: {df_feat['ML_Stress_Regime_Prob_Pct'].iloc[-1]}%")

if __name__ == "__main__":
    run_ml_regime_engine()
