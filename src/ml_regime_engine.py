import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import RobustScaler
from sklearn.mixture import GaussianMixture

RAW_PATH = "data/output/raw_macro_series.csv"
ML_OUTPUT_PATH = "data/output/ml_regime_states.csv"

FEATURE_CANDIDATES = (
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

    active_features = [col for col in FEATURE_CANDIDATES if col in df.columns]
    if len(active_features) < 3:
        raise ValueError(f"Fitur ML tidak mencukupi. Ditemukan: {active_features}")

    df_feat = df[[date_col] + active_features].copy()
    for col in active_features:
        df_feat[col] = pd.to_numeric(df_feat[col], errors="coerce")
    df_feat = df_feat.ffill().bfill().dropna().reset_index(drop=True)

    X_raw = df_feat[active_features].values
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_raw)

    n_states = min(4, max(2, len(df_feat) // 25))
    gmm = GaussianMixture(
        n_components=n_states,
        covariance_type="full",
        n_init=10,
        random_state=42
    )
    gmm.fit(X_scaled)

    cluster_ids = gmm.predict(X_scaled)
    cluster_probs = gmm.predict_proba(X_scaled)
# ================= AKHIR BAGIAN 1 (LANJUT TEMPEL BAGIAN 2 DI BAWAH BARIS INI) =================
import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import RobustScaler
from sklearn.mixture import GaussianMixture

RAW_PATH = "data/output/raw_macro_series.csv"
ML_OUTPUT_PATH = "data/output/ml_regime_states.csv"

FEATURE_CANDIDATES = (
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

    active_features = [col for col in FEATURE_CANDIDATES if col in df.columns]
    if len(active_features) < 3:
        raise ValueError(f"Fitur ML tidak mencukupi. Ditemukan: {active_features}")

    df_feat = df[[date_col] + active_features].copy()
    for col in active_features:
        df_feat[col] = pd.to_numeric(df_feat[col], errors="coerce")
    df_feat = df_feat.ffill().bfill().dropna().reset_index(drop=True)

    X_raw = df_feat[active_features].values
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_raw)

    n_states = min(4, max(2, len(df_feat) // 25))
    gmm = GaussianMixture(
        n_components=n_states,
        covariance_type="full",
        n_init=10,
        random_state=42
    )
    gmm.fit(X_scaled)

    cluster_ids = gmm.predict(X_scaled)
    cluster_probs = gmm.predict_proba(X_scaled)
# ================= AKHIR BAGIAN 1 (LANJUT TEMPEL BAGIAN 2 DI BAWAH BARIS INI) =================
