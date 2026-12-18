import os
import pandas as pd
import numpy as np
from datetime import datetime

RAW_PATH = "data/output/raw_macro_series.csv"
REGIME_PATH = "data/output/regime_scores_daily.csv"
BACKTEST_PATH = "data/output/backtest_lead_lag_results.csv"
OUTPUT_FORECAST_PATH = "data/output/macro_forecast_signals.csv"

MIN_CORR_THRESHOLD = 0.30

def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

def compute_zscore(series, window=52):
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 5:
        return 0.0
    rolling_mean = clean.rolling(window=min(len(clean), window), min_periods=2).mean()
    rolling_std = clean.rolling(window=min(len(clean), window), min_periods=2).std().replace(0, np.nan)
    z = (clean - rolling_mean) / rolling_std
    val = z.iloc[-1]
    return float(val) if pd.notna(val) else 0.0

def find_column_multi(df, keyword_groups):
    for keywords in keyword_groups:
        for col in df.columns:
            col_lower = col.lower()
            if all(k.lower() in col_lower for k in keywords):
                return col
    return None

def load_empirical_weights():
    weights = {
        "liq_to_sp500": 0.48,
        "dxy_to_sp500": -0.32,
        "pce_to_fed": 0.57,
        "sahm_to_fed": -0.39,
    }
    if os.path.exists(BACKTEST_PATH):
        try:
            df_bt = pd.read_csv(BACKTEST_PATH)
            corr_col = find_column_multi(df_bt, [["corr"], ["r_val"], ["pearson"]])
            pair_col = df_bt.columns[0]
            if corr_col:
                for _, row in df_bt.iterrows():
                    pair_txt = str(row[pair_col]).lower()
                    r_val = float(row[corr_col])
                    effective_r = r_val if abs(r_val) >= MIN_CORR_THRESHOLD else 0.0
                    if "liq" in pair_txt and ("sp500" in pair_txt or "s&p" in pair_txt):
                        weights["liq_to_sp500"] = effective_r
                    elif "dxy" in pair_txt and ("sp500" in pair_txt or "s&p" in pair_txt):
                        weights["dxy_to_sp500"] = effective_r
                    elif ("pce" in pair_txt or "cpi" in pair_txt) and "fed" in pair_txt:
                        weights["pce_to_fed"] = effective_r
                    elif "sahm" in pair_txt and "fed" in pair_txt:
                        weights["sahm_to_fed"] = effective_r
        except Exception:
            pass
    return weights

def run_forecasting_engine():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"File tidak ditemukan: {RAW_PATH}")

    w = load_empirical_weights()
    df_raw = pd.read_csv(RAW_PATH)
    date_col = find_column_multi(df_raw, [["date"], ["time"]]) or df_raw.columns[0]
    df_raw[date_col] = pd.to_datetime(df_raw[date_col], errors="coerce")
    df_raw = df_raw.sort_values(date_col).dropna(subset=[date_col]).reset_index(drop=True)

    col_walcl = find_column_multi(df_raw, [["walcl"], ["fed", "asset"], ["balance", "sheet"]])
    col_tga = find_column_multi(df_raw, [["wtregen"], ["tga"], ["treasury", "general"]])
    col_rrp = find_column_multi(df_raw, [["rrpontsyd"], ["rrp"], ["reverse", "repo"]])
    col_reserves = find_column_multi(df_raw, [["wresbal"], ["reserve"]])
    col_bank_assets = find_column_multi(df_raw, [["tlaacbw027sbog"], ["bank", "asset"], ["commercial", "bank"]])
    col_pce = find_column_multi(df_raw, [["pcepilfe"], ["core", "pce"], ["pce"], ["cpiaucsl"], ["core", "cpi"], ["cpi"], ["infl"]])
    col_sahm = find_column_multi(df_raw, [["sahm"]])
    col_dxy = find_column_multi(df_raw, [["dtwexbgs"], ["dxy"], ["dollar"]])
    col_sofr = find_column_multi(df_raw, [["sofr"]])
    col_iorb = find_column_multi(df_raw, [["iorb"], ["ioer"]])
    col_hy = find_column_multi(df_raw, [["bamlh0a0hym2"], ["hy", "spread"], ["high", "yield"]])

    if col_walcl and col_tga and col_rrp:
        df_raw["NET_FED_LIQ"] = (
            pd.to_numeric(df_raw[col_walcl], errors="coerce").ffill()
            - pd.to_numeric(df_raw[col_tga], errors="coerce").ffill()
            - pd.to_numeric(df_raw[col_rrp], errors="coerce").ffill()
        )
    else:
        df_raw["NET_FED_LIQ"] = np.nan

    if col_reserves and col_rrp and col_bank_assets:
        res = pd.to_numeric(df_raw[col_reserves], errors="coerce").ffill()
        rrp = pd.to_numeric(df_raw[col_rrp], errors="coerce").ffill()
        ba = pd.to_numeric(df_raw[col_bank_assets], errors="coerce").ffill()
        ratio = ((res + rrp) / ba) * 100.0
        if ratio.iloc[-1] > 100:
            ratio = ratio / 1000.0
        elif ratio.iloc[-1] < 0.1:
            ratio = ratio * 1000.0
        df_raw["RESERVE_BUFFER_PCT"] = ratio
    else:
        df_raw["RESERVE_BUFFER_PCT"] = 11.40
# ================= AKHIR BAGIAN 1 (LANJUT TEMPEL BAGIAN 2 DI BAWAH BARIS INI) =================
    latest_regime_score = 0.0
    active_regime_label = "NEUTRAL / TRANSITION"
    if os.path.exists(REGIME_PATH):
        df_reg = pd.read_csv(REGIME_PATH)
        if not df_reg.empty:
            score_col = find_column_multi(df_reg, [["score"], ["total"]])
            label_col = find_column_multi(df_reg, [["status"], ["regime"]])
            if score_col:
                latest_regime_score = float(pd.to_numeric(df_reg[score_col], errors="coerce").dropna().iloc[-1])
            if label_col:
                active_regime_label = str(df_reg[label_col].dropna().iloc[-1])

    z_liq = compute_zscore(df_raw["NET_FED_LIQ"].ffill(), window=52)
    z_dxy = compute_zscore(pd.to_numeric(df_raw[col_dxy], errors="coerce").ffill(), window=52) if col_dxy else 0.0

    z_pce = 0.0
    pce_source_label = "N/A"
    if col_pce:
        pce_series = pd.to_numeric(df_raw[col_pce], errors="coerce").ffill().dropna()
        pce_unique = pce_series[pce_series != pce_series.shift(1)]
        if len(pce_unique) >= 13:
            pce_yoy = pce_unique.pct_change(12) * 100.0
            z_pce = compute_zscore(pce_yoy, window=24)
        else:
            z_pce = compute_zscore(pce_unique, window=12)
        pce_source_label = col_pce

    latest_buffer = float(df_raw["RESERVE_BUFFER_PCT"].dropna().iloc[-1]) if not df_raw["RESERVE_BUFFER_PCT"].dropna().empty else 11.40
    latest_sahm = float(pd.to_numeric(df_raw[col_sahm], errors="coerce").dropna().iloc[-1]) if col_sahm and not pd.to_numeric(df_raw[col_sahm], errors="coerce").dropna().empty else -0.03

    sofr_iorb_spread = 0.0
    if col_sofr and col_iorb:
        s_val = pd.to_numeric(df_raw[col_sofr], errors="coerce").dropna()
        i_val = pd.to_numeric(df_raw[col_iorb], errors="coerce").dropna()
        if not s_val.empty and not i_val.empty:
            sofr_iorb_spread = float((s_val.iloc[-1] - i_val.iloc[-1]) * 100.0)

    z_hy = 0.0
    if col_hy:
        hy_series = pd.to_numeric(df_raw[col_hy], errors="coerce").ffill()
        if not hy_series.dropna().empty:
            z_hy = compute_zscore(hy_series, window=52)

    plumbing_veto = -1.5 if latest_buffer <= 11.0 else (-0.5 if latest_buffer <= 11.8 else 0.2)
    credit_veto = -0.8 if z_hy >= 1.5 else 0.0
    sp500_logit = (w["liq_to_sp500"] * z_liq) + (w["dxy_to_sp500"] * z_dxy) + plumbing_veto + credit_veto + (0.15 * np.tanh(latest_regime_score))
    prob_sp500_bull = round(safe_sigmoid(sp500_logit) * 100.0, 1)

    sahm_veto = 2.2 if latest_sahm >= 0.50 else (0.8 if latest_sahm >= 0.40 else -0.3)
    repo_veto = 1.8 if (latest_buffer <= 10.5 or sofr_iorb_spread >= 10.0 or z_hy >= 2.0) else 0.0
    fed_cut_logit = (-w["pce_to_fed"] * z_pce) + (abs(w["sahm_to_fed"]) * sahm_veto) + repo_veto
    prob_fed_cut = round(safe_sigmoid(fed_cut_logit) * 100.0, 1)

    infl_logit = (0.45 * z_pce) + (0.30 * z_liq) - (0.25 * z_dxy)
    prob_infl_up = round(safe_sigmoid(infl_logit) * 100.0, 1)

    if latest_buffer <= 11.0 or sofr_iorb_spread >= 8.0:
        plumbing_alert = "RED ALERT: Ambang Kritis Cadangan <= 11% / Repo Stress (Potensi Intervensi RMP/SRF)"
    elif latest_buffer <= 12.0 or sofr_iorb_spread >= 3.0:
        plumbing_alert = "AMBER WARNING: Penyangga Cadangan Menipis (11%-12%) - Waspada Volatilitas Repo"
    else:
        plumbing_alert = "GREEN NORMAL: Likuiditas Sistemik Memadai (> 12%)"

    run_ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    records = [
        {
            "timestamp_utc": run_ts,
            "target_node": "Simpul B: S&P 500 (Ekuitas AS)",
            "horizon_weeks": 16,
            "bullish_or_up_prob_pct": prob_sp500_bull,
            "bearish_or_down_prob_pct": round(100.0 - prob_sp500_bull, 1),
            "primary_driver": f"Net Fed Liq Z={z_liq:+.2f} (w={w['liq_to_sp500']:+.2f}) | DXY Z={z_dxy:+.2f} (w={w['dxy_to_sp500']:+.2f})",
            "plumbing_guardrail": f"Buffer={latest_buffer:.2f}% | SOFR-IORB={sofr_iorb_spread:+.1f} bps",
            "regime_context": active_regime_label,
            "actionable_signal": "RISK-ON / ACCUMULATE" if prob_sp500_bull >= 60 else ("DEFENSIVE / HEDGE" if prob_sp500_bull <= 42 else "NEUTRAL / SELECTIVE")
        },
        {
            "timestamp_utc": run_ts,
            "target_node": "Simpul C->A: Fed Rate Cut / Pivot",
            "horizon_weeks": 19,
            "bullish_or_up_prob_pct": prob_fed_cut,
            "bearish_or_down_prob_pct": round(100.0 - prob_fed_cut, 1),
            "primary_driver": f"Infl ({pce_source_label}) Z={z_pce:+.2f} (w={w['pce_to_fed']:+.2f}) | US Labor Trigger={latest_sahm:.2f}",
            "plumbing_guardrail": plumbing_alert,
            "regime_context": active_regime_label,
            "actionable_signal": "DOVISH PIVOT / LONG DURATION" if prob_fed_cut >= 60 else ("HIGHER FOR LONGER" if prob_fed_cut <= 40 else "DATA DEPENDENT")
        },
        {
            "timestamp_utc": run_ts,
            "target_node": "Simpul C: Core PCE / Inflasi",
            "horizon_weeks": 16,
            "bullish_or_up_prob_pct": prob_infl_up,
            "bearish_or_down_prob_pct": round(100.0 - prob_infl_up, 1),
            "primary_driver": f"Infl ({pce_source_label}) Z={z_pce:+.2f} | Liquidity Impulse Z={z_liq:+.2f}",
            "plumbing_guardrail": f"Buffer={latest_buffer:.2f}%",
            "regime_context": active_regime_label,
            "actionable_signal": "REFLATION / INFLATION HEDGE" if prob_infl_up >= 58 else "DISINFLATION TREND"
        }
    ]

    df_out = pd.DataFrame(records)
    os.makedirs(os.path.dirname(OUTPUT_FORECAST_PATH), exist_ok=True)
    df_out.to_csv(OUTPUT_FORECAST_PATH, index=False)
    print(f"Modul 3 Forecasting selesai (Inflasi source: {pce_source_label}, Z={z_pce:+.2f})")

if __name__ == "__main__":
    run_forecasting_engine()
