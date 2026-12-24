import os
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np

OUTPUT_DIR = "data/output"
RAW_CSV = os.path.join(OUTPUT_DIR, "raw_macro_series.csv")
FORECAST_CSV = os.path.join(OUTPUT_DIR, "macro_forecast_signals.csv")
REGIME_CSV = os.path.join(OUTPUT_DIR, "regime_scores_daily.csv")
ML_CSV = os.path.join(OUTPUT_DIR, "ml_regime_states.csv")
LEDGER_CSV = os.path.join(OUTPUT_DIR, "prediction_audit_ledger.csv")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "prediction_audit_summary.csv")

def find_date_col(df):
    for c in ["Date", "date", "DATE", "Unnamed: 0", "index"]:
        if c in df.columns:
            return c
    return df.columns[0]

def find_col(df, keywords):
    for col in df.columns:
        low = str(col).lower()
        for kw in keywords:
            if kw.lower() in low:
                return col
    return None

def get_series_value_on_or_after(df_raw, date_col, val_col, target_date_str):
    if df_raw is None or val_col is None or val_col not in df_raw.columns:
        return None
    sub = df_raw[[date_col, val_col]].dropna().copy()
    if sub.empty:
        return None
    sub = sub[sub[date_col] >= target_date_str]
    if sub.empty:
        return None
    return float(sub.iloc[0][val_col])

def get_seasonality_tag(date_str):
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    if dt.month == 12 and dt.day >= 15 and dt.year <= 2027:
        return "YEAR_END_TURN"
    if datetime(2027, 2, 18) <= dt <= datetime(2027, 3, 15):
        return "DEBT_CEILING_DISTORTION"
    return "NORMAL"

def get_circuit_breaker_dates():
    cb_dates = set()
    if not (os.path.exists(ML_CSV) and os.path.exists(REGIME_CSV)):
        return cb_dates
    try:
        df_ml = pd.read_csv(ML_CSV)
        df_reg = pd.read_csv(REGIME_CSV)
        ml_dt = find_date_col(df_ml)
        reg_dt = find_date_col(df_reg)
        df_ml[ml_dt] = pd.to_datetime(df_ml[ml_dt], errors="coerce").dt.strftime("%Y-%m-%d")
        df_reg[reg_dt] = pd.to_datetime(df_reg[reg_dt], errors="coerce").dt.strftime("%Y-%m-%d")

        res_z_col = find_col(df_ml, ["residual_z", "resz"])
        res_pct_col = find_col(df_reg, ["reserves_rrp", "cadangan"])
        sofr_col = find_col(df_reg, ["sofr_iorb"])

        if res_z_col and (res_pct_col or sofr_col):
            merged = pd.merge(df_ml[[ml_dt, res_z_col]], df_reg, left_on=ml_dt, right_on=reg_dt, how="inner")
            for _, r in merged.iterrows():
                rz = float(r[res_z_col]) if pd.notna(r[res_z_col]) else 0.0
                rp = float(r[res_pct_col]) if (res_pct_col and pd.notna(r[res_pct_col])) else 12.0
                sf = float(r[sofr_col]) if (sofr_col and pd.notna(r[sofr_col])) else 0.0
                if rz <= -2.0 and (rp <= 11.0 or sf >= 8.0):
                    cb_dates.add(str(r[ml_dt]))
    except Exception:
        pass
    return cb_dates
def build_predictions_from_history():
    records = []
    if not os.path.exists(FORECAST_CSV):
        return records

    df_fc = pd.read_csv(FORECAST_CSV)
    if df_fc.empty:
        return records

    cb_dates = get_circuit_breaker_dates()
    date_col = find_date_col(df_fc)
    sp_col = find_col(df_fc, ["sp500", "sp_500", "spx", "equity"])
    fed_col = find_col(df_fc, ["fed", "cut", "rate"])
    pce_col = find_col(df_fc, ["pce", "inflation", "core"])

    num_cols = [c for c in df_fc.columns if c != date_col and pd.api.types.is_numeric_dtype(df_fc[c])]
    if sp_col is None and len(num_cols) >= 1:
        sp_col = num_cols[0]
    if fed_col is None and len(num_cols) >= 2:
        fed_col = num_cols[1]
    if pce_col is None and len(num_cols) >= 3:
        pce_col = num_cols[2]

    df_fc[date_col] = pd.to_datetime(df_fc[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    df_fc = df_fc.dropna(subset=[date_col]).reset_index(drop=True)
    if df_fc.empty:
        return records

    sampled = df_fc.iloc[::5].copy()
    if df_fc.iloc[-1][date_col] not in sampled[date_col].values:
        sampled = pd.concat([sampled, df_fc.iloc[[-1]]], ignore_index=True)

    targets = [
        (sp_col, "SP500_16W", "SP500_UP_16W", 112),
        (fed_col, "FEDCUT_19W", "FED_CUT_19W", 133),
        (pce_col, "PCE_16W", "CORE_PCE_UP_16W", 112),
    ]

    for _, row in sampled.iterrows():
        dt_str = str(row[date_col])
        dt_obj = datetime.strptime(dt_str, "%Y-%m-%d")
        s_tag = get_seasonality_tag(dt_str)
        cb_flag = dt_str in cb_dates
        for col_name, id_tag, metric_name, horizon in targets:
            if col_name and pd.notna(row[col_name]):
                prob = float(row[col_name])
                prob_norm = prob / 100.0 if prob > 1.0 else prob
                prob_norm = float(np.clip(prob_norm, 0.0, 1.0))
                records.append({
                    "Pred_ID": f"{dt_str}_{id_tag}",
                    "Pred_Date": dt_str,
                    "Seasonality_Tag": s_tag,
                    "Circuit_Breaker_Triggered": cb_flag,
                    "Target_Metric": metric_name,
                    "Horizon_Days": horizon,
                    "Eval_Date": (dt_obj + timedelta(days=horizon)).strftime("%Y-%m-%d"),
                    "Pred_Prob": round(prob_norm, 4),
                    "Pred_Direction": 1 if prob_norm >= 0.50 else 0,
                })

    return records
