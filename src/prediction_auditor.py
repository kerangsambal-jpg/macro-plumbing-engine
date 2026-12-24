import json
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

OUTPUT_DIR = "data/output"
RAW_CSV = os.path.join(OUTPUT_DIR, "raw_macro_series.csv")
FORECAST_CSV = os.path.join(OUTPUT_DIR, "macro_forecast_signals.csv")
REGIME_CSV = os.path.join(OUTPUT_DIR, "regime_scores_daily.csv")
ML_CSV = os.path.join(OUTPUT_DIR, "ml_regime_states.csv")
ID_CURVE_JSON = "data/config/indonesia_curve.json"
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
def evaluate_reentry_gate(latest_date_str):
    s_tag = get_seasonality_tag(latest_date_str)
    if s_tag == "DEBT_CEILING_DISTORTION":
        return "LOCKED_2Y_5Y_TGA_DISTORTION"
    if s_tag == "YEAR_END_TURN":
        return "LOCKED_2Y_5Y_YEAR_END"
    reserves_pct = 0.0
    if os.path.exists(REGIME_CSV):
        try:
            df_reg = pd.read_csv(REGIME_CSV)
            res_col = find_col(df_reg, ["reserves_rrp", "cadangan"])
            if res_col and not df_reg.empty:
                val = df_reg[res_col].dropna()
                if not val.empty:
                    reserves_pct = float(val.iloc[-1])
        except Exception:
            pass
    sbn_steep = False
    if os.path.exists(ID_CURVE_JSON):
        try:
            with open(ID_CURVE_JSON, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            y20 = float(cfg.get("sbn_20y", 0.0))
            y5 = float(cfg.get("sbn_5y", 0.0))
            if y20 > 0 and y5 > 0 and (y20 - y5) > 0:
                sbn_steep = True
        except Exception:
            pass
    if reserves_pct > 11.5 and sbn_steep:
        return "UNLOCKED_10Y_20Y"
    return "LOCKED_2Y_5Y"

def run_audit():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    records = build_predictions_from_history()
    if not records:
        return
    df_ledger = pd.DataFrame(records)
    df_raw = None
    raw_dt_col = None
    if os.path.exists(RAW_CSV):
        df_raw = pd.read_csv(RAW_CSV)
        raw_dt_col = find_date_col(df_raw)
        df_raw[raw_dt_col] = pd.to_datetime(df_raw[raw_dt_col], errors="coerce").dt.strftime("%Y-%m-%d")
        df_raw = df_raw.dropna(subset=[raw_dt_col]).sort_values(raw_dt_col).reset_index(drop=True)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    metric_map = {
        "SP500_UP_16W": find_col(df_raw, ["sp500", "spx", "sp_500"]) if df_raw is not None else None,
        "FED_CUT_19W": find_col(df_raw, ["fedfunds", "dff", "sofr"]) if df_raw is not None else None,
        "CORE_PCE_UP_16W": find_col(df_raw, ["pcepilfe", "core_pce", "pce"]) if df_raw is not None else None,
    }
    actual_dir, is_hit, brier_list, status_list = [], [], [], []
    for _, r in df_ledger.iterrows():
        eval_dt = r["Eval_Date"]
        col_v = metric_map.get(r["Target_Metric"])
        if eval_dt > today_str or df_raw is None or col_v is None:
            actual_dir.append(np.nan)
            is_hit.append(np.nan)
            brier_list.append(np.nan)
            status_list.append("PENDING")
            continue
        v0 = get_series_value_on_or_after(df_raw, raw_dt_col, col_v, r["Pred_Date"])
        v1 = get_series_value_on_or_after(df_raw, raw_dt_col, col_v, eval_dt)
        if v0 is None or v1 is None:
            actual_dir.append(np.nan)
            is_hit.append(np.nan)
            brier_list.append(np.nan)
            status_list.append("PENDING")
            continue
        act = 1 if (v1 < v0 if r["Target_Metric"] == "FED_CUT_19W" else v1 > v0) else 0
        hit = 1 if act == r["Pred_Direction"] else 0
        brier = round((r["Pred_Prob"] - act) ** 2, 4)
        actual_dir.append(act)
        is_hit.append(hit)
        brier_list.append(brier)
        status_list.append("RESOLVED")
    df_ledger["Actual_Direction"] = actual_dir
    df_ledger["Hit"] = is_hit
    df_ledger["Brier_Score"] = brier_list
    df_ledger["Status"] = status_list
    df_ledger.to_csv(LEDGER_CSV, index=False)
    latest_dt = str(df_ledger["Pred_Date"].iloc[-1])
    gate_status = evaluate_reentry_gate(latest_dt)
    clean_df = df_ledger[(df_ledger["Status"] == "RESOLVED") & (df_ledger["Seasonality_Tag"] == "NORMAL") & (~df_ledger["Circuit_Breaker_Triggered"])]
    all_res = df_ledger[df_ledger["Status"] == "RESOLVED"]
    overall_hr = round(float(all_res["Hit"].mean()) * 100.0, 2) if not all_res.empty else 0.0
    clean_hr = round(float(clean_df["Hit"].mean()) * 100.0, 2) if not clean_df.empty else 0.0
    overall_brier = round(float(all_res["Brier_Score"].mean()), 4) if not all_res.empty else np.nan
    clean_brier = round(float(clean_df["Brier_Score"].mean()), 4) if not clean_df.empty else np.nan
    summary = pd.DataFrame([{
        "Updated_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "Latest_Pred_Date": latest_dt,
        "Active_Seasonality_Tag": get_seasonality_tag(latest_dt),
        "Seasonality_Tag": get_seasonality_tag(latest_dt),
        "Reentry_Gate_Status": gate_status,
        "Model_Health_Status": "OPTIMAL" if clean_hr >= 60.0 else "CALIBRATING",
        "Standard_Hurdle_Bps": 25.0,
        "Stressed_1_5x_Hurdle_Bps": 37.5,
        "total_predictions": int(len(df_ledger)),
        "settled_count": int(len(all_res)),
        "pending_count": int((df_ledger["Status"] == "PENDING").sum()),
        "Total_Predictions": int(len(df_ledger)),
        "Settled_Count": int(len(all_res)),
        "Pending_Count": int((df_ledger["Status"] == "PENDING").sum()),
        "Overall_Hit_Rate_Pct": overall_hr,
        "Clean_Hit_Rate_Pct": clean_hr,
        "Clean_Hit_Rate": round(clean_hr / 100.0, 4),
        "All_Hit_Rate": round(overall_hr / 100.0, 4),
        "Overall_Brier": overall_brier,
        "Clean_Brier": clean_brier,
        "Mean_Brier_Score": overall_brier,
        "Clean_Brier_Score": clean_brier,
        "Circuit_Breaker_Count": int(df_ledger["Circuit_Breaker_Triggered"].sum()),
    }])
    summary.to_csv(SUMMARY_CSV, index=False)

def main():
    run_audit()

if __name__ == "__main__":
    main()
