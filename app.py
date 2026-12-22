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
        (sp_col, "SP500_16W", "SP500_UP_16W", 112, "CROSS_CURRENCY"),
        (fed_col, "FEDCUT_19W", "FED_CUT_19W", 133, "DOMESTIC_ONLY"),
        (pce_col, "PCE_16W", "CORE_PCE_UP_16W", 112, "DOMESTIC_ONLY"),
    ]

    for _, row in sampled.iterrows():
        dt_str = str(row[date_col])
        dt_obj = datetime.strptime(dt_str, "%Y-%m-%d")
        s_tag = get_seasonality_tag(dt_str)
        cb_flag = dt_str in cb_dates
        for col_name, id_tag, metric_name, horizon, scope in targets:
            if col_name and pd.notna(row[col_name]):
                prob = float(row[col_name])
                prob_norm = prob / 100.0 if prob > 1.0 else prob
                prob_norm = float(np.clip(prob_norm, 0.0, 1.0))
                std_hurdle = 32.5 if scope == "CROSS_CURRENCY" else 20.0
                stress_mult = 1.5 if s_tag == "YEAR_END_TURN" else 1.0
                records.append({
                    "Pred_ID": f"{dt_str}_{id_tag}",
                    "Pred_Date": dt_str,
                    "Seasonality_Tag": s_tag,
                    "Circuit_Breaker_Triggered": cb_flag,
                    "Reentry_Gate_Status": "LOCKED_2Y_5Y",
                    "Rotation_Scope": scope,
                    "Standard_Hurdle_Bps": std_hurdle,
                    "Stressed_1_5x_Hurdle_Bps": round(std_hurdle * stress_mult, 1),
                    "Target_Metric": metric_name,
                    "Horizon_Days": horizon,
                    "Eval_Date": (dt_obj + timedelta(days=horizon)).strftime("%Y-%m-%d"),
                    "Pred_Prob": round(prob_norm, 4),
                    "Pred_Direction": 1 if prob_norm >= 0.50 else 0,
                })

    return records
def run_prediction_auditor():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    new_preds = build_predictions_from_history()
    if not new_preds:
        pd.DataFrame([{
            "Audit_Date": today_str,
            "Total_Predictions": 0,
            "Settled_Count": 0,
            "Pending_Count": 0,
            "Overall_Hit_Rate_Pct": 0.0,
            "Ex_YearEnd_Hit_Rate_Pct": 0.0,
            "Mean_Brier_Score": 0.0,
            "Model_Health_Status": "INITIALIZING (Menunggu Siklus Forecast)",
        }]).to_csv(SUMMARY_CSV, index=False)
        return

    df_new = pd.DataFrame(new_preds)
    extra_cols = [
        "Actual_Outcome", "Is_Hit", "Brier_Score",
        "Gross_Drawdown_Saved_Bps", "Net_Alpha_Vs_1B_Bps",
        "Stressed_1_5x_Net_Alpha_Bps", "Beat_Friction_Hurdle", "Audit_Status"
    ]

    if os.path.exists(LEDGER_CSV):
        df_old = pd.read_csv(LEDGER_CSV)
        for col in df_new.columns:
            if col not in df_old.columns:
                df_old[col] = df_new[col].iloc[0]
        existing_ids = set(df_old["Pred_ID"].astype(str))
        df_add = df_new[~df_new["Pred_ID"].isin(existing_ids)].copy()
        for col in extra_cols:
            if col not in df_add.columns:
                df_add[col] = np.nan
            if col not in df_old.columns:
                df_old[col] = np.nan
        df_ledger = pd.concat([df_old, df_add], ignore_index=True)
    else:
        df_ledger = df_new.copy()
        for col in extra_cols:
            df_ledger[col] = np.nan
        df_ledger["Audit_Status"] = "PENDING"

    df_raw = None
    raw_date_col, sp_val_col, fed_val_col, pce_val_col = None, None, None, None
    if os.path.exists(RAW_CSV):
        df_raw = pd.read_csv(RAW_CSV)
        raw_date_col = find_date_col(df_raw)
        df_raw[raw_date_col] = pd.to_datetime(df_raw[raw_date_col], errors="coerce").dt.strftime("%Y-%m-%d")
        df_raw = df_raw.dropna(subset=[raw_date_col]).sort_values(raw_date_col).reset_index(drop=True)
        sp_val_col = find_col(df_raw, ["sp500"])
        fed_val_col = find_col(df_raw, ["dfedtaru", "fedfunds", "dff"])
        pce_val_col = find_col(df_raw, ["pcepilfe"])

    for idx, row in df_ledger.iterrows():
        if str(row.get("Audit_Status", "")) == "SETTLED":
            continue
        eval_dt = str(row["Eval_Date"])
        if eval_dt > today_str or df_raw is None:
            df_ledger.at[idx, "Audit_Status"] = "PENDING"
            continue

        metric = str(row["Target_Metric"])
        p_dt = str(row["Pred_Date"])
        col_map = {
            "SP500_UP_16W": sp_val_col,
            "FED_CUT_19W": fed_val_col,
            "CORE_PCE_UP_16W": pce_val_col,
        }
        target_col = col_map.get(metric)
        v0 = get_series_value_on_or_after(df_raw, raw_date_col, target_col, p_dt)
        v1 = get_series_value_on_or_after(df_raw, raw_date_col, target_col, eval_dt)

        if v0 is not None and v1 is not None:
            actual = (1 if v1 < v0 else 0) if metric == "FED_CUT_19W" else (1 if v1 > v0 else 0)
            prob = float(row["Pred_Prob"])
            pred_dir = int(row["Pred_Direction"])
            is_hit = 1 if pred_dir == actual else 0
            gross_bps = round(abs((v1 - v0) / v0) * 10000.0, 1) if (is_hit == 1 and v0 != 0) else 0.0
            std_h = float(row.get("Standard_Hurdle_Bps", 20.0))
            str_h = float(row.get("Stressed_1_5x_Hurdle_Bps", 30.0))
            net_std = round(gross_bps - std_h, 1)
            net_str = round(gross_bps - str_h, 1)

            df_ledger.at[idx, "Actual_Outcome"] = actual
            df_ledger.at[idx, "Is_Hit"] = is_hit
            df_ledger.at[idx, "Brier_Score"] = round((prob - actual) ** 2, 4)
            df_ledger.at[idx, "Gross_Drawdown_Saved_Bps"] = gross_bps
            df_ledger.at[idx, "Net_Alpha_Vs_1B_Bps"] = net_std
            df_ledger.at[idx, "Stressed_1_5x_Net_Alpha_Bps"] = net_str
            df_ledger.at[idx, "Beat_Friction_Hurdle"] = bool(net_std > 0 and net_str > 0)
            df_ledger.at[idx, "Audit_Status"] = "SETTLED"

    df_ledger.to_csv(LEDGER_CSV, index=False)

    settled = df_ledger[df_ledger["Audit_Status"] == "SETTLED"].copy()
    pending_cnt = int((df_ledger["Audit_Status"] != "SETTLED").sum())

    if not settled.empty:
        hit_rate = round(float(settled["Is_Hit"].mean()) * 100.0, 1)
        avg_brier = round(float(settled["Brier_Score"].mean()), 4)
        settled_cnt = int(len(settled))
        normal_settled = settled[settled["Seasonality_Tag"] == "NORMAL"]
        ex_ye_hit = round(float(normal_settled["Is_Hit"].mean()) * 100.0, 1) if not normal_settled.empty else hit_rate
    else:
        hit_rate, ex_ye_hit, avg_brier, settled_cnt = 0.0, 0.0, 0.0, 0

    if settled_cnt == 0:
        health = "WARMING UP (Menunggu Jatuh Tempo Horizon 16W-19W)"
    elif hit_rate >= 62.0 and avg_brier <= 0.23:
        health = "OPTIMAL CALIBRATION (Bobot Empiris Tervalidasi)"
    elif hit_rate >= 52.0:
        health = "MODERATE / STABLE (Akurasi Positif, Pantau Drift)"
    else:
        health = "DRIFT ALERT (Perlu Kalibrasi Ulang Bobot Backtest)"

    pd.DataFrame([{
        "Audit_Date": today_str,
        "Total_Predictions": int(len(df_ledger)),
        "Settled_Count": settled_cnt,
        "Pending_Count": pending_cnt,
        "Overall_Hit_Rate_Pct": hit_rate,
        "Ex_YearEnd_Hit_Rate_Pct": ex_ye_hit,
        "Mean_Brier_Score": avg_brier,
        "Model_Health_Status": health,
    }]).to_csv(SUMMARY_CSV, index=False)
    print(f"[DONE] Modul 9 Dual-Layer Friction Audit | Settled: {settled_cnt} | Hit: {hit_rate}% | Ex-YE: {ex_ye_hit}%")

if __name__ == "__main__":
    run_prediction_auditor()
