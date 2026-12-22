import os
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np

OUTPUT_DIR = "data/output"
RAW_CSV = os.path.join(OUTPUT_DIR, "raw_macro_series.csv")
FORECAST_CSV = os.path.join(OUTPUT_DIR, "macro_forecast_signals.csv")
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
def build_predictions_from_history():
    records = []
    if not os.path.exists(FORECAST_CSV):
        return records

    df_fc = pd.read_csv(FORECAST_CSV)
    if df_fc.empty:
        return records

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
        for col_name, id_tag, metric_name, horizon in targets:
            if col_name and pd.notna(row[col_name]):
                prob = float(row[col_name])
                prob_norm = prob / 100.0 if prob > 1.0 else prob
                prob_norm = float(np.clip(prob_norm, 0.0, 1.0))
                records.append({
                    "Pred_ID": f"{dt_str}_{id_tag}",
                    "Pred_Date": dt_str,
                    "Seasonality_Tag": s_tag,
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
    if os.path.exists(LEDGER_CSV):
        df_old = pd.read_csv(LEDGER_CSV)
        if "Seasonality_Tag" not in df_old.columns:
            df_old["Seasonality_Tag"] = df_old["Pred_Date"].astype(str).apply(get_seasonality_tag)
        existing_ids = set(df_old["Pred_ID"].astype(str))
        df_add = df_new[~df_new["Pred_ID"].isin(existing_ids)].copy()
        for col in ["Actual_Outcome", "Is_Hit", "Brier_Score", "Audit_Status"]:
            if col not in df_add.columns:
                df_add[col] = np.nan
        df_ledger = pd.concat([df_old, df_add], ignore_index=True)
    else:
        df_ledger = df_new.copy()
        df_ledger["Actual_Outcome"] = np.nan
        df_ledger["Is_Hit"] = np.nan
        df_ledger["Brier_Score"] = np.nan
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
            df_ledger.at[idx, "Actual_Outcome"] = actual
            df_ledger.at[idx, "Is_Hit"] = 1 if pred_dir == actual else 0
            df_ledger.at[idx, "Brier_Score"] = round((prob - actual) ** 2, 4)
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
    print(f"[DONE] Modul 9 Dual-Ledger Audit | Settled: {settled_cnt} | Hit: {hit_rate}% | Ex-YE Hit: {ex_ye_hit}%")

if __name__ == "__main__":
    run_prediction_auditor()
