import os
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np

OUTPUT_DIR = "data/output"
RAW_CSV = os.path.join(OUTPUT_DIR, "raw_macro_series.csv")
FORECAST_CSV = os.path.join(OUTPUT_DIR, "macro_forecast_signals.csv")
ML_CSV = os.path.join(OUTPUT_DIR, "ml_regime_states.csv")
LEDGER_CSV = os.path.join(OUTPUT_DIR, "prediction_audit_ledger.csv")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "prediction_audit_summary.csv")

def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    for col in df.columns:
        low = col.lower()
        for c in candidates:
            if c.lower() in low:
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
def build_predictions_from_history():
    records = []
    if not os.path.exists(FORECAST_CSV):
        return records

    df_fc = pd.read_csv(FORECAST_CSV)
    if df_fc.empty:
        return records

    date_col = find_col(df_fc, ["Date", "date", "index"])
    sp_col = find_col(df_fc, ["SP500", "Prob_SP500", "sp500_prob"])
    fed_col = find_col(df_fc, ["Fed", "Rate_Cut", "fed_cut"])
    pce_col = find_col(df_fc, ["PCE", "Core_PCE", "pce_prob"])

    if not date_col:
        return records

    df_fc[date_col] = pd.to_datetime(df_fc[date_col]).dt.strftime("%Y-%m-%d")
    sampled = df_fc.iloc[::5].copy()
    if df_fc.iloc[-1][date_col] not in sampled[date_col].values:
        sampled = pd.concat([sampled, df_fc.iloc[[-1]]], ignore_index=True)

    for _, row in sampled.iterrows():
        dt_str = str(row[date_col])
        dt_obj = datetime.strptime(dt_str, "%Y-%m-%d")

        if sp_col and pd.notna(row[sp_col]):
            prob = float(row[sp_col])
            prob_norm = prob / 100.0 if prob > 1.0 else prob
            records.append({
                "Pred_ID": f"{dt_str}_SP500_16W",
                "Pred_Date": dt_str,
                "Target_Metric": "SP500_UP_16W",
                "Horizon_Days": 112,
                "Eval_Date": (dt_obj + timedelta(days=112)).strftime("%Y-%m-%d"),
                "Pred_Prob": round(prob_norm, 4),
                "Pred_Direction": 1 if prob_norm >= 0.50 else 0,
            })

        if fed_col and pd.notna(row[fed_col]):
            prob = float(row[fed_col])
            prob_norm = prob / 100.0 if prob > 1.0 else prob
            records.append({
                "Pred_ID": f"{dt_str}_FEDCUT_19W",
                "Pred_Date": dt_str,
                "Target_Metric": "FED_CUT_19W",
                "Horizon_Days": 133,
                "Eval_Date": (dt_obj + timedelta(days=133)).strftime("%Y-%m-%d"),
                "Pred_Prob": round(prob_norm, 4),
                "Pred_Direction": 1 if prob_norm >= 0.50 else 0,
            })

        if pce_col and pd.notna(row[pce_col]):
            prob = float(row[pce_col])
            prob_norm = prob / 100.0 if prob > 1.0 else prob
            records.append({
                "Pred_ID": f"{dt_str}_PCE_16W",
                "Pred_Date": dt_str,
                "Target_Metric": "CORE_PCE_UP_16W",
                "Horizon_Days": 112,
                "Eval_Date": (dt_obj + timedelta(days=112)).strftime("%Y-%m-%d"),
                "Pred_Prob": round(prob_norm, 4),
                "Pred_Direction": 1 if prob_norm >= 0.50 else 0,
            })

    return records
def run_prediction_auditor():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    new_preds = build_predictions_from_history()
    if not new_preds:
        print("[WARN] Data forecast tidak ditemukan untuk audit.")
        return

    df_new = pd.DataFrame(new_preds)
    if os.path.exists(LEDGER_CSV):
        df_old = pd.read_csv(LEDGER_CSV)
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
        raw_date_col = find_col(df_raw, ["Date", "date", "index"])
        if raw_date_col:
            df_raw[raw_date_col] = pd.to_datetime(df_raw[raw_date_col]).dt.strftime("%Y-%m-%d")
            df_raw = df_raw.sort_values(raw_date_col).reset_index(drop=True)
        sp_val_col = find_col(df_raw, ["SP500"])
        fed_val_col = find_col(df_raw, ["DFEDTARU", "FEDFUNDS", "DFF"])
        pce_val_col = find_col(df_raw, ["PCEPILFE"])

    for idx, row in df_ledger.iterrows():
        if str(row.get("Audit_Status", "")) == "SETTLED":
            continue
        eval_dt = str(row["Eval_Date"])
        if eval_dt > today_str or df_raw is None or raw_date_col is None:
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
            if metric == "FED_CUT_19W":
                actual = 1 if v1 < v0 else 0
            else:
                actual = 1 if v1 > v0 else 0

            prob = float(row["Pred_Prob"])
            pred_dir = int(row["Pred_Direction"])
            is_hit = 1 if pred_dir == actual else 0
            brier = round((prob - actual) ** 2, 4)

            df_ledger.at[idx, "Actual_Outcome"] = actual
            df_ledger.at[idx, "Is_Hit"] = is_hit
            df_ledger.at[idx, "Brier_Score"] = brier
            df_ledger.at[idx, "Audit_Status"] = "SETTLED"

    df_ledger.to_csv(LEDGER_CSV, index=False)

    settled = df_ledger[df_ledger["Audit_Status"] == "SETTLED"].copy()
    pending_cnt = int((df_ledger["Audit_Status"] != "SETTLED").sum())

    if not settled.empty:
        hit_rate = round(float(settled["Is_Hit"].mean()) * 100.0, 1)
        avg_brier = round(float(settled["Brier_Score"].mean()), 4)
        settled_cnt = int(len(settled))
    else:
        hit_rate, avg_brier, settled_cnt = 0.0, 0.0, 0

    if settled_cnt == 0:
        health = "WARMING UP (Menunggu Jatuh Tempo Horizon 16W-19W)"
    elif hit_rate >= 62.0 and avg_brier <= 0.23:
        health = "OPTIMAL CALIBRATION (Bobot Empiris Tervalidasi)"
    elif hit_rate >= 52.0:
        health = "MODERATE / STABLE (Akurasi Positif, Pantau Drift)"
    else:
        health = "DRIFT ALERT (Perlu Kalibrasi Ulang Bobot Backtest)"

    summary_row = [{
        "Audit_Date": today_str,
        "Total_Predictions": int(len(df_ledger)),
        "Settled_Count": settled_cnt,
        "Pending_Count": pending_cnt,
        "Overall_Hit_Rate_Pct": hit_rate,
        "Mean_Brier_Score": avg_brier,
        "Model_Health_Status": health,
    }]
    pd.DataFrame(summary_row).to_csv(SUMMARY_CSV, index=False)
    print(f"[DONE] Modul 9 Audit | Settled: {settled_cnt} | Hit Rate: {hit_rate}% | Brier: {avg_brier}")

if __name__ == "__main__":
    run_prediction_auditor()
