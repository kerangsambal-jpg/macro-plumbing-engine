import os
import sys
import requests
import pandas as pd
import numpy as np
from datetime import datetime

FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

OUTPUT_DIR = "data/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Seri Historis 12 Tahun (2014 - 2026) untuk Validasi Rantai A -> B -> C -> A
BACKTEST_SERIES = {
    # Simpul A (Pipa Moneter)
    "WALCL": "Fed_Total_Assets",
    "WTREGEN": "TGA_Balance",
    "RRPONTSYD": "ON_RRP_Balance",
    "WRESBAL": "Bank_Reserves",
    "TLAACBW027SBOG": "Total_Bank_Assets",
    "SOFR": "SOFR_Rate",
    "IORB": "IORB_Rate",
    # Simpul B (Harga Aset Inti)
    "SP500": "SP500_Index",
    "DGS10": "UST_10Y",
    "T10Y2Y": "Curve_2s10s",
    "DTWEXBGS": "Broad_DXY",
    "VIXCLS": "VIX_Index",
    "BAA": "Moodys_Baa_Yield",
    # Simpul C (Ekonomi Makro Riil & Feedback Policy)
    "NFCI": "Chicago_Fed_NFCI",
    "DCOILWTICO": "WTI_Crude_Oil",
    "CPIAUCSL": "Headline_CPI",
    "PCEPILFE": "Core_PCE",
    "UNRATE": "Unemployment_Rate",
    "SAHMREALTIME": "Sahm_Rule",
    "EFFR": "Fed_Funds_Rate"
}

def fetch_fred_history(series_id, start_date="2014-01-01"):
    if not FRED_API_KEY:
        raise ValueError("FRED_API_KEY kosong!")
    endpoint = "https://" + "api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": start_date
    }
    resp = requests.get(endpoint, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json().get("observations", [])
    df = pd.DataFrame(data)
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.set_index("date")["value"].dropna()

def send_telegram_summary(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = "https://" + f"api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"}, timeout=15)
    except Exception as e:
        print(f"[ERR] Telegram: {e}")

def compute_optimal_lead_lag(df_weekly, x_col, y_col, max_lag_weeks=36):
    """
    Mengukur korelasi silang (Cross-Correlation) saat X mendahului Y sebesar k minggu (k = 0 s.d. 36 minggu).
    """
    best_lag = 0
    best_corr = 0.0
    for lag in range(0, max_lag_weeks + 1):
        shifted_x = df_weekly[x_col].shift(lag)
        valid = pd.concat([shifted_x, df_weekly[y_col]], axis=1).dropna()
        if len(valid) > 50:
            corr = valid.iloc[:, 0].corr(valid.iloc[:, 1])
            if abs(corr) > abs(best_corr):
                best_corr = corr
                best_lag = lag
    return best_lag, round(best_corr, 3)

def main():
    print("Memulai Backtesting Historis 12 Tahun (2014 - 2026)...")
    raw_dict = {}
    for code, name in BACKTEST_SERIES.items():
        try:
            s = fetch_fred_history(code, "2014-01-01")
            if not s.empty:
                raw_dict[name] = s
                print(f"  [OK] {code} -> {name} ({len(s)} obs)")
        except Exception as e:
            print(f"  [ERR] {code}: {e}")

    if not raw_dict:
        sys.exit(1)

    # Resample ke frekuensi Mingguan (Setiap Rabu / W-WED agar selaras rilis H.4.1 The Fed)
    df = pd.DataFrame(raw_dict).sort_index().ffill().bfill()
    df_w = df.resample("W-WED").last().ffill().bfill()

    # Hitung Variabel Komposit Utama
    tga_b = np.where(df_w["TGA_Balance"] > 10000, df_w["TGA_Balance"] / 1000.0, df_w["TGA_Balance"])
    rrp_b = np.where(df_w["ON_RRP_Balance"] > 10000, df_w["ON_RRP_Balance"] / 1000.0, df_w["ON_RRP_Balance"])

    df_w["Net_Fed_Liquidity_B"] = (df_w["Fed_Total_Assets"] / 1000.0) - tga_b - rrp_b
    df_w["Net_Liq_YoY_Pct"] = df_w["Net_Fed_Liquidity_B"].pct_change(52) * 100.0
    df_w["Reserves_RRP_Pct"] = (((df_w["Bank_Reserves"] / 1000.0) + rrp_b) / df_w["Total_Bank_Assets"]) * 100.0
    df_w["Credit_Spread_Baa_UST"] = df_w["Moodys_Baa_Yield"] - df_w["UST_10Y"]

    # Transformasi Target Simpul B & C ke Perubahan YoY agar Stasioner
    df_w["SP500_YoY_Pct"] = df_w["SP500_Index"].pct_change(52) * 100.0
    df_w["DXY_YoY_Pct"] = df_w["Broad_DXY"].pct_change(52) * 100.0
    df_w["CPI_YoY_Pct"] = df_w["Headline_CPI"].pct_change(52) * 100.0
    df_w["Core_PCE_YoY_Pct"] = df_w["Core_PCE"].pct_change(52) * 100.0
    df_w["WTI_YoY_Pct"] = df_w["WTI_Crude_Oil"].pct_change(52) * 100.0
    df_w["Fed_Funds_Chg_6M"] = df_w["Fed_Funds_Rate"].diff(26)

    # Uji 8 Rantai Kausalitas Utama (A -> B, B -> C, dan C -> A)
    causal_pairs = [
        ("A -> B", "Net_Liq_YoY_Pct", "SP500_YoY_Pct", "Net Fed Liquidity YoY -> S&P 500 YoY"),
        ("A -> B", "Net_Liq_YoY_Pct", "DXY_YoY_Pct", "Net Fed Liquidity YoY -> Broad DXY YoY"),
        ("A -> B", "Reserves_RRP_Pct", "Credit_Spread_Baa_UST", "Rasio Cadangan Bank -> Credit Spread Baa-UST"),
        ("B -> C", "Chicago_Fed_NFCI", "Unemployment_Rate", "Chicago Fed NFCI -> Tingkat Pengangguran AS"),
        ("B -> C", "Curve_2s10s", "Sahm_Rule", "Kurva Yield 2s10s -> Pemicu Resesi Sahm Rule"),
        ("C -> C", "WTI_YoY_Pct", "CPI_YoY_Pct", "Harga Minyak WTI YoY -> Inflasi Headline CPI YoY"),
        ("C -> A", "Core_PCE_YoY_Pct", "Fed_Funds_Chg_6M", "Inflasi Core PCE YoY -> Perubahan Fed Rate (6B)"),
        ("C -> A", "Sahm_Rule", "Fed_Funds_Chg_6M", "Sahm Rule Resesi -> Pemangkasan Fed Rate (6B)")
    ]

    results = []
    for chain, x_col, y_col, desc in causal_pairs:
        lag_w, corr = compute_optimal_lead_lag(df_w, x_col, y_col, max_lag_weeks=36)
        results.append({
            "Rantai": chain,
            "Mekanisme": desc,
            "Optimal_Lead_Weeks": lag_w,
            "Optimal_Lead_Months": round(lag_w / 4.33, 1),
            "Max_Correlation": corr,
            "Kekuatan_Sinyal": "Kuat" if abs(corr) >= 0.50 else ("Moderat" if abs(corr) >= 0.30 else "Lemah")
        })

    df_res = pd.DataFrame(results)
    out_csv = os.path.join(OUTPUT_DIR, "backtest_lead_lag_results.csv")
    df_res.to_csv(out_csv, index=False)

    # Validasi Historis Pada 4 Titik Krisis Nyata
    stress_dates = {
        "Krisis Repo Sept 2019": "2019-09-18",
        "Guncangan COVID Mar 2020": "2020-03-18",
        "Puncak Pengetatan Okt 2022": "2022-10-19",
        "Transisi Likuiditas 2026": str(df_w.index[-1])[:10]
    }
    stress_lines = []
    for label, dt in stress_dates.items():
        idx = df_w.index.get_indexer([pd.to_datetime(dt)], method="nearest")[0]
        row = df_w.iloc[idx]
        stress_lines.append(
            f"• *{label}* ({str(df_w.index[idx])[:10]}): Cadangan `{row['Reserves_RRP_Pct']:.1f}%` | NFCI `{row['Chicago_Fed_NFCI']:+.2f}` | FedRate `{row['Fed_Funds_Rate']:.2f}%`"
        )

    # Susun Laporan Ringkas ke Telegram
    lead_lines = [
        f"• *{r['Rantai']}* ({r['Mekanisme']}): Lead *{r['Optimal_Lead_Weeks']} mgg* (~{r['Optimal_Lead_Months']} bln) | Korelasi `{r['Max_Correlation']:+.2f}` ({r['Kekuatan_Sinyal']})"
        for _, r in df_res.iterrows()
    ]

    msg = (
        f"🧪 *HASIL BACKTESTING HISTORIS 12 TAHUN (2014–2026)*\n\n"
        f"📈 *VALIDASI LEAD-LAG RANTAI A -> B -> C -> A:*\n" + "\n".join(lead_lines) + "\n\n"
        f"🧭 *REKAM JEJAK TITIK KRITIS HISTORIS:*\n" + "\n".join(stress_lines)
    )
    print(msg)
    send_telegram_summary(msg)

if __name__ == "__main__":
    main()
