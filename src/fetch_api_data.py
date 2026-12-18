import os
import sys
import requests
import pandas as pd
from datetime import datetime, timedelta

FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()
OUTPUT_DIR = "data/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FRED_SERIES = {
    "WALCL": "Fed_Total_Assets",
    "WTREGEN": "TGA_Balance",
    "RRPONTSYD": "ON_RRP_Balance",
    "WRESBAL": "Bank_Reserves",
    "WLRRAL": "FIMA_Foreign_RRP",
    "WLCFLPCL": "Discount_Window_Loans",
    "TLAACBW027SBOG": "Total_Bank_Assets",
    "SOFR": "SOFR_Rate",
    "IORB": "IORB_Rate",
    "EFFR": "EFFR_Rate",
    "TGCRRATE": "TGCR_Rate",
    "DCPF1M": "CP_1M_Rate",
    "DGS2": "UST_2Y",
    "DGS10": "UST_10Y",
    "DGS30": "UST_30Y",
    "T10Y2Y": "Curve_2s10s",
    "ACMTP10": "Term_Premium_10Y",
    "DFII10": "TIPS_Real_Yield_10Y",
    "DTB3": "TBill_3M",
    "BAMLH0A0HYM2": "HY_Credit_Spread",
    "BAMLC0A0CM": "IG_Credit_Spread",
    "SP500": "SP500_Index",
    "NASDAQ100": "Nasdaq100_Index",
    "VIXCLS": "VIX_Index",
    "DTWEXBGS": "Broad_DXY",
    "DEXUSEU": "EUR_USD",
    "DEXJPUS": "USD_JPY",
    "IRLTLT01JPM156N": "JGB_10Y",
    "CBBTCUSD": "Bitcoin_USD",
    "NFCI": "Chicago_Fed_NFCI",
    "SAHMREALTIME": "Sahm_Rule_Indicator",
    "UNRATE": "Unemployment_Rate",
    "PAYEMS": "NonFarm_Payrolls",
    "JTSJOL": "JOLTS_Openings",
    "MORTGAGE30US": "Mortgage_30Y_Rate",
    "PCEPILFE": "Core_PCE_Index",
    "CPIAUCSL": "Headline_CPI_Index",
    "DCOILWTICO": "WTI_Crude_Oil",
    "PCOPPUSDM": "Copper_Price_Global",
    "DEXUSAL": "AUD_USD",
    "DSPIC96": "Real_Disposable_Income"
}

OFR_SERIES = {
    "REPO-FICC_SPON_TV-P": "OFR_FICC_Sponsored_Vol",
    "REPO-GCF_TV_TOT-P": "OFR_GCF_Repo_Vol",
    "REPO-TRI_TV_TOT-P": "OFR_Triparty_Repo_Vol",
    "REPO-FICC_DVP_TV-P": "OFR_FICC_DVP_Vol"
}

def fetch_fred_series(series_id, start_date):
    if not FRED_API_KEY:
        raise ValueError("FRED_API_KEY kosong! Cek GitHub Secrets -> FRED_API_KEY.")
    endpoint = "https://" + "api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": start_date
    }
    resp = requests.get(endpoint, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json().get("observations", [])
    df = pd.DataFrame(data)
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.set_index("date")["value"].dropna()

def fetch_ofr_series(mnemonic, start_date):
    endpoint = "https://" + "data.financialresearch.gov/v1/series/timeseries"
    params = {
        "mnemonic": mnemonic,
        "start_date": start_date
    }
    try:
        resp = requests.get(endpoint, params=params, timeout=20)
        resp.raise_for_status()
        raw = resp.json()
        if not raw or not isinstance(raw, list):
            return pd.Series(dtype=float)
        df = pd.DataFrame(raw, columns=["date", "value"])
        df["date"] = pd.to_datetime(df["date"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df.set_index("date")["value"].dropna()
    except Exception as e:
        print(f"[WARNING] Gagal menarik OFR {mnemonic}: {e}")
        return pd.Series(dtype=float)

def main():
    print(f"Status FRED_API_KEY: {'TERDETEKSI (' + str(len(FRED_API_KEY)) + ' karakter)' if FRED_API_KEY else 'KOSONG!'}")
    start_date = (datetime.utcnow() - timedelta(days=730)).strftime("%Y-%m-%d")
    all_series = {}

    print("1. Menarik data dari FRED API...")
    for code, name in FRED_SERIES.items():
        try:
            s = fetch_fred_series(code, start_date)
            if not s.empty:
                all_series[name] = s
                print(f"   [OK] {code} -> {name} (Last: {s.iloc[-1]:.2f})")
        except Exception as e:
            print(f"   [ERR] {code}: {e}")

    print("2. Menarik data dari OFR STFM API...")
    for code, name in OFR_SERIES.items():
        s = fetch_ofr_series(code, start_date)
        if not s.empty:
            all_series[name] = s
            print(f"   [OK] {code} -> {name} (Last: {s.iloc[-1]:.2f})")

    if not all_series:
        print("[FATAL ERROR] Tidak ada satu pun data seri yang berhasil ditarik. Hentikan proses.")
        sys.exit(1)

    df_master = pd.DataFrame(all_series)
    df_master.index.name = "Date"
    df_master = df_master.sort_index().ffill().bfill()

    if all(col in df_master.columns for col in ["Fed_Total_Assets", "TGA_Balance", "ON_RRP_Balance"]):
        tga_b = df_master["TGA_Balance"] / 1000.0 if df_master["TGA_Balance"].iloc[-1] > 10000 else df_master["TGA_Balance"]
        rrp_b = df_master["ON_RRP_Balance"] / 1000.0 if df_master["ON_RRP_Balance"].iloc[-1] > 10000 else df_master["ON_RRP_Balance"]
        df_master["Net_Fed_Liquidity_B"] = (
            (df_master["Fed_Total_Assets"] / 1000.0) - tga_b - rrp_b
        ).round(2)

    if all(col in df_master.columns for col in ["Bank_Reserves", "ON_RRP_Balance", "Total_Bank_Assets"]):
        rrp_b = df_master["ON_RRP_Balance"] / 1000.0 if df_master["ON_RRP_Balance"].iloc[-1] > 10000 else df_master["ON_RRP_Balance"]
        df_master["Reserves_RRP_to_BankAssets_Pct"] = (
            ((df_master["Bank_Reserves"] / 1000.0) + rrp_b)
            / df_master["Total_Bank_Assets"]
        ) * 100.0

    if all(col in df_master.columns for col in ["SOFR_Rate", "IORB_Rate"]):
        df_master["SOFR_IORB_Spread_bps"] = ((df_master["SOFR_Rate"] - df_master["IORB_Rate"]) * 100.0).round(2)

    output_path = os.path.join(OUTPUT_DIR, "raw_macro_series.csv")
    df_master.to_csv(output_path)
    print(f"Selesai! Data tersimpan di {output_path} ({len(df_master)} baris, {len(df_master.columns)} kolom).")

if __name__ == "__main__":
    main()
