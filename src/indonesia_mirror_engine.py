import os
import json
import ssl
import urllib.request
from datetime import datetime, timezone
import pandas as pd
import numpy as np

OUTPUT_DIR = "data/output"
CONFIG_PATH = "data/config/indonesia_curve.json"
RAW_MACRO_CSV = os.path.join(OUTPUT_DIR, "raw_macro_series.csv")
REGIME_CSV = os.path.join(OUTPUT_DIR, "regime_scores_daily.csv")
ML_CSV = os.path.join(OUTPUT_DIR, "ml_regime_states.csv")
RHETORIC_CSV = os.path.join(OUTPUT_DIR, "rhetoric_signals.csv")
ID_MIRROR_CSV = os.path.join(OUTPUT_DIR, "indonesia_mirror_daily.csv")

# Ticker Yahoo Finance untuk aset inti Indonesia
YF_TICKERS = {
    "USDIDR": "IDR=X",
    "IHSG": "%5EJKSE",
    "BBCA": "BBCA.JK",
    "BBRI": "BBRI.JK",
    "BMRI": "BMRI.JK",
    "BBNI": "BBNI.JK",
}

def load_indonesia_curve():
    default_cfg = {
        "last_updated": "2026-12-18",
        "bi_rate": 6.25,
        "srbi_12m": 7.45,
        "sbn_5y": 8.09,
        "sbn_10y": 8.14,
        "sbn_20y": 7.80,
        "fx_reserves_usd_b": 147.92,
    }
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                default_cfg.update(loaded)
        except Exception as e:
            print(f"[WARN] Gagal membaca {CONFIG_PATH}, memakai default: {e}")
    return default_cfg

def fetch_yahoo_series(encoded_ticker, range_str="6mo"):
    host = "query1" + "." + "finance" + "." + "yahoo" + "." + "com"
    path = "/v8/finance/chart/" + encoded_ticker
    url = "https://" + host + path + "?range=" + range_str + "&interval=1d"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        res = data["chart"]["result"][0]
        closes = res["indicators"]["quote"][0]["close"]
        clean = [float(x) for x in closes if x is not None]
        return clean
def get_global_anchors():
    anchors = {
        "UST_10Y": 4.99,
        "DXY": 125.20,
        "Simpul_A": -2.0,
        "ML_State": "STATE 4",
        "Rhetoric_BI": 0.0,
    }
    if os.path.exists(RAW_MACRO_CSV):
        try:
            df = pd.read_csv(RAW_MACRO_CSV)
            for col in ["DGS10", "UST10Y"]:
                if col in df.columns and not df[col].dropna().empty:
                    anchors["UST_10Y"] = float(df[col].dropna().iloc[-1])
            for col in ["DTWEXBGS", "DXY"]:
                if col in df.columns and not df[col].dropna().empty:
                    anchors["DXY"] = float(df[col].dropna().iloc[-1])
        except Exception:
            pass

    if os.path.exists(REGIME_CSV):
        try:
            df_reg = pd.read_csv(REGIME_CSV)
            for col in ["Score_Simpul_A", "Simpul_A_Score", "Score_A"]:
                if col in df_reg.columns and not df_reg[col].dropna().empty:
                    anchors["Simpul_A"] = float(df_reg[col].dropna().iloc[-1])
        except Exception:
            pass

    if os.path.exists(ML_CSV):
        try:
            df_ml = pd.read_csv(ML_CSV)
            for col in ["Regime_Label", "State_Name", "ML_State"]:
                if col in df_ml.columns and not df_ml[col].dropna().empty:
                    anchors["ML_State"] = str(df_ml[col].dropna().iloc[-1])
        except Exception:
            pass

    if os.path.exists(RHETORIC_CSV):
        try:
            df_rh = pd.read_csv(RHETORIC_CSV)
            if "Score_BI" in df_rh.columns and not df_rh["Score_BI"].dropna().empty:
                anchors["Rhetoric_BI"] = float(df_rh["Score_BI"].dropna().iloc[-1])
        except Exception:
            pass

    return anchors

def compute_ffpi_and_posture(curve, anchors, usdidr_chg_20d, big4_chg_20d):
    # 1. Spread SBN 10Y vs UST 10Y (dalam bps)
    spread_10y_bps = round((curve["sbn_10y"] - anchors["UST_10Y"]) * 100, 1)

    # 2. Kemiringan Kurva Domestik (bps)
    front_slope_bps = round((curve["sbn_5y"] - curve["srbi_12m"]) * 100, 1)
    long_slope_bps = round((curve["sbn_20y"] - curve["sbn_5y"]) * 100, 1)

    # 3. Kalkulasi Foreign Flow Pressure Index (FFPI: 0 = Aman/Inflow, 100 = Tekanan Outflow Ekstrem)
    score = 35.0
    # Tekanan dari penyempitan spread SBN-UST (< 320 bps mulai sensitif)
    if spread_10y_bps < 250:
        score += 22.0
    elif spread_10y_bps < 325:
        score += 12.0
    else:
        score -= 5.0

    # Tekanan dari penguatan DXY global
    if anchors["DXY"] >= 122.0:
        score += 18.0
    elif anchors["DXY"] >= 115.0:
        score += 10.0

    # Tekanan dari rezim likuiditas AS & ML State 4
    if anchors["Simpul_A"] <= -1.0:
        score += 12.0
    if "4" in anchors["ML_State"]:
        score += 13.0

    # Tekanan dari pelemahan Rupiah & saham Big 4 Banks (proksi outflow asing)
    if usdidr_chg_20d > 1.5:
        score += 8.0
    if big4_chg_20d < -4.0:
        score += 8.0

    ffpi = round(float(np.clip(score, 0, 100)), 1)

    # 4. Penentuan Postur Taktis Indonesia
    if ffpi >= 75:
        posture = "DEFENSIVE CASH & SRBI (Proteksi Maksimal: Parkir di SRBI/RDPU & Emas, Hindari Durasi Panjang)"
    elif ffpi >= 55:
        posture = "CAUTIOUS CARRY (Selektif: Bobot Utama SRBI & SBN Tenor Pendek-Menengah 5Y, Tunggu Stabilisasi Kurs)"
    elif ffpi >= 35:
        posture = "BALANCED ACCUMULATION (Bertahap Akumulasi Big 4 Banks & SBN 5Y-10Y saat Spread Menarik)"
    else:
        posture = "RISK-ON INFLOW (Ekspansi Penuh: Overweight IHSG Big Banks & SBN Durasi 10Y-20Y)"

    return {
        "spread_10y_bps": spread_10y_bps,
        "front_slope_bps": front_slope_bps,
        "long_slope_bps": long_slope_bps,
        "ffpi": ffpi,
        "posture": posture,
    }
def run_indonesia_mirror():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    curve = load_indonesia_curve()
    anchors = get_global_anchors()

    market_data = {}
    for name, ticker in YF_TICKERS.items():
        try:
            series = fetch_yahoo_series(ticker)
            if len(series) >= 21:
                last_px = series[-1]
                chg_5d = ((series[-1] / series[-6]) - 1.0) * 100.0
                chg_20d = ((series[-1] / series[-21]) - 1.0) * 100.0
            elif series:
                last_px = series[-1]
                chg_5d = 0.0
                chg_20d = 0.0
            else:
                last_px, chg_5d, chg_20d = 0.0, 0.0, 0.0
            market_data[name] = {"last": last_px, "chg_5d": chg_5d, "chg_20d": chg_20d}
            print(f"[OK] {name}: {last_px:,.2f} (20D: {chg_20d:+.2f}%)")
        except Exception as e:
            print(f"[WARN] Gagal menarik {name}: {e}")
            market_data[name] = {"last": 0.0, "chg_5d": 0.0, "chg_20d": 0.0}

    usdidr_last = market_data["USDIDR"]["last"] if market_data["USDIDR"]["last"] > 0 else 18423.0
    usdidr_chg_20d = market_data["USDIDR"]["chg_20d"]
    ihsg_last = market_data["IHSG"]["last"]
    ihsg_chg_20d = market_data["IHSG"]["chg_20d"]

    bank_20d_list = [market_data[b]["chg_20d"] for b in ["BBCA", "BBRI", "BMRI", "BBNI"] if market_data[b]["last"] > 0]
    big4_chg_20d = round(float(np.mean(bank_20d_list)), 2) if bank_20d_list else 0.0

    metrics = compute_ffpi_and_posture(curve, anchors, usdidr_chg_20d, big4_chg_20d)

    record = {
        "Date": today_str,
        "USD_IDR": round(usdidr_last, 2),
        "USD_IDR_20D_Pct": round(usdidr_chg_20d, 2),
        "IHSG": round(ihsg_last, 2),
        "IHSG_20D_Pct": round(ihsg_chg_20d, 2),
        "Big4_Banks_20D_Pct": big4_chg_20d,
        "BI_Rate": curve["bi_rate"],
        "SRBI_12M": curve["srbi_12m"],
        "SBN_5Y": curve["sbn_5y"],
        "SBN_10Y": curve["sbn_10y"],
        "SBN_20Y": curve["sbn_20y"],
        "Spread_SBN10Y_UST10Y_bps": metrics["spread_10y_bps"],
        "Slope_5Y_vs_SRBI_bps": metrics["front_slope_bps"],
        "Slope_20Y_vs_5Y_bps": metrics["long_slope_bps"],
        "FX_Reserves_B": curve["fx_reserves_usd_b"],
        "Foreign_Flow_Pressure_Idx": metrics["ffpi"],
        "Indonesia_Posture": metrics["posture"],
    }

    new_df = pd.DataFrame([record])
    if os.path.exists(ID_MIRROR_CSV):
        hist_df = pd.read_csv(ID_MIRROR_CSV)
        hist_df = hist_df[hist_df["Date"] != today_str]
        out_df = pd.concat([hist_df, new_df], ignore_index=True)
    else:
        out_df = new_df

    out_df.to_csv(ID_MIRROR_CSV, index=False)
    print(f"[DONE] Modul 5 Indonesia Mirror | FFPI: {metrics['ffpi']} | Spread 10Y: {metrics['spread_10y_bps']} bps")

if __name__ == "__main__":
    run_indonesia_mirror()
