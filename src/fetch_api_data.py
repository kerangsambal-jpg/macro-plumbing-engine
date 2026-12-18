import os
import requests
import pandas as pd
import numpy as np

INPUT_DATA = "data/output/raw_macro_series.csv"
SCORE_OUTPUT = "data/output/regime_scores_daily.csv"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

def send_telegram_alert(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[INFO] Kredensial Telegram belum diatur, melewati pengiriman pesan.")
        return
    url = "https://" + f"api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        r.raise_for_status()
        print("[OK] Laporan harian berhasil terkirim ke Telegram!")
    except Exception as e:
        print(f"[ERR] Gagal mengirim pesan Telegram: {e}")

def get_latest_valid(df, col_name):
    if col_name not in df.columns:
        return np.nan
    s = df[col_name].dropna()
    return float(s.iloc[-1]) if not s.empty else np.nan

def evaluate_regimes(df):
    date_str = str(df.index[-1])[:10]

    alerts = []
    score_a = 0
    score_b = 0
    score_c = 0

    # Ambil nilai valid terakhir agar tidak pernah muncul nan% atau $0.0B
    res_ratio = round(get_latest_valid(df, "Reserves_RRP_to_BankAssets_Pct"), 2)
    sofr_spread = round(get_latest_valid(df, "SOFR_IORB_Spread_bps"), 2)
    net_liq_now = get_latest_valid(df, "Net_Fed_Liquidity_B")

    net_liq_series = df["Net_Fed_Liquidity_B"].dropna() if "Net_Fed_Liquidity_B" in df.columns else pd.Series(dtype=float)
    net_liq_prev = float(net_liq_series.iloc[-6]) if len(net_liq_series) > 6 else net_liq_now
    net_liq_chg = (net_liq_now - net_liq_prev) if (pd.notna(net_liq_now) and pd.notna(net_liq_prev)) else 0.0

    # --- EVALUASI SIMPUL A (PIPA LIKUIDITAS) ---
    if pd.notna(res_ratio):
        if res_ratio <= 11.0:
            score_a -= 2
            alerts.append(f"🔴 [Simpul A - ID50/85] Rasio Cadangan+RRP/Aset Bank menyentuh *{res_ratio:.2f}%* (<= 11% Kritis -> Pemicu RMPs!)")
        elif res_ratio <= 11.8:
            score_a -= 1
            alerts.append(f"🟡 [Simpul A - ID50] Rasio Cadangan+RRP/Aset Bank menipis di *{res_ratio:.2f}%* (Mendekati batas 11%)")
        else:
            score_a += 1

    if pd.notna(sofr_spread):
        if sofr_spread >= 3.0:
            score_a -= 2
            alerts.append(f"🔴 [Simpul A - ID09/73] Spread SOFR-IORB melonjak ke *+{sofr_spread:.1f} bps* (Stres Pendanaan Repo / SRF Territory)")
        elif sofr_spread >= 0.0:
            score_a -= 1
            alerts.append(f"🟡 [Simpul A - ID73] SOFR menembus IORB (*+{sofr_spread:.1f} bps*)")
        else:
            score_a += 1

    if net_liq_chg > 30:
        score_a += 1
    elif net_liq_chg < -50:
        score_a -= 1
        alerts.append(f"🟡 [Simpul A - ID30/37] Net Fed Liquidity menyusut *${net_liq_chg:.1f}B* dalam 5 hari bursa")

    # --- EVALUASI SIMPUL B (HARGA ASET INTI) ---
    ust_10y = round(get_latest_valid(df, "UST_10Y"), 2)
    hy_spread = round(get_latest_valid(df, "HY_Credit_Spread"), 2)
    vix = round(get_latest_valid(df, "VIX_Index"), 2)
    dxy = round(get_latest_valid(df, "Broad_DXY"), 2)

    if pd.notna(hy_spread):
        if hy_spread >= 4.50:
            score_b -= 2
            alerts.append(f"🔴 [Simpul B - B8] HY Credit Spread melebar ke *{hy_spread:.2f}%* (>450 bps -> Ancaman Capex & Default)")
        elif hy_spread >= 3.75:
            score_b -= 1
        else:
            score_b += 1

    if pd.notna(vix):
        if vix >= 25.0:
            score_b -= 2
            alerts.append(f"🔴 [Simpul B - B10] VIX melonjak ke *{vix:.1f}* (Rezim De-leveraging & Volatilitas Tinggi)")
        elif vix >= 20.0:
            score_b -= 1
        else:
            score_b += 1

    if net_liq_chg > 0 and (pd.isna(vix) or vix < 20):
        score_b += 1

    # --- EVALUASI SIMPUL C (MAKRO RIIL & FEEDBACK THE FED) ---
    nfci = round(get_latest_valid(df, "Chicago_Fed_NFCI"), 2)
    sahm = round(get_latest_valid(df, "Sahm_Rule_Indicator"), 2)
    wti = round(get_latest_valid(df, "WTI_Crude_Oil"), 2)

    if pd.notna(nfci):
        if nfci > 0.0:
            score_c -= 2
            alerts.append(f"🔴 [Simpul C - C8] Chicago Fed NFCI masuk zona ketat (*+{nfci:.2f}*) -> Risiko kontraksi PDB 2-3 kuartal")
        else:
            score_c += 1

    if pd.notna(sahm):
        if sahm >= 0.50:
            score_c -= 2
            alerts.append(f"🔴 [Simpul C - C4/C19] Sahm Rule terpicu (*{sahm:.2f}%* >= 0.50%) -> Sinyal Resesi & Dovish Pivot The Fed")
        elif sahm >= 0.35:
            score_c -= 1
            alerts.append(f"🟡 [Simpul C - C4] Sahm Rule naik ke *{sahm:.2f}%* (Mendekati ambang resesi 0.50%)")
        else:
            score_c += 1

    if pd.notna(wti):
        if wti >= 85.0:
            score_c -= 2
            alerts.append(f"🔴 [Simpul C - C15/C17] Minyak WTI menembus *${wti:.2f}/barel* -> Risiko lonjakan Headline CPI & Hawkish Fed")
        elif wti >= 80.0:
            score_c -= 1

    def get_status(score):
        if score >= 1:
            return "HIJAU (Kondusif)"
        elif score == 0 or score == -1:
            return "KUNING (Waspada)"
        else:
            return "MERAH (Stres / Kritis)"

    status_a = get_status(score_a)
    status_b = get_status(score_b)
    status_c = get_status(score_c)

    summary_row = pd.DataFrame([{
        "Date": date_str,
        "Score_Simpul_A": score_a,
        "Status_Simpul_A": status_a,
        "Score_Simpul_B": score_b,
        "Status_Simpul_B": status_b,
        "Score_Simpul_C": score_c,
        "Status_Simpul_C": status_c,
        "Net_Fed_Liquidity_B": round(net_liq_now, 2) if pd.notna(net_liq_now) else np.nan,
        "Reserves_RRP_Pct": res_ratio,
        "SOFR_IORB_bps": sofr_spread,
        "UST_10Y": ust_10y,
        "HY_Spread_Pct": hy_spread,
        "Broad_DXY": dxy,
        "WTI_Oil": wti,
        "Active_Alerts_Count": len(alerts)
    }])

    if os.path.exists(SCORE_OUTPUT):
        hist = pd.read_csv(SCORE_OUTPUT)
        hist = hist[hist["Date"] != date_str]
        updated = pd.concat([hist, summary_row], ignore_index=True)
    else:
        updated = summary_row

    updated.to_csv(SCORE_OUTPUT, index=False)

    net_liq_display = f"${net_liq_now:,.1f}B" if pd.notna(net_liq_now) else "N/A"
    hy_display = f"{hy_spread:.2f}%" if pd.notna(hy_spread) else "N/A"
    alert_text = "\n".join(alerts) if alerts else "✅ Tidak ada indikator yang menembus ambang kritis hari ini."

    msg = (
        f"📊 *LAPORAN HARIAN SIKLUS LIKUIDITAS ({date_str})*\n\n"
        f"• *Simpul A (Pipa Moneter):* {status_a}\n"
        f"  └ Net Liq: `{net_liq_display}` ({net_liq_chg:+.1f}B 5d) | Cadangan: `{res_ratio:.2f}%` | SOFR-IORB: `{sofr_spread:+.1f} bps`\n"
        f"• *Simpul B (Harga Aset):* {status_b}\n"
        f"  └ UST 10Y: `{ust_10y:.2f}%` | HY Spread: `{hy_display}` | VIX: `{vix:.1f}` | DXY: `{dxy:.1f}`\n"
        f"• *Simpul C (Makro & Fed):* {status_c}\n"
        f"  └ NFCI: `{nfci:+.2f}` | Sahm Rule: `{sahm:.2f}%` | WTI Oil: `${wti:.1f}`\n\n"
        f"🚨 *ALARM AMBANG KRITIS AKTIF ({len(alerts)}):*\n{alert_text}"
    )
    print(msg)
    send_telegram_alert(msg)

def main():
    df = pd.read_csv(INPUT_DATA, index_col="Date", parse_dates=True)
    evaluate_regimes(df)

if __name__ == "__main__":
    main()
