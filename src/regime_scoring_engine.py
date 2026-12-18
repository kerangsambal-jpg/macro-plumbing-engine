import os
import requests
import pandas as pd
import numpy as np

INPUT_DATA = "data/output/raw_macro_series.csv"
SCORE_OUTPUT = "data/output/regime_scores_daily.csv"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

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
        print(r.text)
        print("[OK] Laporan harian berhasil terkirim ke Telegram!")
    except Exception as e:
        print(f"[ERR] Gagal mengirim pesan Telegram: {e}")

def evaluate_regimes(df):
    latest = df.iloc[-1]
    prev_5d = df.iloc[-6] if len(df) > 6 else df.iloc[0]
    date_str = str(df.index[-1])[:10]

    alerts = []
    score_a = 0
    score_b = 0
    score_c = 0

    res_ratio = latest.get("Reserves_RRP_to_BankAssets_Pct", np.nan)
    sofr_spread = latest.get("SOFR_IORB_Spread_bps", np.nan)
    net_liq_chg = latest.get("Net_Fed_Liquidity_B", 0) - prev_5d.get("Net_Fed_Liquidity_B", 0)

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

    hy_spread = latest.get("HY_Credit_Spread", np.nan)
    vix = latest.get("VIX_Index", np.nan)
    dxy = latest.get("Broad_DXY", np.nan)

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

    nfci = latest.get("Chicago_Fed_NFCI", np.nan)
    sahm = latest.get("Sahm_Rule_Indicator", np.nan)
    wti = latest.get("WTI_Crude_Oil", np.nan)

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
        "Net_Fed_Liquidity_B": round(latest.get("Net_Fed_Liquidity_B", np.nan), 2),
        "Reserves_RRP_Pct": round(res_ratio, 2) if pd.notna(res_ratio) else np.nan,
        "SOFR_IORB_bps": round(sofr_spread, 2) if pd.notna(sofr_spread) else np.nan,
        "UST_10Y": round(latest.get("UST_10Y", np.nan), 2),
        "HY_Spread_Pct": round(hy_spread, 2) if pd.notna(hy_spread) else np.nan,
        "Broad_DXY": round(dxy, 2) if pd.notna(dxy) else np.nan,
        "WTI_Oil": round(wti, 2) if pd.notna(wti) else np.nan,
        "Active_Alerts_Count": len(alerts)
    }])

    if os.path.exists(SCORE_OUTPUT):
        hist = pd.read_csv(SCORE_OUTPUT)
        hist = hist[hist["Date"] != date_str]
        updated = pd.concat([hist, summary_row], ignore_index=True)
    else:
        updated = summary_row

    updated.to_csv(SCORE_OUTPUT, index=False)

    alert_text = "\n".join(alerts) if alerts else "✅ Tidak ada indikator yang menembus ambang kritis hari ini."
    msg = (
        f"📊 *LAPORAN HARIAN SIKLUS LIKUIDITAS ({date_str})*\n\n"
        f"• *Simpul A (Pipa Moneter):* {status_a}\n"
        f"  └ Net Liq: `${latest.get('Net_Fed_Liquidity_B', 0):,.1f}B` ({net_liq_chg:+.1f}B 5d) | Cadangan: `{res_ratio:.2f}%` | SOFR-IORB: `{sofr_spread:+.1f} bps`\n"
        f"• *Simpul B (Harga Aset):* {status_b}\n"
        f"  └ UST 10Y: `{latest.get('UST_10Y', 0):.2f}%` | HY Spread: `{hy_spread:.2f}%` | VIX: `{vix:.1f}` | DXY: `{dxy:.1f}`\n"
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
