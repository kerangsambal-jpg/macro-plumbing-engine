import os
import calendar
import requests
import pandas as pd
import numpy as np
from datetime import datetime

INPUT_DATA = "data/output/raw_macro_series.csv"
# Tambahkan ke dalam daftar/dictionary LIQUIDITY_VALVE_EVENTS
DEBT_LIMIT_EVENT = {
    "event_id": "DEBT_LIMIT_HIT_WINDOW",
    "name": "US Debt Ceiling Hit Window ($41.10T)",
    "start_date": "2027-02-18",
    "peak_date": "2027-02-26",
    "end_date": "2027-03-15",
    "severity": "HIGH_DISTORTION",
    "note": "TGA drawdown / Extraordinary Measures: Waspada ilusi likuiditas palsu."
}

SCORE_OUTPUT = "data/output/regime_scores_daily.csv"
FORECAST_INPUT = "data/output/macro_forecast_signals.csv"
ML_INPUT = "data/output/ml_regime_states.csv"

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

def get_upcoming_plumbing_valves(ref_date_str, horizon_days=15):
    ref_dt = pd.to_datetime(ref_date_str).date()
    events = []
    qra_months = (2, 5, 8, 11)
    qend_months = (3, 6, 9)

    for y in (ref_dt.year, ref_dt.year + 1):
        tax_dates = (
            (datetime(y, 1, 15).date(), "US Estimated Tax Payment (Penyedot TGA)"),
            (datetime(y, 4, 15).date(), "US Tax Day Peak (Penyedot TGA Besar)"),
            (datetime(y, 6, 15).date(), "US Corporate Tax Q2 (Penyedot TGA)"),
            (datetime(y, 9, 15).date(), "US Corporate Tax Q3 (Penyedot TGA)"),
            (datetime(y, 12, 15).date(), "US Corporate Tax Q4 (Penyedot TGA)"),
        )
        for d, label in tax_dates:
            events.append((d, "KATUP PAJAK", label))

        for m in qra_months:
            events.append((datetime(y, m, 4).date(), "KATUP QRA", "US Treasury Quarterly Refunding Announcement"))

        for m in range(1, 13):
            last_day = calendar.monthrange(y, m)[1]
            mid_dt = datetime(y, m, 15).date()
            end_dt = datetime(y, m, last_day).date()
            events.append((mid_dt, "SETTLEMENT KUPON", "Mid-Month Treasury Coupon Settlement (Penyedot Cadangan)"))
            if m in qend_months:
                events.append((end_dt, "G-SIB QUARTER-END", f"Tutup Buku Kuartal Q{m//3} & Month-End Settlement (Friksi Repo)"))
            elif m == 12:
                events.append((end_dt, "G-SIB YEAR-END", "Tutup Buku Tahunan & Year-End Settlement (Risiko Lonjakan Repo Tertinggi)"))
            else:
                events.append((end_dt, "MONTH-END SETTLEMENT", "Month-End Treasury Settlement & Window Dressing"))

    upcoming = []
    for ev_date, category, desc in sorted(events, key=lambda x: x[0]):
        diff = (ev_date - ref_dt).days
        if 0 <= diff <= horizon_days:
            tag = "HARI INI" if diff == 0 else f"H-{diff}"
            upcoming.append(f"⏳ *[{tag}]* {ev_date.strftime('%d %b')} — *{category}*: {desc}")
    return upcoming

def derive_tactical_sop(score_a, score_b, score_c, res_ratio, sofr_spread, sahm, ml_label="", ml_stress_prob=0.0):
    if (pd.notna(res_ratio) and res_ratio <= 11.0) or (pd.notna(sofr_spread) and sofr_spread >= 8.0):
        return (
            "REZIM 2 (PLUMBING BREAK & FED RESCUE)",
            "Siapkan akumulasi bertahap obligasi negara tenor menengah-panjang & emas menjelang intervensi darurat RMP/SRF The Fed."
        )
    if (pd.notna(sahm) and sahm >= 0.50) or (score_c <= -2 and score_b <= -2):
        return (
            "REZIM 4 (RECESSIONARY DE-LEVERAGING)",
            "Keluar dari saham siklikal & obligasi korporasi berisiko; parkirkan modal di obligasi negara kualitas tinggi & kas."
        )
    if "STATE 4" in ml_label and ml_stress_prob >= 80.0:
        return (
            "REZIM 1B (AI EARLY-WARNING: MULTIVARIATE LIQUIDITY SHOCK)",
            "Mode proteksi penuh: kurangi eksposur ekuitas & aset berisiko, pegang kas berbunga tinggi (T-Bills/SRBI) & emas, bersiap untuk volatilitas repo menjelang tutup buku."
        )
    if score_a <= -2 and score_b <= -2 and score_c >= 0:
        return (
            "REZIM 1 (LIQUIDITY SQUEEZE & STAGFLATION LITE)",
            "Defensif & lindung nilai inflasi: kurangi leverage ekuitas, pegang kas berbunga tinggi (T-Bills/SRBI) & komoditas/emas, hindari long-duration."
        )
    if score_a >= 1 and score_b >= 1 and score_c >= 1 and ml_stress_prob < 50.0:
        return (
            "REZIM 3 (GOLDILOCKS / LIQUIDITY EXPANSION)",
            "Risk-On penuh: perbesar alokasi pada ekuitas pertumbuhan (growth/tech), aset berisiko global, dan pasar berkembang (EM/IHSG)."
        )
    return (
        "REZIM TRANSISI (SELECTIVE / DATA DEPENDENT)",
        "Jaga ukuran posisi moderat, hindari margin berlebih, dan pantau pergerakan cadangan bank serta spread repo harian."
    )
# ================= AKHIR BAGIAN 1 (LANJUT TEMPEL BAGIAN 2 DI BAWAH BARIS INI) =================
def evaluate_regimes(df):
    df_clean = df.ffill()
    latest = df_clean.iloc[-1]
    prev_5d = df_clean.iloc[-6] if len(df_clean) > 6 else df_clean.iloc[0]
    date_str = str(df_clean.index[-1])[:10]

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
            alerts.append(f"🔴 [Simpul C - C4/C19] US Labor Trigger terpicu (*{sahm:.2f}%* >= 0.50%) -> Sinyal Resesi & Dovish Pivot The Fed")
        elif sahm >= 0.35:
            score_c -= 1
            alerts.append(f"🟡 [Simpul C - C4] US Labor Trigger naik ke *{sahm:.2f}%* (Mendekati ambang resesi 0.50%)")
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

    ml_label = ""
    ml_conf = 0.0
    ml_stress = 0.0
    ml_text = ""
    if os.path.exists(ML_INPUT):
        try:
            df_ml = pd.read_csv(ML_INPUT)
            if not df_ml.empty:
                ml_label = str(df_ml["ML_Regime_Label"].iloc[-1])
                ml_conf = float(df_ml["ML_Confidence_Pct"].iloc[-1])
                ml_stress = float(df_ml["ML_Stress_Regime_Prob_Pct"].iloc[-1])
                anom_txt = str(df_ml["Anomaly_Alert"].iloc[-1]) if "Anomaly_Alert" in df_ml.columns else "NORMAL"
                ml_text = (
                    f"\n\n🤖 *ML REGIME & SENSOR ANOMALI (MODUL 6):*\n"
                    f"• Klaster Aktif: `{ml_label}` (Conf: `{ml_conf}%`)\n"
                    f"• Peluang Rezim Stres Laten: `{ml_stress}%`\n"
                    f"• Sensor Struktural: `{anom_txt}`"
                )
        except Exception as e:
            print(f"[WARN] Gagal membaca output ML Modul 6: {e}")

    status_a = get_status(score_a)
    status_b = get_status(score_b)
    status_c = get_status(score_c)
    sop_regime, sop_action = derive_tactical_sop(
        score_a, score_b, score_c, res_ratio, sofr_spread, sahm, ml_label, ml_stress
    )
    valves_upcoming = get_upcoming_plumbing_valves(date_str, horizon_days=15)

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
        "Active_Alerts_Count": len(alerts),
        "SOP_Regime": sop_regime,
        "SOP_Action": sop_action
    }])

    if os.path.exists(SCORE_OUTPUT):
        hist = pd.read_csv(SCORE_OUTPUT)
        hist = hist[hist["Date"] != date_str]
        updated = pd.concat([hist, summary_row], ignore_index=True)
    else:
        updated = summary_row

    updated.to_csv(SCORE_OUTPUT, index=False)

    forecast_text = ""
    if os.path.exists(FORECAST_INPUT):
        try:
            df_fc = pd.read_csv(FORECAST_INPUT)
            if len(df_fc) >= 3:
                forecast_text = (
                    f"\n\n🎯 *PROBABILITAS ARAH (MODUL 3):*\n"
                    f"• S&P 500 (+16W): `{df_fc['bullish_or_up_prob_pct'].iloc[0]}%` ({df_fc['actionable_signal'].iloc[0]})\n"
                    f"• Fed Rate Cut (+19W): `{df_fc['bullish_or_up_prob_pct'].iloc[1]}%` ({df_fc['actionable_signal'].iloc[1]})\n"
                    f"• Core PCE Naik (+16W): `{df_fc['bullish_or_up_prob_pct'].iloc[2]}%` ({df_fc['actionable_signal'].iloc[2]})"
                )
        except Exception as e:
            print(f"[WARN] Gagal membaca forecast Modul 3: {e}")

    valve_text = "\n".join(valves_upcoming) if valves_upcoming else "• Tidak ada katup kalender besar dalam 15 hari ke depan."
    alert_text = "\n".join(alerts) if alerts else "✅ Tidak ada indikator yang menembus ambang kritis hari ini."
    hy_disp = f"{hy_spread:.2f}%" if pd.notna(hy_spread) else "N/A"
    msg = (
        f"📊 *LAPORAN HARIAN SIKLUS LIKUIDITAS ({date_str})*\n\n"
        f"• *Simpul A (Pipa Moneter):* {status_a}\n"
        f"  └ Net Liq: `${latest.get('Net_Fed_Liquidity_B', 0):,.1f}B` ({net_liq_chg:+.1f}B 5d) | Cadangan: `{res_ratio:.2f}%` | SOFR-IORB: `{sofr_spread:+.1f} bps`\n"
        f"• *Simpul B (Harga Aset):* {status_b}\n"
        f"  └ UST 10Y: `{latest.get('UST_10Y', 0):.2f}%` | HY Spread: `{hy_disp}` | VIX: `{vix:.1f}` | DXY: `{dxy:.1f}`\n"
        f"• *Simpul C (Makro & Fed):* {status_c}\n"
        f"  └ NFCI: `{nfci:.2f}` | US Labor Trigger: `{sahm:.2f}%` | WTI Oil: `${wti:.1f}`\n\n"
        f"🚨 *ALARM AMBANG KRITIS AKTIF ({len(alerts)}):*\n{alert_text}\n\n"
        f"🗓️ *RADAR KATUP LIKUIDITAS AS (15 HARI KE DEPAN):*\n{valve_text}"
        f"{forecast_text}"
        f"{ml_text}\n\n"
        f"🧭 *SOP TAKTIS ({sop_regime}):*\n{sop_action}"
    )
    print(msg)
    send_telegram_alert(msg)

def main():
    df = pd.read_csv(INPUT_DATA, index_col="Date", parse_dates=True)
    evaluate_regimes(df)

if __name__ == "__main__":
    main()
