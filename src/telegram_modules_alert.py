import os
import urllib.request
import urllib.parse
import pandas as pd

def send_combined_alert():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[WARN] Secrets Telegram tidak ditemukan.")
        return

    parts = []

    # 0. Sisipkan 15-Trigger Alert Prefix di posisi teratas jika ada perubahan signifikan
    prefix_path = "data/output/telegram_alert_prefix.txt"
    if os.path.exists(prefix_path):
        with open(prefix_path, "r", encoding="utf-8") as f:
            alert_prefix = f.read().strip()
        if alert_prefix:
            parts.append(alert_prefix)

    rhet_csv = "data/output/rhetoric_signals.csv"
    if os.path.exists(rhet_csv):
        r = pd.read_csv(rhet_csv).iloc[-1]
        parts.append(
            f"🎙️ *MODUL 8: CENTRAL BANK RHETORIC & PLUMBING*\n"
            f"📊 Skor Retorika Global: *{r['Weighted_Rhetoric_Score']:+.2f}* (-100 Dovish / +100 Hawkish)\n"
            f"• Fed: {r['Score_FED']:+.1f} | BoJ: {r['Score_BOJ']:+.1f} | ECB: {r['Score_ECB']:+.1f} | UST: {r['Score_UST']:+.1f} | BI: {r['Score_BI']:+.1f}\n"
            f"⚖️ Divergensi: *{r['Divergence_Status']}*"
        )

    id_csv = "data/output/indonesia_mirror_daily.csv"
    if os.path.exists(id_csv):
        m = pd.read_csv(id_csv).iloc[-1]
        parts.append(
            f"🇮🇩 *MODUL 5: INDONESIA PLUMBING MIRROR ({m['Date']})*\n"
            f"💵 USD/IDR: *Rp {m['USD_IDR']:,.0f}* ({m['USD_IDR_20D_Pct']:+.2f}% 20D) | Cadev: ${m['FX_Reserves_B']:.1f}B\n"
            f"📈 IHSG: *{m['IHSG']:,.0f}* ({m['IHSG_20D_Pct']:+.2f}% 20D) | Big4 Banks 20D: {m['Big4_Banks_20D_Pct']:+.2f}%\n"
            f"🏦 Kurva RI: BI-Rate {m['BI_Rate']:.2f}% | SRBI 12M {m['SRBI_12M']:.2f}% | SBN 5Y {m['SBN_5Y']:.2f}% | 10Y {m['SBN_10Y']:.2f}% | 20Y {m['SBN_20Y']:.2f}%\n"
            f"📐 Spread SBN10Y-UST10Y: *{m['Spread_SBN10Y_UST10Y_bps']:+.1f} bps* | Slope 20Y-5Y: {m['Slope_20Y_vs_5Y_bps']:+.1f} bps\n"
            f"🚨 Foreign Flow Pressure Index: *{m['Foreign_Flow_Pressure_Idx']:.1f}/100*\n"
            f"🧭 Postur RI: *{m['Indonesia_Posture']}*"
        )

    audit_csv = "data/output/prediction_audit_summary.csv"
    if os.path.exists(audit_csv):
        a = pd.read_csv(audit_csv).iloc[-1]
        ex_ye = a["Ex_YearEnd_Hit_Rate_Pct"] if "Ex_YearEnd_Hit_Rate_Pct" in a else a["Overall_Hit_Rate_Pct"]
        parts.append(
            f"🎯 *MODUL 9: SELF-AUDITING TRACKER*\n"
            f"• Total Prediksi Tercatat: {int(a['Total_Predictions'])} (Settled: {int(a['Settled_Count'])} | Pending: {int(a['Pending_Count'])})\n"
            f"• Akurasi (Hit Rate): *{a['Overall_Hit_Rate_Pct']:.1f}%* (Ex-YE: *{ex_ye:.1f}%*) | Brier: *{a['Mean_Brier_Score']:.4f}*\n"
            f"• Status Kalibrasi: *{a['Model_Health_Status']}*"
        )

    if parts:
        msg = "\n\n".join(parts)
        url = "https://" + "api.telegram.org/bot" + token + "/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id": chat_id,
            "text": msg,
            "parse_mode": "Markdown"
        }).encode("utf-8")
        urllib.request.urlopen(url, data=data, timeout=15)
        print("[OK] Laporan Modul 8, Modul 5 & Modul 9 terkirim ke Telegram.")

if __name__ == "__main__":
    send_combined_alert()
