import json
import os
from datetime import date, datetime, timezone
import numpy as np
import pandas as pd

OUTPUT_DIR = "data/output"
ALERT_JSON = os.path.join(OUTPUT_DIR, "active_alerts.json")
ALERT_TXT = os.path.join(OUTPUT_DIR, "telegram_alert_prefix.txt")

def load_df(name):
    path = os.path.join(OUTPUT_DIR, name)
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            return df if not df.empty else pd.DataFrame()
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def find_col(df, keywords):
    if df is None or df.empty:
        return None
    for kw in keywords:
        for c in df.columns:
            if kw.lower() in str(c).lower():
                return c
    return None

def get_last_two(df, keywords):
    col = find_col(df, keywords)
    if col is None:
        return None, None
    ser = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(ser) == 0:
        return None, None
    curr = float(ser.iloc[-1])
    prev = float(ser.iloc[-2]) if len(ser) >= 2 else curr
    return curr, prev

def run_alert_detector():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    alerts = []
    today_utc = datetime.now(timezone.utc).date()
    in_debt_ceiling_window = date(2027, 2, 18) <= today_utc <= date(2027, 3, 15)

    def add_alert(tier, module, title, detail):
        alerts.append({
            "tier": tier,
            "module": module,
            "title": title,
            "detail": detail,
        })

    df_raw = load_df("raw_macro_series.csv")
    df_reg = load_df("regime_scores_daily.csv")
    df_fc = load_df("macro_forecast_signals.csv")
    df_ml = load_df("ml_regime_states.csv")
    df_id = load_df("indonesia_mirror_daily.csv")
    df_rhet = load_df("rhetoric_signals.csv")
    df_asum = load_df("prediction_audit_summary.csv")

    # 1. Cadangan Bank <= 11.0% atau drop harian >= 0.25%
    res_c, res_p = get_last_two(df_reg, ["reserves_rrp", "cadangan"])
    if res_c is not None:
        if res_c <= 11.0 and res_p > 11.0:
            add_alert("TIER-1", "M1/M2", "Cadangan Tembus Batas Kritis <= 11.0%", f"{res_p:.2f}% -> {res_c:.2f}%")
        elif (res_p - res_c) >= 0.25:
            add_alert("TIER-1", "M1/M2", "Penurunan Tajam Cadangan Bank", f"Turun {res_c - res_p:+.2f}% ke {res_c:.2f}%")

    # 2. Spread SOFR - IORB >= +8.0 bps atau lonjakan >= +4.0 bps
    sofr_c, sofr_p = get_last_two(df_reg, ["sofr_iorb"])
    if sofr_c is not None:
        if sofr_c >= 8.0 and sofr_p < 8.0:
            add_alert("TIER-1", "M1/M2", "Lonjakan Repo SOFR-IORB >= +8 bps", f"{sofr_p:+.1f} -> {sofr_c:+.1f} bps")
        elif (sofr_c - sofr_p) >= 4.0:
            add_alert("TIER-1", "M1/M2", "Kenaikan Mendadak SOFR-IORB", f"Naik {sofr_c - sofr_p:+.1f} bps ke {sofr_c:+.1f} bps")

    # 3. Dark Matter Residual Z <= -2.0 sigma (Pelatuk Hard Override)
    rz_c, rz_p = get_last_two(df_ml, ["residual_z", "resz"])
    if rz_c is not None and rz_c <= -2.0 and rz_p > -2.0:
        add_alert("TIER-1", "M6", "Dark Matter ResZ Tembus <= -2.0σ", f"{rz_p:+.2f}σ -> {rz_c:+.2f}σ (Cek Hard Override)")

    # 4. Perubahan Rezim SOP / ML Cluster
    sop_col = find_col(df_reg, ["sop_regime"])
    if sop_col and len(df_reg) >= 2:
        s_curr, s_prev = str(df_reg[sop_col].iloc[-1]), str(df_reg[sop_col].iloc[-2])
        if s_curr != s_prev:
            add_alert("TIER-1", "M2", "Perubahan Status Rezim SOP", f"{s_prev} -> {s_curr}")

    # 5. Hulu Pipa: Lonjakan TGA (+$75B), Pengurasan Debt Ceiling (-$75B), atau ON RRP (<= $50B)
    tga_c, tga_p = get_last_two(df_raw, ["wtregen", "tga"])
    if tga_c is not None:
        if (tga_c - tga_p) >= 75.0:
            add_alert("TIER-2", "M1", "Penarikan Kas TGA Besar (>= +$75B)", f"TGA naik +${tga_c - tga_p:.1f}B ke ${tga_c:.1f}B")
        elif (tga_c - tga_p) <= -75.0 and (date(2027, 2, 1) <= today_utc <= date(2027, 3, 31)):
            add_alert("TIER-2", "M1", "Pengurasan Kas TGA Debt Ceiling (<= -$75B)", f"TGA turun -${abs(tga_c - tga_p):.1f}B ke ${tga_c:.1f}B (Extraordinary Measures / Ilusi Likuiditas)")

    rrp_c, rrp_p = get_last_two(df_raw, ["rrpontsyd", "on_rrp", "rrp"])
    if rrp_c is not None and rrp_c <= 50.0 and rrp_p > 50.0:
        add_alert("TIER-2", "M1", "Bantalan ON RRP Menipis <= $50B", f"${rrp_p:.1f}B -> ${rrp_c:.1f}B")

    # 6. Penggunaan Darurat Fed Repo / SRF > $5B
    srf_c, srf_p = get_last_two(df_raw, ["srf", "rpontsyd", "fed_repo"])
    if srf_c is not None and srf_c > 5.0 and srf_p <= 5.0:
        add_alert("TIER-1", "M1", "Penggunaan Fasilitas Darurat Repo Fed > $5B", f"Lonjakan ke ${srf_c:.1f}B")

    # 7. Skor Simpul A, B, C bergeser >= +-1.5 poin
    for tag, kws in [("Simpul A", ["simpul_a", "score_a"]), ("Simpul B", ["simpul_b", "score_b"]), ("Simpul C", ["simpul_c", "score_c"])]:
        sc_c, sc_p = get_last_two(df_reg, kws)
        if sc_c is not None and abs(sc_c - sc_p) >= 1.5:
            add_alert("TIER-2", "M2", f"Pergeseran Tajam {tag}", f"{sc_p:+.2f} -> {sc_c:+.2f}")

    # 8. HY Credit Spread >= 4.0% atau naik >= +20 bps (0.20%)
    hy_c, hy_p = get_last_two(df_raw, ["bamlh0a0hym2", "hy_spread", "high_yield"])
    if hy_c is not None and ((hy_c >= 4.0 and hy_p < 4.0) or (hy_c - hy_p) >= 0.20):
        add_alert("TIER-2", "M2/M6", "Tekanan Spread Kredit High-Yield", f"{hy_p:.2f}% -> {hy_c:.2f}%")

    # 9. Rolling Corr 90D (Liq -> SP500) berbalik tanda atau bergeser >= 0.15
    rc_c, rc_p = get_last_two(df_ml, ["rolling_corr_90d", "corr"])
    if rc_c is not None and ((rc_c * rc_p < 0) or abs(rc_c - rc_p) >= 0.15):
        add_alert("TIER-2", "M6", "Pergeseran Korelasi 90D (Liq->SP500)", f"{rc_p:+.2f} -> {rc_c:+.2f}")

    # 10. US Labor Trigger >= 0.50% (Sahm Rule / Pengangguran)
    lb_c, lb_p = get_last_two(df_raw, ["sahm", "labor_trigger", "unrate"])
    if lb_c is not None and lb_c >= 0.50 and lb_p < 0.50:
        add_alert("TIER-1", "M3", "US Labor Trigger Tembus >= 0.50%", f"{lb_p:.2f}% -> {lb_c:.2f}%")

    # 11. Pergeseran Probabilitas Forecast M3 >= 7.5%
    prob_col = find_col(df_fc, ["bullish_or_up_prob_pct", "prob"])
    tgt_col = find_col(df_fc, ["target_node", "metric"])
    if prob_col and tgt_col and len(df_fc) >= 6:
        for i in range(min(3, len(df_fc))):
            p_now = float(df_fc[prob_col].iloc[-3 + i])
            p_old = float(df_fc[prob_col].iloc[-6 + i])
            if abs(p_now - p_old) >= 7.5:
                lbl = str(df_fc[tgt_col].iloc[-3 + i])
                add_alert("TIER-2", "M3", f"Lonjakan Probabilitas {lbl}", f"{p_old:.1f}% -> {p_now:.1f}%")

    # 12. USD/IDR bergerak >= +-1.0% (TIER-1) atau >= +-0.75% (TIER-3)
    idr_c, idr_p = get_last_two(df_id, ["usd_idr"])
    if idr_c is not None and idr_p > 0:
        pct_chg = ((idr_c - idr_p) / idr_p) * 100.0
        if abs(pct_chg) >= 1.0:
            add_alert("TIER-1", "M5-ID", "Guncangan Kurs USD/IDR Ekstrem (>= 1.0%)", f"Rp {idr_p:,.0f} -> Rp {idr_c:,.0f} ({pct_chg:+.2f}%)")
        elif abs(pct_chg) >= 0.75:
            add_alert("TIER-3", "M5-ID", "Volatilitas Harian USD/IDR (>= 0.75%)", f"Rp {idr_p:,.0f} -> Rp {idr_c:,.0f} ({pct_chg:+.2f}%)")

    # 13. Foreign Flow Pressure Index (FFPI) >= 95 (TIER-1) atau >= 85 (TIER-3)
    ff_c, ff_p = get_last_two(df_id, ["foreign_flow_pressure", "ffpi"])
    if ff_c is not None:
        if ff_c >= 95.0 and ff_p < 95.0:
            add_alert("TIER-1", "M5-ID", "Outflow Asing Maksimal (FFPI >= 95)", f"{ff_p:.1f} -> {ff_c:.1f} / 100")
        elif (ff_c >= 85.0 and ff_p < 85.0) or abs(ff_c - ff_p) >= 10.0:
            add_alert("TIER-3", "M5-ID", "Tekanan Arus Asing Ekstrem (FFPI)", f"{ff_p:.1f} -> {ff_c:.1f} / 100")

    # 14. Kurva SBN 20Y-5Y keluar dari inversi (> +25 bps) saat Cadangan > 11.5% (diblokir saat Debt Ceiling Distortion)
    slp_c, slp_p = get_last_two(df_id, ["slope_20y_vs_5y"])
    if slp_c is not None and res_c is not None and not in_debt_ceiling_window:
        if slp_c > 25.0 and slp_p <= 25.0 and res_c > 11.5:
            add_alert("TIER-3", "M5-ID", "Syarat Bull Steepening & Gate SBN Terpenuhi", f"Slope 20Y-5Y: {slp_c:+.1f} bps | Cadangan: {res_c:.2f}%")

    # 15. Divergensi Retorika Sentral (M8) & Status Audit (M9)
    div_col = find_col(df_rhet, ["divergence_status"])
    if div_col and len(df_rhet) >= 2:
        d_now, d_old = str(df_rhet[div_col].iloc[-1]), str(df_rhet[div_col].iloc[-2])
        if d_now != d_old:
            add_alert("TIER-3", "M8", "Perubahan Divergensi Retorika Bank Sentral", f"{d_old} -> {d_now}")

    set_c, set_p = get_last_two(df_asum, ["settled_count"])
    if set_c is not None and set_c > set_p:
        add_alert("TIER-3", "M9", "Prediksi Baru Terealisasi (Audit Settled)", f"Settled: {int(set_p)} -> {int(set_c)}")

    has_t1 = any(a["tier"] == "TIER-1" for a in alerts)
    severity = "CRITICAL_TIER_1" if has_t1 else ("SHIFT_TIER_2_3" if alerts else "NONE")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "severity": severity,
        "alert_count": len(alerts),
        "alerts": alerts,
    }
    with open(ALERT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    if alerts:
        header = "🚨 [TIER-1 CRITICAL OVERRIDE ALERT]" if has_t1 else "⚠️ [TIER-2/3 SIGNIFICANT MARKET SHIFT]"
        lines = [header, f"Terdeteksi {len(alerts)} perubahan signifikan hari ini:"]
        for a in alerts:
            lines.append(f"• [{a['tier']} | {a['module']}] {a['title']}: {a['detail']}")
        lines.append("-" * 36)
        with open(ALERT_TXT, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    else:
        with open(ALERT_TXT, "w", encoding="utf-8") as f:
            f.write("")

    print(f"[DONE] Alert Detector | Severity: {severity} | Total Alerts: {len(alerts)}")

if __name__ == "__main__":
    run_alert_detector()
