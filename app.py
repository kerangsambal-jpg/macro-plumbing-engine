from datetime import date
import os
import json
import glob
import calendar
from datetime import datetime
import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Global Liquidity & Plumbing Terminal",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Real-Time 15-Trigger Alert Banner & Toast Notification
alert_json_path = "data/output/active_alerts.json"
if os.path.exists(alert_json_path):
    try:
        with open(alert_json_path, "r", encoding="utf-8") as f:
            alert_data = json.load(f)
        if alert_data.get("alert_count", 0) > 0:
            sev = alert_data.get("severity", "")
            items = alert_data.get("alerts", [])
            summary_txt = " | ".join([f"[{a['tier']}] {a['title']} ({a['detail']})" for a in items])
            if sev == "CRITICAL_TIER_1":
                st.toast(f"🚨 CRITICAL OVERRIDE ALERT ({len(items)} pemicu)!", icon="🚨")
                st.error(f"🚨 **PERINGATAN KRITIS TERDETEKSI ({alert_data.get('timestamp_utc')}):** {summary_txt}")
            else:
                st.toast(f"⚠️ Pergeseran Signifikan ({len(items)} pemicu)!", icon="⚠️")
                st.warning(f"⚠️ **PERGESERAN SIGNIFIKAN TERDETEKSI ({alert_data.get('timestamp_utc')}):** {summary_txt}")
    except Exception:
        pass

# Compact Institutional Terminal CSS (Zero-Scroll Layout 100% Viewport)
st.markdown("""
<style>
    .block-container {
        padding-top: 3.1rem !important;
        padding-bottom: 0.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 100% !important;
    }
    h3 {
        font-size: 1.25rem !important;
        margin-top: 0 !important;
        margin-bottom: 0.15rem !important;
    }
    header[data-testid="stHeader"] {
        height: 2rem !important;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(240, 242, 246, 0.55);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 0.45rem 0.65rem !important;
        border-radius: 0.45rem;
    }
    div[data-testid="stMetricLabel"] > div {
        font-size: 0.76rem !important;
    }
    div[data-testid="stMetricValue"] > div {
        font-size: 1.25rem !important;
    }
    div[data-testid="stMetricDelta"] > div {
        font-size: 0.72rem !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        margin-bottom: 0.35rem !important;
    }
    .stTabs [data-baseweb="tab"] {
        padding-top: 0.35rem !important;
        padding-bottom: 0.35rem !important;
        font-size: 0.82rem !important;
    }
</style>
""", unsafe_allow_html=True)

def safe_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

@st.cache_data(ttl=600)
def load_csv(rel_path):
    target_path = rel_path
    if not os.path.exists(target_path):
        fname = os.path.basename(rel_path).lower()
        matches = [p for p in glob.glob("data/**/*.csv", recursive=True) if os.path.basename(p).lower() == fname]
        if matches:
            target_path = matches[0]
        else:
            return pd.DataFrame()

    for enc in ("utf-8-sig", "utf-8", "latin1"):
        try:
            df = pd.read_csv(target_path, sep=None, engine="python", encoding=enc, on_bad_lines="skip")
            if not df.empty:
                return df
        except Exception:
            continue
    return pd.DataFrame()

def get_calendar_table(days_ahead=35):
    today = datetime.utcnow().date()
    events = []
    qra_months = (2, 5, 8, 11)
    qend_months = (3, 6, 9)

    for y in (today.year, today.year + 1):
        tax_dates = (
            (datetime(y, 1, 15).date(), "Jatuh Tempo Pajak Federal AS", "Pembayaran Estimasi Pajak AS (Penarikan Kas TGA)"),
            (datetime(y, 4, 15).date(), "Jatuh Tempo Pajak Federal AS", "Puncak Hari Pajak AS (Penarikan Kas TGA Besar)"),
            (datetime(y, 6, 15).date(), "Jatuh Tempo Pajak Federal AS", "Pajak Korporasi AS Q2 (Penarikan Kas TGA)"),
            (datetime(y, 9, 15).date(), "Jatuh Tempo Pajak Federal AS", "Pajak Korporasi AS Q3 (Penarikan Kas TGA)"),
            (datetime(y, 12, 15).date(), "Jatuh Tempo Pajak Federal AS", "Pajak Korporasi AS Q4 (Penarikan Kas TGA)"),
        )
        for d, cat, desc in tax_dates:
            events.append((d, cat, desc))
        for m in qra_months:
            events.append((datetime(y, m, 1).date(), "Pengumuman QRA Kemenkeu AS", "Rilis Jadwal Lelang Obligasi Treasury (Quarterly Refunding)"))
        for m in range(1, 13):
            last_day = calendar.monthrange(y, m)[1]
            events.append((datetime(y, m, 15).date(), "Settlement Kupon Obligasi", "Penyelesaian Kupon UST Pertengahan Bulan"))
            if m == 12:
                events.append((datetime(y, m, last_day).date(), "Penutupan Neraca G-SIB Akhir Tahun", "Rekonsiliasi Akhir Tahun & Settlement (Risiko Repo Puncak)"))
            elif m in qend_months:
                events.append((datetime(y, m, last_day).date(), "Penutupan Neraca G-SIB Kuartalan", f"Tutup Buku Kuartal Q{m//3} & Month-End Settlement"))
            else:
                events.append((datetime(y, m, last_day).date(), "Settlement Akhir Bulan", "Month-End Treasury Settlement & Window Dressing"))

    rows = []
    norm_events = []
    for ev in events:
        if isinstance(ev, (tuple, list)) and len(ev) >= 3:
            dt_val = ev[0].date() if hasattr(ev[0], "date") and callable(ev[0].date) else pd.to_datetime(ev[0]).date()
            norm_events.append((dt_val, ev[1], ev[2]))

    for ev_date, cat, desc in sorted(norm_events, key=lambda x: x[0]):
        diff = (ev_date - today).days
        if 0 <= diff <= days_ahead:
            rows.append({
                "Hitung Mundur": "HARI INI" if diff == 0 else f"H-{diff}",
                "Tanggal": ev_date.strftime("%Y-%m-%d"),
                "Jenis Pemicu": cat,
                "Implikasi Likuiditas": desc
            })
    return pd.DataFrame(rows)

def build_trajectory_2027(route_choice, bind_idx, deal_idx, max_rmp, base_res, base_bank_assets):
    months = (
        "Dec26", "Jan27", "Feb27", "Mar27", "Apr27", "May27",
        "Jun27", "Jul27", "Aug27", "Sep27", "Oct27", "Nov27", "Dec27"
    )
    tga_vals, rmp_vals, phases = [], [], []
    curr_tga = 850.0
    for i in range(len(months)):
        if i == 0:
            curr_tga, rmp, ph = 850.0, 5.0, "Tahap 1: Tekanan Q1"
        elif i < bind_idx:
            step = (1000.0 - 850.0) / max(1, bind_idx - 1)
            curr_tga = min(1000.0, curr_tga + step)
            rmp = round(5.0 + (max_rmp - 5.0) * (i / max(1, bind_idx - 1)), 1)
            ph = "Tahap 1: Tekanan Q1"
        elif i == bind_idx:
            curr_tga, rmp, ph = 950.0, round(max_rmp * 0.5, 1), "Tahap 2: Estafet Likuiditas"
        elif i < deal_idx:
            draw_steps = max(1, deal_idx - bind_idx - 1)
            drop = (950.0 - 125.0) / draw_steps
            curr_tga = max(125.0, curr_tga - drop)
            rmp, ph = 0.0, "Tahap 3: Penarikan TGA"
        else:
            reb_steps = max(1, (len(months) - 1) - deal_idx)
            prog = (i - deal_idx) / reb_steps
            curr_tga = round(350.0 + (850.0 - 350.0) * prog, 1)
            rmp = round(max_rmp * (0.5 if i == deal_idx else (1.0 if i == deal_idx + 1 else 0.93)), 1)
            ph = "Tahap 4: Kesepakatan & Pemulihan"

        tga_vals.append(round(curr_tga, 1))
        rmp_vals.append(rmp)
        phases.append(ph)

    cum_rmp = np.cumsum(rmp_vals)
    external_drain = -220.0 if "Rute C" in route_choice else 0.0
    rate_headwind = -0.85 if "Rute B" in route_choice else 0.0

    net_liq_delta = (850.0 - np.array(tga_vals)) + cum_rmp + external_drain
    sim_buffers = base_res + ((net_liq_delta / base_bank_assets) * 100.0)

    sp500_probs = []
    for idx_m, d_liq in enumerate(net_liq_delta):
        z_liq_proj = 1.0 + (d_liq / 280.0)
        veto = -1.2 if sim_buffers[idx_m] <= 11.0 else (-0.4 if sim_buffers[idx_m] <= 11.8 else 0.2)
        p_bull = round(safe_sigmoid((0.48 * z_liq_proj) + veto + rate_headwind - 0.1) * 100.0, 1)
        sp500_probs.append(p_bull)

    return pd.DataFrame({
        "Bulan": months,
        "Fase": phases,
        "TGA_Balance_B": tga_vals,
        "Fed_RMP_B": rmp_vals,
        "Net_Liq_Impulse_B": np.round(net_liq_delta, 1),
        "Proj_Buffer_Pct": np.round(sim_buffers, 2),
        "Proj_SP500_Bull_Pct": sp500_probs
    })

df_forecast = load_csv("data/output/macro_forecast_signals.csv")
df_regime = load_csv("data/output/regime_scores_daily.csv")
df_raw = load_csv("data/output/raw_macro_series.csv")
df_backtest = load_csv("data/output/backtest_lead_lag_results.csv")
df_ml = load_csv("data/output/ml_regime_states.csv")
df_id = load_csv("data/output/indonesia_mirror_daily.csv")
df_rhet = load_csv("data/output/rhetoric_signals.csv")
df_det = load_csv("data/output/rhetoric_headlines_latest.csv")
df_asum = load_csv("data/output/prediction_audit_summary.csv")
df_led = load_csv("data/output/prediction_audit_ledger.csv")

# ==============================================================================
# BARIS 1: TOP COMMAND BAR (JUDUL + SOP AKTIF + TOMBOL SYNC)
# ==============================================================================
h_col1, h_col2, h_col3 = st.columns([2.2, 4.8, 1.0])
with h_col1:
    st.markdown("### 🏦 Global Liquidity & Plumbing Terminal")
    st.caption("Siklus Transmisi Makro: Likuiditas (A) → Valuasi (B) → Ekonomi Riil (C) → Efek Balik")

with h_col2:
    if not df_regime.empty and "SOP_Regime" in df_regime.columns and "SOP_Action" in df_regime.columns:
        latest_sop_regime = str(df_regime["SOP_Regime"].dropna().iloc[-1])
        if "1B" in latest_sop_regime or "SHOCK" in latest_sop_regime.upper():
            st.error("🧭 **Mode Proteksi Aktif — Kondisi 1B (Radar Tekanan Likuiditas):** Pangkas eksposur saham berisiko & aset siklikal; alihkan ke instrumen pasar uang (T-Bills/SRBI) & emas; waspadai ketatnya repo tutup buku.")
        else:
            latest_sop_action = df_regime["SOP_Action"].dropna().iloc[-1]
            st.success(f"🧭 **Mode Operasi Aktif — {latest_sop_regime}:** {latest_sop_action}")

with h_col3:
    st.write("")
    if st.button("🔄 Sinkronisasi Data Terkini", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# ==============================================================================
# BARIS 2: SPLIT-GRID 2 KOLOM (KIRI: PELUANG M3 | KANAN: TREN SIMPUL A 180D)
# ==============================================================================
top_left, top_right = st.columns([1.15, 1.0])

with top_left:
    st.markdown("**1. Proyeksi Peluang & Sinyal Kuantitatif (M3)**")
    if not df_forecast.empty:
        raw_guard = str(df_forecast["plumbing_guardrail"].iloc[1]) if len(df_forecast) > 1 else str(df_forecast["plumbing_guardrail"].iloc[0])
        guard_text = "WASPADA — Bantalan Cadangan Menipis (11%–12%); Tekanan Repo Cenderung Menanjak" if ("WASPADA" in raw_guard.upper() or "11" in raw_guard) else raw_guard
        st.warning(f"🛡️ **Batas Pantau Likuiditas:** {guard_text}")

        metric_label_map = {
            0: "Transmisi B: Peluang S&P 500 Naik (+16W)",
            1: "Simpul C->A: Fed Rate Cut / Pivot (+19W)",
            2: "Simpul C: Core PCE / Inflasi (+16W)"
        }
        m_cols = st.columns(len(df_forecast))
        for idx, row in df_forecast.iterrows():
            with m_cols[idx]:
                custom_lbl = metric_label_map.get(idx, f"{row['target_node']} (+{row['horizon_weeks']}W)")
                st.metric(
                    label=custom_lbl,
                    value=f"{row['bullish_or_up_prob_pct']}%",
                    delta=row["actionable_signal"]
                )
                driver_txt = str(row["primary_driver"]).replace("Net Liquidity", "Net Fed Liq").replace("Driver:", "").strip()
                st.caption(f"Faktor Utama: {driver_txt}")
        st.caption(f"Update Terakhir: {df_forecast['timestamp_utc'].iloc[0]}")
    else:
        st.warning("Data proyeksi M3 belum tersedia.")

with top_right:
    st.markdown("**2. Skor Kondisi Likuiditas (Simpul A — 180D)**")
    if not df_regime.empty:
        date_col = df_regime.columns[0]
        df_regime[date_col] = pd.to_datetime(df_regime[date_col], errors="coerce")
        score_cols = [c for c in df_regime.columns if "score" in c.lower() or "total" in c.lower()]
        if score_cols:
            fig_reg = px.line(
                df_regime.tail(180),
                x=date_col,
                y=score_cols[0],
                markers=True
            )
            fig_reg.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_reg.update_layout(
                height=195,
                margin=dict(l=5, r=5, t=10, b=5),
                xaxis_title=None,
                yaxis_title="Skor Fase"
            )
            st.plotly_chart(fig_reg, use_container_width=True)
# ==============================================================================
# BARIS 3: 9 TAB NAVIGASI UTAMA (COMPACT WORKSPACE)
# ==============================================================================
from datetime import date

def check_debt_limit_window(ref_date=None):
    today = ref_date or date.today()
    warn_start = date(2027, 2, 4)   # H-14 Peringatan Dini
    hit_start  = date(2027, 2, 18)  # Awal Limit Hit Window
    hit_end    = date(2027, 3, 15)  # Akhir Limit Hit Window

    if hit_start <= today <= hit_end:
        return "🔴 AKTIF: DEBT_LIMIT_HIT_WINDOW ($41.10T) — Mode Extraordinary Measures (Ilusi Likuiditas TGA)."
    elif warn_start <= today < hit_start:
        days_left = (hit_start - today).days
        return f"🟡 H-{days_left}: Mendekati DEBT_LIMIT_HIT_WINDOW (18 Feb – 15 Mar 2027)."
    return None

debt_alert_msg = check_debt_limit_window()
if debt_alert_msg:
    st.warning(debt_alert_msg)

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "📈 Skenario 2027 & Simulator",
    "🇮🇩 Transmisi Indonesia (M5)",
    "🎙️ Komunikasi Bank Sentral (M8)",
    "🎯 Evaluasi Akurasi (M9)",
    "🤖 Pola Pasar & Anomali",
    "📊 Backtest Lead-Lag",
    "📉 Eksplorasi Seri",
    "📚 Kamus A-B-C",
    "🧭 Matriks Aturan Taktis"
])

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "📈 Skenario 2027 & Simulator",
    "🇮🇩 Transmisi Indonesia (M5)",
    "🎙️ Komunikasi Bank Sentral (M8)",
    "🎯 Evaluasi Akurasi (M9)",
    "🤖 Pola Pasar & Anomali",
    "📊 Backtest Lead-Lag",
    "📉 Eksplorasi Seri",
    "📚 Kamus A-B-C",
    "🧭 Matriks Aturan Taktis"
])

with tab1:
    base_res = float(df_regime["Reserves_RRP_Pct"].dropna().iloc[-1]) if (not df_regime.empty and "Reserves_RRP_Pct" in df_regime.columns) else 11.35
    base_sofr = float(df_regime["SOFR_IORB_bps"].dropna().iloc[-1]) if (not df_regime.empty and "SOFR_IORB_bps" in df_regime.columns) else 2.0
    base_bank_assets = float(df_raw["Total_Bank_Assets"].dropna().iloc[-1]) if (not df_raw.empty and "Total_Bank_Assets" in df_raw.columns) else 24000.0

    t1_left, t1_right = st.columns([1.35, 1.0])
    with t1_left:
        st.markdown("**🗺️ Peta Skenario Makro 2027–2028 (3 Rute Strategis)**")
        c_rt1, c_rt2, c_rt3, c_rt4 = st.columns([2.2, 1.0, 1.0, 1.1])
        month_labels = ("Dec26", "Jan27", "Feb27", "Mar27", "Apr27", "May27", "Jun27", "Jul27", "Aug27", "Sep27", "Oct27", "Nov27", "Dec27")
        with c_rt1:
            route_choice = st.selectbox("Pilih Rute Skenario:", [
                "Rute A (Base Case): Debt Ceiling & Endogenous Fed RMP",
                "Rute B (Reflation Trap): Second-Wave Inflation & Yield Spike (>5.5%)",
                "Rute C (Global Friction): Offshore Dollar Squeeze & Foreign UST Selling"
            ])
        with c_rt2:
            bind_month = st.selectbox("Plafon Utang:", month_labels[2:7], index=2)
        with c_rt3:
            deal_month = st.selectbox("Kesepakatan:", month_labels[8:12], index=2)
        with c_rt4:
            max_rmp = st.slider("Puncak RMP ($B):", 20, 60, 40, step=5)

        df_traj = build_trajectory_2027(route_choice, month_labels.index(bind_month), month_labels.index(deal_month), max_rmp, base_res, base_bank_assets)

        g1, g2 = st.columns(2)
        with g1:
            fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
            fig_dual.add_trace(go.Bar(x=df_traj["Bulan"], y=df_traj["Fed_RMP_B"], name="Fed RMP ($B)", marker_color="#1f2937"), secondary_y=False)
            fig_dual.add_trace(go.Scatter(x=df_traj["Bulan"], y=df_traj["TGA_Balance_B"], name="TGA ($B)", mode="lines+markers", line=dict(color="#dc2626", width=2, dash="dash")), secondary_y=True)
            fig_dual.update_layout(title="Dual-Axis: Fed RMP vs. Kas TGA", height=225, margin=dict(l=5, r=5, t=30, b=5), legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig_dual, use_container_width=True)
        with g2:
            fig_sp_traj = px.line(df_traj, x="Bulan", y="Proj_SP500_Bull_Pct", color="Fase", markers=True, title="Proyeksi Peluang S&P 500 (%)")
            fig_sp_traj.add_hline(y=50, line_dash="dash", line_color="gray")
            fig_sp_traj.update_layout(height=225, margin=dict(l=5, r=5, t=30, b=5), showlegend=False)
            st.plotly_chart(fig_sp_traj, use_container_width=True)

    with t1_right:
        st.markdown("**🧪 Uji Sensitivitas Skenario (1-Langkah)**")
        s1, s2 = st.columns(2)
        with s1:
            delta_tga = st.slider("Perubahan Kas TGA ($B)", -400, 400, 0, step=10)
            delta_sofr = st.slider("Spread SOFR–IORB (bps)", -5.0, 20.0, 0.0, step=0.5)
        with s2:
            delta_dxy_z = st.slider("Lonjakan DXY (Z-Score)", -2.0, 2.0, 0.0, step=0.1)
            delta_hy_z = st.slider("Tekanan Spread HY (Z)", -1.5, 2.5, 0.0, step=0.1)

        sim_buffer = base_res - ((delta_tga / base_bank_assets) * 100.0)
        sim_sofr = base_sofr + delta_sofr
        sim_z_liq = 1.83 - (delta_tga / 150.0)
        sim_z_dxy = 1.29 + delta_dxy_z
        veto_plumb = -1.5 if sim_buffer <= 11.0 else (-0.5 if sim_buffer <= 11.8 else 0.2)
        veto_cred = -0.8 if (0.5 + delta_hy_z) >= 1.5 else 0.0
        sim_sp500 = round(safe_sigmoid((0.48 * sim_z_liq) - (0.32 * sim_z_dxy) + veto_plumb + veto_cred - 0.15) * 100.0, 1)

        m1, m2, m3 = st.columns(3)
        m1.metric("Est. Cadangan Bank", f"{sim_buffer:.2f}%", f"{sim_buffer - base_res:+.2f}%")
        m2.metric("Est. SOFR–IORB", f"{sim_sofr:+.1f} bps", f"{delta_sofr:+.1f}", delta_color="inverse")
        m3.metric("Est. Peluang S&P", f"{sim_sp500}%", "EKSPANSIF" if sim_sp500 >= 55 else "DEFENSIF")

        st.markdown("**🗓️ Kalender Tekanan Likuiditas AS (35 Hari)**")
        df_cal = get_calendar_table(days_ahead=35)
        if not df_cal.empty:
            st.dataframe(df_cal, height=130, use_container_width=True, hide_index=True)

with tab2:
    if not df_id.empty:
        latest_id = df_id.iloc[-1]
        c_id1, c_id2, c_id3, c_id4 = st.columns(4)
        c_id1.metric("USD/IDR Spot", f"Rp {latest_id['USD_IDR']:,.0f}", f"{latest_id['USD_IDR_20D_Pct']:+.2f}% (20D)", delta_color="inverse")
        c_id2.metric("IHSG / Big 4 Banks", f"{latest_id['IHSG']:,.0f}", f"Banks 20D: {latest_id['Big4_Banks_20D_Pct']:+.2f}%")
        c_id3.metric("Spread SBN 10Y - UST 10Y", f"{latest_id['Spread_SBN10Y_UST10Y_bps']:+.1f} bps", f"Slope 20Y-5Y: {latest_id['Slope_20Y_vs_5Y_bps']:+.1f} bps")
        c_id4.metric("Foreign Flow Pressure Index", f"{latest_id['Foreign_Flow_Pressure_Idx']:.1f} / 100")

        raw_posture = str(latest_id["Indonesia_Posture"])
        if "DEFENSIVE" in raw_posture.upper():
            st.warning("**🧭 Posisi Taktis ID:** DEFENSIVE CASH & SRBI — Proteksi Maksimal; Alokasi ke SRBI/RDPU & Emas, Hindari Durasi Panjang")
        else:
            st.warning(f"**🧭 Posisi Taktis ID:** {raw_posture}")

        col_chart, col_sim = st.columns([1.2, 1])
        with col_chart:
            curve_df = pd.DataFrame({
                "Tenor": ["1. BI-Rate", "2. SRBI 12M", "3. SBN 5Y", "4. SBN 10Y", "5. SBN 20Y"],
                "Yield (%)": [
                    latest_id["BI_Rate"],
                    latest_id["SRBI_12M"],
                    latest_id["SBN_5Y"],
                    latest_id["SBN_10Y"],
                    latest_id["SBN_20Y"],
                ]
            })
            fig_curve = px.line(curve_df, x="Tenor", y="Yield (%)", markers=True, title="Struktur Imbal Hasil Kurva & SBN ID (%)")
            fig_curve.update_layout(height=225, margin=dict(l=5, r=5, t=30, b=5))
            st.plotly_chart(fig_curve, use_container_width=True)

        with col_sim:
            st.markdown("**🎛️ Simulasi Skenario: Spread & FFPI**")
            s_c1, s_c2, s_c3 = st.columns(3)
            with s_c1:
                sim_sbn10 = st.slider("SBN 10Y (%)", 5.50, 10.50, float(latest_id["SBN_10Y"]), 0.05)
            with s_c2:
                sim_ust10 = st.slider("UST 10Y (%)", 3.00, 6.50, 4.99, 0.05)
            with s_c3:
                sim_dxy = st.slider("Indeks DXY", 95.0, 135.0, 125.2, 0.5)

            sim_spread = round((sim_sbn10 - sim_ust10) * 100, 1)
            sim_score = 35.0 + (22.0 if sim_spread < 250 else (12.0 if sim_spread < 325 else -5.0))
            sim_score += 18.0 if sim_dxy >= 122.0 else (10.0 if sim_dxy >= 115.0 else 0.0)
            sim_score += 25.0
            sim_ffpi = max(0.0, min(100.0, sim_score))

            sm1, sm2 = st.columns(2)
            sm1.metric("Simulasi Spread SBN10Y - UST10Y", f"{sim_spread:+.1f} bps")
            sm2.metric("Simulasi FFPI Score", f"{sim_ffpi:.1f} / 100")
    else:
        st.info("Data Transmisi Indonesia (`indonesia_mirror_daily.csv`) belum tersedia.")

with tab3:
    if not df_rhet.empty:
        latest_rhet = df_rhet.iloc[-1]
        col_r1, col_r2, col_r3, col_r4 = st.columns(4)
        col_r1.metric("Skor Retorika Global", f"{latest_rhet['Weighted_Rhetoric_Score']:+.2f}")
        col_r2.metric("Ref. Skor Simpul A", f"{latest_rhet['Simpul_A_Reference']:+.3f}")
        col_r3.metric("Fed / BoJ / ECB", f"{latest_rhet['Score_FED']:+.1f} / {latest_rhet['Score_BOJ']:+.1f} / {latest_rhet['Score_ECB']:+.1f}")
        col_r4.metric("US Treasury / BI", f"{latest_rhet['Score_UST']:+.1f} / {latest_rhet['Score_BI']:+.1f}")

        raw_div = str(latest_rhet["Divergence_Status"])
        div_label = "NETRAL — Menanti Katalis Kebijakan" if "NEUTRAL" in raw_div.upper() else raw_div
        raw_ai = str(latest_rhet["AI_Summary"])
        ai_label = "Analisis Deteksi Sinyal Narasi Aktif" if "Mode Leksikal" in raw_ai else raw_ai
        st.info(f"**⚖️ Divergensi Narasi:** {div_label} | **🧠 Catatan:** {ai_label}")

        r_left, r_right = st.columns([1.0, 1.3])
        with r_left:
            inst_df = pd.DataFrame({
                "Institusi": ["Fed (40%)", "BoJ (20%)", "ECB (15%)", "UST (15%)", "BI (10%)"],
                "Skor": [
                    latest_rhet["Score_FED"],
                    latest_rhet["Score_BOJ"],
                    latest_rhet["Score_ECB"],
                    latest_rhet["Score_UST"],
                    latest_rhet["Score_BI"],
                ]
            })
            fig_inst = px.bar(inst_df, x="Institusi", y="Skor", title="Skor Nada Kebijakan (-100 Dovish / +100 Hawkish)")
            fig_inst.update_layout(height=215, margin=dict(l=5, r=5, t=30, b=5))
            st.plotly_chart(fig_inst, use_container_width=True)
        with r_right:
            if not df_det.empty:
                st.dataframe(df_det[["Date", "Source_Name", "Title", "Item_Score", "Matched_Terms"]], height=215, use_container_width=True, hide_index=True)
    else:
        st.info("Data Komunikasi Bank Sentral (`rhetoric_signals.csv`) belum tersedia.")


with tab4:
    if not df_asum.empty:
        lat_a = df_asum.iloc[-1]
        ca1, ca2, ca3, ca4 = st.columns(4)
        ca1.metric("Total Prediksi Tercatat", f"{int(lat_a['Total_Predictions'])}")
        ca2.metric("Sudah Terealisasi", f"{int(lat_a['Settled_Count'])}", delta=f"Pending: {int(lat_a['Pending_Count'])}")
        ca3.metric("Overall Hit Rate", f"{lat_a['Overall_Hit_Rate_Pct']:.1f}%")
        ca4.metric("Mean Brier Score", f"{lat_a['Mean_Brier_Score']:.4f}")

        raw_health = str(lat_a["Model_Health_Status"])
        health_lbl = "PEMANASAN — Menanti Siklus 16W–19W" if "WARMING" in raw_health.upper() else raw_health
        st.success(f"**🩺 Status Kalibrasi:** {health_lbl}")

        if not df_led.empty:
            st.dataframe(df_led.tail(15).iloc[::-1], height=210, use_container_width=True, hide_index=True)
    else:
        st.info("Data Audit Prediksi (`prediction_audit_summary.csv`) belum tersedia.")

with tab5:
    if not df_ml.empty:
        if "Anomaly_Alert" in df_ml.columns:
            anom_msg = str(df_ml["Anomaly_Alert"].iloc[-1])
            if "ANOMALI" in anom_msg.upper():
                st.error(f"🚨 **DETEKTOR POLA TERSEMBUNYI:** PENYIMPANGAN KORELASI ({anom_msg.split('(')[-1] if '(' in anom_msg else anom_msg}")
            elif "WASPADA" in anom_msg.upper():
                st.warning(f"⚠️ **DETEKTOR POLA TERSEMBUNYI:** {anom_msg}")
            else:
                st.success(f"✅ **DETEKTOR POLA TERSEMBUNYI:** {anom_msg}")

        raw_lbl = str(df_ml["ML_Regime_Label"].iloc[-1]).split(":")[0]
        klaster_lbl = "KONDISI 4 (Akut)" if "4" in raw_lbl else raw_lbl
        c_ml1, c_ml2, c_ml3 = st.columns(3)
        c_ml1.metric("Klaster Model Terkini", klaster_lbl, f"Confidence: {df_ml['ML_Confidence_Pct'].iloc[-1]}%")
        c_ml2.metric("Peluang Tekanan Sistemik", f"{df_ml['ML_Stress_Regime_Prob_Pct'].iloc[-1]}%", "Waspada jika > 60%")
        if "Rolling_Corr_90d" in df_ml.columns:
            c_ml3.metric("Korelasi Bergulir 90D (Liq->SP500)", f"{df_ml['Rolling_Corr_90d'].iloc[-1]:+.2f}", f"Residual Z: {df_ml['Structural_Residual_Z'].iloc[-1]:+.2f}")

        ml_left, ml_right = st.columns([1.2, 1.0])
        with ml_left:
            d_ml_col = df_ml.columns[0]
            df_ml[d_ml_col] = pd.to_datetime(df_ml[d_ml_col], errors="coerce")
            fig_ml = px.area(df_ml.tail(250), x=d_ml_col, y="ML_Stress_Regime_Prob_Pct", title="Grafik Risiko Tekanan Likuiditas (250 Hari Bursa)")
            fig_ml.add_hline(y=60, line_dash="dash", line_color="red")
            fig_ml.update_layout(height=215, margin=dict(l=5, r=5, t=30, b=5))
            st.plotly_chart(fig_ml, use_container_width=True)
        with ml_right:
            df_ml_disp = df_ml.tail(10).copy()
            if "ML_Regime_Label" in df_ml_disp.columns:
                df_ml_disp["ML_Regime_Label"] = df_ml_disp["ML_Regime_Label"].astype(str).str.replace(
                    "STATE 4: SYSTEMIC LIQUIDITY SHOCK", "KONDISI 4: TEKANAN LIKUIDITAS SISTEMIK (Akut)", regex=False
                )
            st.dataframe(df_ml_disp, height=215, use_container_width=True)

with tab6:
    if not df_backtest.empty:
        st.dataframe(df_backtest, height=290, use_container_width=True)

with tab7:
    if not df_raw.empty:
        num_cols = df_raw.select_dtypes(include="number").columns.tolist()
        selected_series = st.multiselect("Pilih Seri Indikator:", num_cols, default=num_cols[:2] if len(num_cols) >= 2 else num_cols)
        if selected_series:
            fig_raw = px.line(df_raw.tail(250), x=df_raw.columns[0], y=selected_series, title="Pergerakan Historis Seri Terpilih")
            fig_raw.update_layout(height=240, margin=dict(l=5, r=5, t=30, b=5))
            st.plotly_chart(fig_raw, use_container_width=True)

with tab8:
    pilihan_kamus = st.selectbox("Pilih Kamus Data:", ["Simpul A (96 Mekanisme Pipa)", "Simpul B (24 Aset Global)", "Simpul C (24 Makro & Feedback)"])
    file_map = {
        "Simpul A (96 Mekanisme Pipa)": "data/dictionary/Kamus_Data_Conks_Simpul_A_Clean.csv",
        "Simpul B (24 Aset Global)": "data/dictionary/Kamus_Data_Simpul_B_Clean.csv",
        "Simpul C (24 Makro & Feedback)": "data/dictionary/Kamus_Data_Simpul_C_Clean_25_Baris.csv",
    }
    df_dict = load_csv(file_map[pilihan_kamus])
    if not df_dict.empty:
        st.dataframe(df_dict, height=250, use_container_width=True)

with tab9:
    sop_table = pd.DataFrame([
        {
            "Rezim Sistem": "1. Liquidity Squeeze & Stagflation Lite",
            "Kondisi Simpul A-B-C": "A: MERAH, B: MERAH, C: HIJAU (Cadangan ~11.4%, HY > 3.8%)",
            "Sinyal Modul 3": "S&P 500 < 35%, Fed Cut < 30%, Core PCE > 70%",
            "Fokus Alokasi Aset": "Defensif & lindung nilai inflasi: kurangi leverage ekuitas, pegang kas berbunga tinggi (T-Bills/SRBI) & komoditas/emas, hindari long-duration."
        },
        {
            "Rezim Sistem": "2. Plumbing Break & Fed Rescue (RMP / Pivot)",
            "Kondisi Simpul A-B-C": "A: MERAH EKSTREM (Cadangan <= 11.0%, SOFR-IORB >= +8 bps), B: MERAH",
            "Sinyal Modul 3": "Fed Cut > 60% (Repo Veto / US Labor Trigger >= 0.50%)",
            "Fokus Alokasi Aset": "Akumulasi bertahap obligasi pemerintah tenor menengah-panjang (UST/SUN) dan emas menjelang injeksi likuiditas darurat RMP/SRF."
        },
        {
            "Rezim Sistem": "3. Goldilocks / Liquidity Expansion",
            "Kondisi Simpul A-B-C": "A: HIJAU, B: HIJAU, C: HIJAU (Cadangan > 12%, Net Liq naik)",
            "Sinyal Modul 3": "S&P 500 > 60%, Core PCE < 50%",
            "Fokus Alokasi Aset": "Risk-On penuh: perbesar alokasi pada ekuitas pertumbuhan (growth/tech), aset berisiko global, dan pasar berkembang (EM/IHSG)."
        },
        {
            "Rezim Sistem": "4. Recessionary De-leveraging",
            "Kondisi Simpul A-B-C": "A: KUNING/HIJAU, B: MERAH (HY > 4.5%, VIX > 25), C: MERAH (Labor >= 0.50%)",
            "Sinyal Modul 3": "S&P 500 < 35%, Fed Cut > 70%",
            "Fokus Alokasi Aset": "Keluar dari saham siklikal & obligasi korporasi berisiko; parkirkan modal pada obligasi negara kualitas tinggi & kas."
        }
    ])
    st.dataframe(sop_table, height=250, use_container_width=True)
