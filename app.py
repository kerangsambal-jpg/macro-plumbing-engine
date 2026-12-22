import calendar
from datetime import datetime
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Macro Plumbing Engine | Institutional Terminal",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Zero-Scroll 100% Viewport CSS
st.markdown(
    """
<style>
    .block-container { padding-top: 0.6rem !important; padding-bottom: 0.2rem !important; max-width: 98% !important; }
    header[data-testid="stHeader"] { height: 2rem !important; background: transparent !important; }
    div[data-testid="stMetricValue"] { font-size: 1.25rem !important; font-weight: 700 !important; }
    div[data-testid="stMetricLabel"] { font-size: 0.78rem !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; margin-bottom: 0.3rem; }
    .stTabs [data-baseweb="tab"] { padding: 4px 10px; font-size: 0.80rem; font-weight: 600; }
    div[data-testid="stVerticalBlock"] > div { gap: 0.35rem !important; }
</style>
""",
    unsafe_allow_html=True,
)

OUTPUT_DIR = "data/output"
CONFIG_ID_JSON = "data/config/indonesia_curve.json"


@st.cache_data(ttl=600)
def load_csv(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            return df if not df.empty else pd.DataFrame()
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


@st.cache_data(ttl=600)
def load_json(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def safe_val(df, keywords, default=0.0):
    if df is None or df.empty:
        return default
    last = df.iloc[-1]
    for col in df.columns:
        low = str(col).lower()
        for kw in keywords:
            if kw.lower() in low and pd.notna(last[col]):
                try:
                    return float(last[col])
                except Exception:
                    pass
    return default


def safe_str(df, keywords, default="N/A"):
    if df is None or df.empty:
        return default
    last = df.iloc[-1]
    for col in df.columns:
        low = str(col).lower()
        for kw in keywords:
            if kw.lower() in low and pd.notna(last[col]):
                return str(last[col])
    return default


def get_liquidity_valves(years=(2026, 2027, 2028)):
    events = []
    for y in years:
        events.append((
            datetime(y, 1, 15).date(),
            "US Tax & Settlement Guard (Jan W2 Exit Gate)",
        ))
        events.append(
            (datetime(y, 4, 15).date(), "US Federal Tax Day (TGA Surge)")
        )
        events.append((datetime(y, 6, 15).date(), "Q2 Corporate Tax Valve"))
        events.append((datetime(y, 9, 15).date(), "Q3 Corporate Tax Valve"))
        events.append((
            datetime(y, 12, 15).date(),
            "Q4 Tax & YEAR_END_TURN Start (1.5x Hurdle)",
        ))
        for m in range(1, 13):
            last_day = calendar.monthrange(y, m)[1]
            if m == 12:
                tag = (
                    "YEAR_END_TURN (G-SIB Snapshot)"
                    if y < 2028
                    else "Year-End (G-SIB Yearly Avg 2028+)"
                )
                events.append((datetime(y, m, last_day).date(), tag))
            elif m in (3, 6, 9):
                events.append((
                    datetime(y, m, last_day).date(),
                    f"Q{m // 3} Quarter-End Repo Turn",
                ))
    return sorted(events, key=lambda x: x[0])


# Load seluruh output CSV & JSON dari Modul 1-9
df_raw = load_csv("raw_macro_series.csv")
df_reg = load_csv("regime_scores_daily.csv")
df_fc = load_csv("macro_forecast_signals.csv")
df_id = load_csv("indonesia_mirror_daily.csv")
df_ml = load_csv("ml_regime_states.csv")
df_rhet = load_csv("rhetoric_signals.csv")
df_ledg = load_csv("prediction_audit_ledger.csv")
df_sum = load_csv("prediction_audit_summary.csv")
cfg_id = load_json(CONFIG_ID_JSON)
# --- EKSTRAKSI METRIK UTAMA & ATURAN GOVERNANCE TERKUNCI ---
today_dt = datetime.now().date()
is_ye_turn = today_dt.month == 12 and today_dt.day >= 15 and today_dt.year <= 2027
season_tag = "YEAR_END_TURN" if is_ye_turn else "NORMAL"

res_pct = safe_val(df_reg, ["reserves_rrp", "cadangan"], 11.4)
sofr_iorb = safe_val(df_reg, ["sofr_iorb"], 2.0)
res_z = safe_val(df_ml, ["residual_z", "resz"], -0.5)
ml_state = safe_str(df_ml, ["regime_state", "kondisi", "cluster"], "Kondisi 1")

# Hard Override Governance Rule
hard_override = (res_z <= -2.0) and (res_pct <= 11.0 or sofr_iorb >= 8.0)
active_regime = (
    "KONDISI 2 (HARD OVERRIDE - PROTEKSI)"
    if hard_override
    else f"{ml_state} ({season_tag})"
)

# Gate Re-entry & Duration Lock Rule
sbn_5y = cfg_id.get("sbn_5y", safe_val(df_id, ["sbn_5y", "5y"], 6.65))
sbn_10y = cfg_id.get("sbn_10y", safe_val(df_id, ["sbn_10y", "10y"], 6.85))
sbn_20y = cfg_id.get("sbn_20y", safe_val(df_id, ["sbn_20y", "20y"], 6.95))
bull_steep_ok = (res_pct > 11.5) and ((sbn_20y - sbn_5y) > 0.25) and not is_ye_turn
duration_gate = (
    "UNLOCKED (10Y-20Y)" if bull_steep_ok else "LOCKED_2Y_5Y (T-Bills/SRBI & 2Y-5Y)"
)

# --- TOP HEADER BAR (ZERO-SCROLL) ---
h1, h2, h3, h4, h5 = st.columns([2.2, 1.2, 1.2, 1.5, 1.9])
h1.metric("Rezim Aktif (Governance)", active_regime, f"Season: {season_tag}")
h2.metric(
    "Cadangan / Bank Assets",
    f"{res_pct:.2f}%",
    "KRITIS <=11.0%" if res_pct <= 11.0 else "Aman >11.0%",
    delta_color="inverse" if res_pct <= 11.0 else "normal",
)
h3.metric(
    "SOFR - IORB",
    f"{sofr_iorb:+.1f} bps",
    "SPIKE >=+8bps" if sofr_iorb >= 8.0 else "Terkendali",
    delta_color="inverse" if sofr_iorb >= 8.0 else "normal",
)
h4.metric("Dark Matter ResZ", f"{res_z:+.2f}σ", "Trigger <= -2.0σ")
h5.metric("Re-entry & Duration Gate", duration_gate, "De-escalation: Post Jan W2")

# --- 9 TAB UTAMA ---
tabs = st.tabs([
    "1. Plumbing A-B-C",
    "2. Katup & SOP",
    "3. Forecast 16W-19W",
    "4. Peta 2027-2028",
    "5. Indonesia Mirror",
    "6. ML & Dark Matter",
    "7. What-If Sim",
    "8. Retorika Sentral",
    "9. Audit Ledger",
])

# TAB 1: PLUMBING SIMPUL A -> B -> C
with tabs[0]:
    c1, c2 = st.columns([1.1, 1.9])
    with c1:
        sa = safe_val(df_reg, ["simpul_a", "score_a"], 55.0)
        sb = safe_val(df_reg, ["simpul_b", "score_b"], 52.0)
        sc = safe_val(df_reg, ["simpul_c", "score_c"], 50.0)
        st.metric("Simpul A (Pipa Moneter)", f"{sa:.1f} / 100")
        st.metric("Simpul B (Harga Aset)", f"{sb:.1f} / 100")
        st.metric("Simpul C (Makro Riil)", f"{sc:.1f} / 100")
        st.caption(
            f"Hard Override: {'AKTIF' if hard_override else 'STANDBY'} | Hurdle: {'1.5x Stressed' if is_ye_turn else '1.0x Standard'}"
        )
    with c2:
        if not df_reg.empty and len(df_reg.columns) >= 2:
            dt_col = df_reg.columns[0]
            num_cols = [
                c
                for c in df_reg.columns[1:]
                if pd.api.types.is_numeric_dtype(df_reg[c])
            ][:3]
            fig1 = go.Figure()
            for col in num_cols:
                fig1.add_trace(
                    go.Scatter(
                        x=df_reg[dt_col].tail(90),
                        y=df_reg[col].tail(90),
                        name=col,
                        mode="lines",
                    )
                )
            fig1.update_layout(
                height=310,
                margin=dict(l=10, r=10, t=25, b=10),
                title="Dinamika Skor Simpul A-B-C (90 Hari Terakhir)",
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig1, width="stretch")
        else:
            st.info("Menunggu output `regime_scores_daily.csv` dari Modul 2.")

# TAB 2: KALENDER KATUP LIKUIDITAS & SOP TAKTIS
with tabs[1]:
    c1, c2 = st.columns([1.3, 1.7])
    with c1:
        valves = get_liquidity_valves()
        upcoming = [
            {"Tanggal": str(d), "Katup Likuiditas AS": lbl}
            for d, lbl in valves
            if d >= today_dt
        ][:8]
        st.dataframe(
            pd.DataFrame(upcoming), width="stretch", height=300, hide_index=True
        )
    with c2:
        st.markdown("**SOP Taktis & Governance Terkunci:**")
        st.markdown(
            f"""
        - **Status Saat Ini ({today_dt}):** `{season_tag}` | Hurdle Friksi: **{'30.0–48.8 bps (1.5x)' if is_ye_turn else '20.0–32.5 bps (1.0x)'}**.
        - **Hard Override Kondisi 2:** Aktif otomatis jika `ResZ <= -2.0` AND (`Cadangan <= 11.0%` atau `SOFR-IORB >= +8 bps`).
        - **De-escalation Guard:** Keluar dari Mode Proteksi hanya setelah **Januari W1–W2** (melewati katup pajak/settlement 15 Jan) terkonfirmasi pulih.
        - **Aturan Re-entry:** Bertahap hanya di **T-Bills / SRBI & SBN 2Y–5Y**. Ekstensi durasi **10Y–20Y** tetap terkunci sampai `Cadangan > 11.5%` dan kurva SBN mengalami *bull steepening* (keluar dari inversi 20Y–5Y).
        """
        )

# TAB 3: FORECASTING ENGINE (+16W & +19W)
with tabs[2]:
    p_sp = safe_val(df_fc, ["sp500", "spx"], 0.50)
    p_fed = safe_val(df_fc, ["fed", "cut"], 0.50)
    p_pce = safe_val(df_fc, ["pce"], 0.50)
    p_sp = p_sp * 100 if p_sp <= 1.0 else p_sp
    p_fed = p_fed * 100 if p_fed <= 1.0 else p_fed
    p_pce = p_pce * 100 if p_pce <= 1.0 else p_pce

    f1, f2, f3 = st.columns(3)
    f1.metric("Prob. S&P 500 Naik (+16W)", f"{p_sp:.1f}%", "Cross-Currency Scope")
    f2.metric("Prob. Fed Rate Cut (+19W)", f"{p_fed:.1f}%", "Domestic Scope")
    f3.metric("Prob. Core PCE Naik (+16W)", f"{p_pce:.1f}%", "Inflation Guardrail")

    if not df_fc.empty and len(df_fc.columns) >= 2:
        dt_col = df_fc.columns[0]
        num_cols = [
            c for c in df_fc.columns[1:] if pd.api.types.is_numeric_dtype(df_fc[c])
        ][:3]
        fig3 = go.Figure()
        for col in num_cols:
            fig3.add_trace(
                go.Scatter(
                    x=df_fc[dt_col].tail(60),
                    y=df_fc[col].tail(60),
                    name=col,
                    mode="lines",
                )
            )
        fig3.update_layout(
            height=230,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", y=1.15),
        )
        st.plotly_chart(fig3, width="stretch")

# TAB 4: PETA SKENARIO 2027-2028 (3 RUTE)
with tabs[3]:
    scen_df = pd.DataFrame([
        {
            "Rute Skenario": "Rute 1: Soft Landing & Reflasi Terkendali",
            "Pemicu Pipa": "Cadangan > 11.8%, SOFR-IORB < +3 bps, Core PCE melandai",
            "Transisi 2028+ (G-SIB Yearly Avg)": "Volatilitas Year-End Turn menyusut signifikan",
            "Alokasi Taktis": "Buka kunci SBN 10Y-20Y + Overweight Ekuitas Kualitas",
        },
        {
            "Rute 2: Plumbing Squeeze / Year-End Stress",
            "Pemicu Pipa": "Cadangan <= 11.0% atau SOFR-IORB >= +8 bps (ResZ <= -2.0)",
            "Transisi 2028+ (G-SIB Yearly Avg)": "Transisi belum aktif (2026-2027 masih snapshot desember)",
            "Alokasi Taktis": "Hard Override Kondisi 2: Parkir di T-Bills / SRBI 12M",
        },
        {
            "Rute 3: Stagflasi Fiskal & Steepener",
            "Pemicu Pipa": "Penerbitan UST tinggi + Core PCE membandel",
            "Transisi 2028+ (G-SIB Yearly Avg)": "Term premium jangka panjang tetap tinggi",
            "Alokasi Taktis": "Kunci durasi di SBN 2Y-5Y, hindari durasi panjang",
        },
    ])
    st.dataframe(scen_df, width="stretch", height=300, hide_index=True)

# TAB 5: INDONESIA MIRROR ENGINE
with tabs[4]:
    m1, m2, m3, m4 = st.columns(4)
    usdidr = safe_val(df_id, ["usdidr", "idr"], cfg_id.get("usdidr", 15850.0))
    ihsg = safe_val(df_id, ["ihsg", "jkse"], cfg_id.get("ihsg", 7250.0))
    ffpi = safe_val(df_id, ["ffpi", "pressure"], 0.0)
    spread_id_us = safe_val(df_id, ["spread"], 2.35)

    m1.metric("USD / IDR", f"Rp {usdidr:,.0f}")
    m2.metric("IHSG & Big 4 Banks", f"{ihsg:,.1f}")
    m3.metric("Spread SBN10Y - UST10Y", f"{spread_id_us:.2f}%")
    m4.metric("Foreign Flow Pressure (FFPI)", f"{ffpi:+.2f}")

    c_left, c_right = st.columns([1.4, 1.6])
    with c_left:
        bi_rate = cfg_id.get("bi_rate", 5.75)
        srbi_12m = cfg_id.get("srbi_12m", 6.45)
        curve_df = pd.DataFrame({
            "Tenor": ["BI-Rate", "SRBI 12M", "SBN 5Y", "SBN 10Y", "SBN 20Y"],
            "Yield (%)": [bi_rate, srbi_12m, sbn_5y, sbn_10y, sbn_20y],
        })
        fig5 = go.Figure(
            go.Scatter(
                x=curve_df["Tenor"],
                y=curve_df["Yield (%)"],
                mode="lines+markers+text",
                text=curve_df["Yield (%)"].astype(str),
                textposition="top center",
            )
        )
        fig5.update_layout(
            height=225,
            margin=dict(l=10, r=10, t=25, b=10),
            title="Kurva Imbal Hasil Indonesia (BI-Rate -> SBN 20Y)",
        )
        st.plotly_chart(fig5, width="stretch")
    with c_right:
        inv_gap = sbn_20y - sbn_5y
        st.markdown("**Status Kurva & Gate Durasi SBN:**")
        st.write(f"- Spread SBN 20Y - 5Y: **{inv_gap:+.2f}%** ({'Normal / Steep' if inv_gap > 0.25 else 'Flat / Inversi'})")
        st.write(f"- Status Gate SBN 10Y–20Y: **{duration_gate}**")
        st.write("- Instrumen Prioritas Saat Ini: **SRBI 12M & SBN 2Y–5Y**")

# TAB 6: GMM CLUSTERING & DARK MATTER ANOMALY SENSOR
with tabs[5]:
    c1, c2 = st.columns([1.1, 1.9])
    with c1:
        rc90 = safe_val(df_ml, ["corr", "rolling"], 0.0)
        st.metric("GMM Cluster State", ml_state)
        st.metric("Rolling Corr 90D", f"{rc90:+.2f}")
        st.metric("Residual Z-Score", f"{res_z:+.2f}σ", "Batas Kritis: -2.0σ")
        if hard_override:
            st.error("HARD OVERRIDE AKTIF -> Paksa Kondisi 2 (Proteksi).")
    with c2:
        if not df_ml.empty and len(df_ml.columns) >= 2:
            dt_col = df_ml.columns[0]
            z_col = next(
                (c for c in df_ml.columns if "z" in str(c).lower()),
                df_ml.columns[-1],
            )
            fig6 = go.Figure()
            fig6.add_trace(
                go.Scatter(
                    x=df_ml[dt_col].tail(90),
                    y=df_ml[z_col].tail(90),
                    name="Residual Z",
                    mode="lines",
                )
            )
            fig6.add_hline(y=-2.0, line_dash="dash", line_color="red")
            fig6.update_layout(
                height=295,
                margin=dict(l=10, r=10, t=25, b=10),
                title="Dark Matter Residual Z-Score (90 Hari)",
            )
            st.plotly_chart(fig6, width="stretch")
        else:
            st.info("Menunggu output `ml_regime_states.csv` dari Modul 6.")

# TAB 7: WHAT-IF STRESS & GOVERNANCE SIMULATOR
with tabs[6]:
    s1, s2, s3 = st.columns(3)
    sim_res = s1.slider("Simulasi Cadangan / Assets (%)", 9.0, 14.0, float(res_pct), 0.1)
    sim_sofr = s2.slider("Simulasi SOFR - IORB (bps)", -5.0, 25.0, float(sofr_iorb), 0.5)
    sim_resz = s3.slider("Simulasi Dark Matter ResZ (σ)", -4.0, 2.0, float(res_z), 0.1)

    sim_override = (sim_resz <= -2.0) and (sim_res <= 11.0 or sim_sofr >= 8.0)
    sim_gate = (
        "UNLOCKED (10Y-20Y)"
        if (sim_res > 11.5 and (sbn_20y - sbn_5y) > 0.25 and not is_ye_turn)
        else "LOCKED_2Y_5Y"
    )

    r1, r2 = st.columns(2)
    r1.metric(
        "Hasil Simulasi Rezim",
        "KONDISI 2 (HARD OVERRIDE)" if sim_override else "NORMAL / SESUAI CLUSTER",
    )
    r2.metric("Status Gate SBN 10Y–20Y", sim_gate)
    st.caption(
        "Catatan Governance: Keluar dari mode proteksi tetap menunggu konfirmasi pasca Januari W1–W2 (15 Jan)."
    )

# TAB 8: RETORIKA BANK SENTRAL & DIVERGENCE MONITOR
with tabs[7]:
    if not df_rhet.empty:
        st.dataframe(
            df_rhet.tail(12), width="stretch", height=305, hide_index=True
        )
    else:
        rhet_fallback = pd.DataFrame([
            {
                "Bank Sentral": "Federal Reserve (Fed)",
                "Stance": "Data-Dependent / Balance Sheet Watch",
                "Fokus Utama": "Cadangan Bank, RRP, & Core PCE",
            },
            {
                "Bank Sentral": "Bank of Japan (BoJ)",
                "Stance": "Gradual Normalization",
                "Fokus Utama": "JGB Yield & Yen Carry Unwind Risk",
            },
            {
                "Bank Sentral": "ECB",
                "Stance": "Cautious Easing",
                "Fokus Utama": "Fragmentasi & Likuiditas Eurozone",
            },
            {
                "Bank Sentral": "US Treasury (UST)",
                "Stance": "QRA Issuance & TGA Management",
                "Fokus Utama": "Pasokan T-Bills vs Kupon & Tax Dates",
            },
            {
                "Bank Sentral": "Bank Indonesia (BI)",
                "Stance": "Pro-Stability (Triple Intervention)",
                "Fokus Utama": "Stabilitas USD/IDR, SRBI, & SBN",
            },
        ])
        st.dataframe(
            rhet_fallback, width="stretch", height=250, hide_index=True
        )
        st.caption(
            "Menunggu pembaruan otomatis `rhetoric_signals.csv` dari Modul 8."
        )

# TAB 9: DUAL-LEDGER WALK-FORWARD AUDIT (MODUL 9)
with tabs[8]:
    a1, a2, a3, a4 = st.columns(4)
    hit_all = safe_val(df_sum, ["overall_hit"], 0.0)
    hit_ex_ye = safe_val(df_sum, ["ex_yearend"], 0.0)
    brier = safe_val(df_sum, ["brier"], 0.0)
    health_txt = safe_str(df_sum, ["health"], "WARMING UP")

    a1.metric("Overall Hit Rate", f"{hit_all:.1f}%")
    a2.metric("Ex-YearEnd Hit Rate", f"{hit_ex_ye:.1f}%")
    a3.metric("Mean Brier Score", f"{brier:.4f}")
    a4.metric("Model Health", health_txt[:24])

    if not df_ledg.empty:
        cols_show = [
            c
            for c in [
                "Pred_ID",
                "Seasonality_Tag",
                "Circuit_Breaker_Triggered",
                "Reentry_Gate_Status",
                "Standard_Hurdle_Bps",
                "Stressed_1_5x_Hurdle_Bps",
                "Audit_Status",
            ]
            if c in df_ledg.columns
        ]
        st.dataframe(
            df_ledg[cols_show].tail(10) if cols_show else df_ledg.tail(10),
            width="stretch",
            height=225,
            hide_index=True,
        )
    else:
        st.info(
            "Menunggu output `prediction_audit_ledger.csv` dari Modul 9."
        )

