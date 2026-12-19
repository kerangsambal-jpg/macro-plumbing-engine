import os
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
    page_title="Macro Plumbing Cockpit (A-B-C)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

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
            (datetime(y, 1, 15).date(), "Katup Pajak AS", "US Estimated Tax Payment (Penyedot TGA)"),
            (datetime(y, 4, 15).date(), "Katup Pajak AS", "US Tax Day Peak (Penyedot TGA Besar)"),
            (datetime(y, 6, 15).date(), "Katup Pajak AS", "US Corporate Tax Q2 (Penyedot TGA)"),
            (datetime(y, 9, 15).date(), "Katup Pajak AS", "US Corporate Tax Q3 (Penyedot TGA)"),
            (datetime(y, 12, 15).date(), "Katup Pajak AS", "US Corporate Tax Q4 (Penyedot TGA)"),
        )
        for d, cat, desc in tax_dates:
            events.append((d, cat, desc))
        for m in qra_months:
            events.append((datetime(y, m, 4).date(), "Katup QRA", "US Treasury Quarterly Refunding Announcement"))
        for m in range(1, 13):
            last_day = calendar.monthrange(y, m)[1]
            events.append((datetime(y, m, 15).date(), "Settlement Kupon", "Mid-Month Treasury Coupon Settlement"))
            if m in qend_months:
                events.append((datetime(y, m, last_day).date(), "G-SIB Quarter-End", f"Tutup Buku Kuartal Q{m//3} & Month-End Settlement"))
            elif m == 12:
                events.append((datetime(y, m, last_day).date(), "G-SIB Year-End", "Tutup Buku Tahunan & Year-End Settlement (Friksi Repo Tertinggi)"))
            else:
                events.append((datetime(y, m, last_day).date(), "Month-End Settlement", "Month-End Treasury Settlement & Window Dressing"))

    rows = []
    for ev_date, cat, desc in sorted(events, key=lambda x: x[0]):
        diff = (ev_date - today).days
        if 0 <= diff <= days_ahead:
            rows.append({
                "Hitung Mundur": "HARI INI" if diff == 0 else f"H-{diff}",
                "Tanggal": ev_date.strftime("%Y-%m-%d"),
                "Kategori Katup": cat,
                "Dampak Pipa Moneter": desc
            })
    return pd.DataFrame(rows)

def build_trajectory_2027(route_choice, bind_idx, deal_idx, max_rmp, base_res, base_bank_assets):
    months = (
        "Dec26", "Jan27", "Feb27", "Mar27", "Apr27", "May27",
        "Jun27", "Jul27", "Aug27", "Sep27", "Oct27", "Nov27", "Dec27"
    )
    tga_vals = []
    rmp_vals = []
    phases = []

    curr_tga = 850.0
    for i in range(len(months)):
        if i == 0:
            curr_tga = 850.0
            rmp = 5.0
            ph = "Phase 1: Q1 Squeeze"
        elif i < bind_idx:
            step = (1000.0 - 850.0) / max(1, bind_idx - 1)
            curr_tga = min(1000.0, curr_tga + step)
            rmp = round(5.0 + (max_rmp - 5.0) * (i / max(1, bind_idx - 1)), 1)
            ph = "Phase 1: Q1 Squeeze"
        elif i == bind_idx:
            curr_tga = 950.0
            rmp = round(max_rmp * 0.5, 1)
            ph = "Phase 2: Baton Pass"
        elif i < deal_idx:
            draw_steps = max(1, deal_idx - bind_idx - 1)
            drop = (950.0 - 125.0) / draw_steps
            curr_tga = max(125.0, curr_tga - drop)
            rmp = 0.0
            ph = "Phase 3: TGA Drawdown"
        else:
            reb_steps = max(1, (len(months) - 1) - deal_idx)
            prog = (i - deal_idx) / reb_steps
            curr_tga = round(350.0 + (850.0 - 350.0) * prog, 1)
            rmp = round(max_rmp * (0.5 if i == deal_idx else (1.0 if i == deal_idx + 1 else 0.93)), 1)
            ph = "Phase 4: Deal & Rebuild"

        tga_vals.append(round(curr_tga, 1))
        rmp_vals.append(rmp)
        phases.append(ph)

    cum_rmp = np.cumsum(rmp_vals)
    external_drain = 0.0
    rate_headwind = 0.0
    if "Rute B" in route_choice:
        rate_headwind = -0.85
    elif "Rute C" in route_choice:
        external_drain = -220.0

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
# ================= AKHIR BAGIAN 1 (LANJUT TEMPEL BAGIAN 2 DI BAWAH BARIS INI) =================
st.title("🏦 Macro Plumbing & Liquidity Cockpit")
st.caption("Siklus Tertutup: Simpul A (Pipa Moneter) → Simpul B (Harga Aset) → Simpul C (Makro Riil) → Feedback Loop")

if st.button("🔄 Refresh Data Terbaru"):
    st.cache_data.clear()
    st.rerun()

df_forecast = load_csv("data/output/macro_forecast_signals.csv")
df_regime = load_csv("data/output/regime_scores_daily.csv")
df_raw = load_csv("data/output/raw_macro_series.csv")
df_backtest = load_csv("data/output/backtest_lead_lag_results.csv")
df_ml = load_csv("data/output/ml_regime_states.csv")

if not df_regime.empty and "SOP_Regime" in df_regime.columns and "SOP_Action" in df_regime.columns:
    latest_sop_regime = df_regime["SOP_Regime"].dropna().iloc[-1]
    latest_sop_action = df_regime["SOP_Action"].dropna().iloc[-1]
    st.success(f"🧭 **SOP TAKTIS AKTIF — {latest_sop_regime}:** {latest_sop_action}")

st.subheader("1. Radar Probabilitas & Sinyal Kuantitatif (Modul 3)")
if not df_forecast.empty:
    st.info(f"🛡️ **Status Guardrail Pipa Moneter:** {df_forecast['plumbing_guardrail'].iloc[1]}")
    cols = st.columns(len(df_forecast))
    for idx, row in df_forecast.iterrows():
        with cols[idx]:
            st.metric(
                label=f"{row['target_node']} (+{row['horizon_weeks']}W)",
                value=f"{row['bullish_or_up_prob_pct']}%",
                delta=row["actionable_signal"]
            )
            st.caption(f"Driver: {row['primary_driver']}")
    st.caption(f"Terakhir diperbarui: {df_forecast['timestamp_utc'].iloc[0]}")
else:
    st.warning("File `macro_forecast_signals.csv` belum ditemukan di GitHub.")

st.divider()

st.subheader("2. Skor Rezim Likuiditas Harian (Simpul A)")
if not df_regime.empty:
    date_col = df_regime.columns[0]
    df_regime[date_col] = pd.to_datetime(df_regime[date_col], errors="coerce")
    score_cols = [c for c in df_regime.columns if "score" in c.lower() or "total" in c.lower()]
    if score_cols:
        fig_reg = px.line(
            df_regime.tail(180),
            x=date_col,
            y=score_cols[0],
            title="Tren Skor Rezim Likuiditas Sistemik (180 Hari Terakhir)",
            markers=True
        )
        fig_reg.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_reg.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_reg, use_container_width=True)
    with st.expander("Lihat Tabel Skor Rezim Terbaru"):
        st.dataframe(df_regime.tail(10), use_container_width=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Peta Jalan 2027 & Simulator",
    "🤖 ML & Sensor Anomali",
    "📊 Backtest Lead-Lag",
    "📉 Eksplorasi Seri",
    "📚 Kamus A-B-C",
    "🧭 Matriks SOP"
])

with tab1:
    base_res = float(df_regime["Reserves_RRP_Pct"].dropna().iloc[-1]) if (not df_regime.empty and "Reserves_RRP_Pct" in df_regime.columns) else 11.35
    base_sofr = float(df_regime["SOFR_IORB_bps"].dropna().iloc[-1]) if (not df_regime.empty and "SOFR_IORB_bps" in df_regime.columns) else 2.0
    base_bank_assets = float(df_raw["Total_Bank_Assets"].dropna().iloc[-1]) if (not df_raw.empty and "Total_Bank_Assets" in df_raw.columns) else 24000.0

    st.markdown("### 🗺️ Peta Jalan Skenario Makro 2027–2028 (3 Cabang Strategis)")
    route_choice = st.selectbox("Pilih Cabang Rute Peta Jalan:", [
        "Rute A (Base Case): Debt Ceiling & Endogenous Fed RMP",
        "Rute B (Reflation Trap): Second-Wave Inflation & Yield Spike (>5.5%)",
        "Rute C (Global Friction): Offshore Dollar Squeeze & Foreign UST Selling"
    ])

    sc1, sc2, sc3 = st.columns(3)
    month_labels = ("Dec26", "Jan27", "Feb27", "Mar27", "Apr27", "May27", "Jun27", "Jul27", "Aug27", "Sep27", "Oct27", "Nov27", "Dec27")
    with sc1:
        bind_month = st.selectbox("Bulan Plafon Utang Mengikat:", month_labels[2:7], index=2)
    with sc2:
        deal_month = st.selectbox("Bulan Kesepakatan Kongres:", month_labels[8:12], index=2)
    with sc3:
        max_rmp = st.slider("Puncak Injeksi Fed RMP ($B/bln):", 20, 60, 40, step=5)

    bind_idx = month_labels.index(bind_month)
    deal_idx = month_labels.index(deal_month)
    df_traj = build_trajectory_2027(route_choice, bind_idx, deal_idx, max_rmp, base_res, base_bank_assets)

    fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
    fig_dual.add_trace(
        go.Bar(x=df_traj["Bulan"], y=df_traj["Fed_RMP_B"], name="Fed RMP ($B/bln, Kiri)", marker_color="#1f2937"),
        secondary_y=False
    )
    fig_dual.add_trace(
        go.Scatter(
            x=df_traj["Bulan"], y=df_traj["TGA_Balance_B"], name="Est. Saldo TGA ($B, Kanan)",
            mode="lines+markers", line=dict(color="#dc2626", width=3, dash="dash")
        ),
        secondary_y=True
    )
    fig_dual.update_layout(
        title=f"Simulasi Dual-Axis ({route_choice.split(':')[0]}): Fed RMP vs. Kas TGA",
        height=390,
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig_dual.update_yaxes(title_text="Fed RMP ($B/bulan)", secondary_y=False, range=[0, max_rmp + 10])
    fig_dual.update_yaxes(title_text="Saldo TGA ($B)", secondary_y=True, range=[0, 1150])
    st.plotly_chart(fig_dual, use_container_width=True)

    fig_sp_traj = px.line(
        df_traj, x="Bulan", y="Proj_SP500_Bull_Pct", color="Fase", markers=True,
        title="Implikasi Lintasan ke Probabilitas Bullish S&P 500 (%) Sepanjang 2027"
    )
    fig_sp_traj.add_hline(y=50, line_dash="dash", line_color="gray")
    fig_sp_traj.update_layout(height=310, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_sp_traj, use_container_width=True)

    with st.expander("Lihat Tabel Proyeksi Bulanan (Dec 2026 – Dec 2027)"):
        st.dataframe(df_traj, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### 🗓️ Radar Katup Likuiditas AS (35 Hari ke Depan)")
    df_cal = get_calendar_table(days_ahead=35)
    if not df_cal.empty:
        st.dataframe(df_cal, use_container_width=True, hide_index=True)

    st.markdown("### 🧪 Simulator What-If Guncangan Seketika (Single-Step Shock)")
    c1, c2 = st.columns(2)
    with c1:
        delta_tga = st.slider("Perubahan Saldo TGA ($ Miliar)", -400, 400, 0, step=10)
        delta_sofr = st.slider("Lonjakan Spread SOFR-IORB (bps)", -5.0, 20.0, 0.0, step=0.5)
    with c2:
        delta_dxy_z = st.slider("Guncangan DXY (Z-Score)", -2.0, 2.0, 0.0, step=0.1)
        delta_hy_z = st.slider("Guncangan HY Credit Spread (Z-Score)", -1.5, 2.5, 0.0, step=0.1)

    sim_buffer = base_res - ((delta_tga / base_bank_assets) * 100.0)
    sim_sofr = base_sofr + delta_sofr
    sim_z_liq = 1.83 - (delta_tga / 150.0)
    sim_z_dxy = 1.29 + delta_dxy_z
    veto_plumb = -1.5 if sim_buffer <= 11.0 else (-0.5 if sim_buffer <= 11.8 else 0.2)
    veto_cred = -0.8 if (0.5 + delta_hy_z) >= 1.5 else 0.0
    sim_sp500 = round(safe_sigmoid((0.48 * sim_z_liq) - (0.32 * sim_z_dxy) + veto_plumb + veto_cred - 0.15) * 100.0, 1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Simulasi Cadangan Bank", f"{sim_buffer:.2f}%", f"{sim_buffer - base_res:+.2f}%")
    m2.metric("Simulasi SOFR-IORB", f"{sim_sofr:+.1f} bps", f"{delta_sofr:+.1f} bps", delta_color="inverse")
    m3.metric("Simulasi Prob. S&P 500", f"{sim_sp500}%", "BULLISH" if sim_sp500 >= 55 else "DEFENSIVE")
# ================= AKHIR BAGIAN 2 (LANJUT TEMPEL BAGIAN 3 DI BAWAH BARIS INI) =================
with tab2:
    st.markdown("### 🤖 Deteksi Mutasi Rezim Laten & Sensor Anomali Struktural")
    if not df_ml.empty:
        if "Anomaly_Alert" in df_ml.columns:
            anom_msg = str(df_ml["Anomaly_Alert"].iloc[-1])
            if "ANOMALI" in anom_msg:
                st.error(f"🚨 **SENSOR DARK MATTER:** {anom_msg}")
            elif "WASPADA" in anom_msg:
                st.warning(f"⚠️ **SENSOR DARK MATTER:** {anom_msg}")
            else:
                st.success(f"✅ **SENSOR DARK MATTER:** {anom_msg}")

        c_ml1, c_ml2, c_ml3 = st.columns(3)
        c_ml1.metric("Klaster ML Hari Ini", df_ml["ML_Regime_Label"].iloc[-1].split(":")[0], f"Confidence: {df_ml['ML_Confidence_Pct'].iloc[-1]}%")
        c_ml2.metric("Peluang Rezim Stres Laten", f"{df_ml['ML_Stress_Regime_Prob_Pct'].iloc[-1]}%", "Waspada jika > 60%")
        if "Rolling_Corr_90d" in df_ml.columns:
            c_ml3.metric("Korelasi Bergulir 90D (Liq->SP500)", f"{df_ml['Rolling_Corr_90d'].iloc[-1]:+.2f}", f"Residual Z: {df_ml['Structural_Residual_Z'].iloc[-1]:+.2f}")

        d_ml_col = df_ml.columns[0]
        df_ml[d_ml_col] = pd.to_datetime(df_ml[d_ml_col], errors="coerce")
        fig_ml = px.area(
            df_ml.tail(250), x=d_ml_col, y="ML_Stress_Regime_Prob_Pct",
            title="Evolusi Probabilitas Rezim Stres Laten (250 Hari Bursa Terakhir)"
        )
        fig_ml.add_hline(y=60, line_dash="dash", line_color="red")
        fig_ml.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_ml, use_container_width=True)
        st.dataframe(df_ml.tail(10), use_container_width=True)

with tab3:
    if not df_backtest.empty:
        st.dataframe(df_backtest, use_container_width=True)

with tab4:
    if not df_raw.empty:
        num_cols = df_raw.select_dtypes(include="number").columns.tolist()
        selected_series = st.multiselect("Pilih Seri Indikator:", num_cols, default=num_cols[:2] if len(num_cols) >= 2 else num_cols)
        if selected_series:
            fig_raw = px.line(df_raw.tail(250), x=df_raw.columns[0], y=selected_series, title="Pergerakan Historis Seri Terpilih")
            fig_raw.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_raw, use_container_width=True)

with tab5:
    pilihan_kamus = st.selectbox("Pilih Kamus Data:", ["Simpul A (96 Mekanisme Pipa)", "Simpul B (24 Aset Global)", "Simpul C (24 Makro & Feedback)"])
    file_map = {
        "Simpul A (96 Mekanisme Pipa)": "data/dictionary/Kamus_Data_Conks_Simpul_A_Clean.csv",
        "Simpul B (24 Aset Global)": "data/dictionary/Kamus_Data_Simpul_B_Clean.csv",
        "Simpul C (24 Makro & Feedback)": "data/dictionary/Kamus_Data_Simpul_C_Clean_25_Baris.csv",
    }
    df_dict = load_csv(file_map[pilihan_kamus])
    if not df_dict.empty:
        st.dataframe(df_dict, use_container_width=True)

with tab6:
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
    st.dataframe(sop_table, use_container_width=True)
# ==============================================================================
# MODUL 8: CENTRAL BANK RHETORIC & PLUMBING DIVERGENCE MONITOR
# ==============================================================================
st.markdown("---")
st.header("🎙️ Modul 8: AI Central Bank Rhetoric & Liquidity Plumbing")

rhetoric_summary_path = "data/output/rhetoric_signals.csv"
rhetoric_detail_path = "data/output/rhetoric_headlines_latest.csv"

if os.path.exists(rhetoric_summary_path):
    df_rhet = pd.read_csv(rhetoric_summary_path)
    if not df_rhet.empty:
        latest_rhet = df_rhet.iloc[-1]

        col_r1, col_r2, col_r3, col_r4 = st.columns(4)
        with col_r1:
            st.metric(
                label="Skor Retorika Global",
                value=f"{latest_rhet['Weighted_Rhetoric_Score']:+.2f}",
                help="Rentang -100 (Sangat Dovish / Inject) hingga +100 (Sangat Hawkish / Drain)"
            )
        with col_r2:
            st.metric(
                label="Ref. Skor Simpul A",
                value=f"{latest_rhet['Simpul_A_Reference']:+.3f}",
                help="Realitas likuiditas pipa moneter dari Modul 1"
            )
        with col_r3:
            st.metric(
                label="Fed / BoJ / ECB",
                value=f"{latest_rhet['Score_FED']:+.0f} / {latest_rhet['Score_BOJ']:+.0f} / {latest_rhet['Score_ECB']:+.0f}"
            )
        with col_r4:
            st.metric(
                label="US Treasury / BI",
                value=f"{latest_rhet['Score_UST']:+.0f} / {latest_rhet['Score_BI']:+.0f}"
            )

        st.info(f"**⚖️ Status Divergensi:** {latest_rhet['Divergence_Status']}  \n**🧠 Catatan Analisis:** {latest_rhet['AI_Summary']}")

        # Grafik Perbandingan Skor Per Institusi
        inst_df = pd.DataFrame({
            "Institusi": ["Federal Reserve (40%)", "Bank of Japan (20%)", "ECB (15%)", "US Treasury (15%)", "Bank Indonesia (10%)"],
            "Skor": [
                latest_rhet["Score_FED"],
                latest_rhet["Score_BOJ"],
                latest_rhet["Score_ECB"],
                latest_rhet["Score_UST"],
                latest_rhet["Score_BI"],
            ]
        })
        st.bar_chart(inst_df.set_index("Institusi"))

        # Tabel Rilis & Skor Leksikal Terbaru
        if os.path.exists(rhetoric_detail_path):
            df_det = pd.read_csv(rhetoric_detail_path)
            if not df_det.empty:
                st.subheader("📰 Rilis Kebijakan & Fiskal Terbaru yang Terdeteksi")
                st.dataframe(df_det[["Date", "Source_Name", "Title", "Item_Score", "Matched_Terms"]], use_container_width=True)
            else:
                st.caption("Belum ada rilis moneter/fiskal baru yang masuk filter pada siklus tarikan terakhir.")
else:
    st.warning("Data Modul 8 (`rhetoric_signals.csv`) belum tersedia. Jalankan workflow GitHub Actions terlebih dahulu.")
# ==============================================================================
# MODUL 5: INDONESIA PLUMBING & ASSET MIRROR
# ==============================================================================
st.markdown("---")
st.header("🇮🇩 Modul 5: Indonesia Plumbing & Asset Mirror")

id_mirror_path = "data/output/indonesia_mirror_daily.csv"

if os.path.exists(id_mirror_path):
    df_id = pd.read_csv(id_mirror_path)
    if not df_id.empty:
        latest_id = df_id.iloc[-1]

        c_id1, c_id2, c_id3, c_id4 = st.columns(4)
        with c_id1:
            st.metric(
                label="USD/IDR Spot",
                value=f"Rp {latest_id['USD_IDR']:,.0f}",
                delta=f"{latest_id['USD_IDR_20D_Pct']:+.2f}% (20D)",
                delta_color="inverse"
            )
        with c_id2:
            st.metric(
                label="IHSG / Big 4 Banks",
                value=f"{latest_id['IHSG']:,.0f}",
                delta=f"Banks 20D: {latest_id['Big4_Banks_20D_Pct']:+.2f}%"
            )
        with c_id3:
            st.metric(
                label="Spread SBN 10Y - UST 10Y",
                value=f"{latest_id['Spread_SBN10Y_UST10Y_bps']:+.1f} bps",
                delta=f"Slope 20Y-5Y: {latest_id['Slope_20Y_vs_5Y_bps']:+.1f} bps"
            )
        with c_id4:
            st.metric(
                label="Foreign Flow Pressure Index",
                value=f"{latest_id['Foreign_Flow_Pressure_Idx']:.1f} / 100",
                help="0 = Arus Masuk Kuat (Risk-On), 100 = Tekanan Outflow Ekstrem (Defensive)"
            )

        st.warning(f"**🧭 Postur Taktis Indonesia:** {latest_id['Indonesia_Posture']}")

        col_chart, col_sim = st.columns([1.2, 1])
        with col_chart:
            st.subheader("📈 Struktur Kurva Suku Bunga & SBN Indonesia (%)")
            curve_df = pd.DataFrame({
                "Tenor": ["1. BI-Rate", "2. SRBI 12M", "3. SBN 5Y", "4. SBN 10Y", "5. SBN 20Y"],
                "Yield (%)": [
                    latest_id["BI_Rate"],
                    latest_id["SRBI_12M"],
                    latest_id["SBN_5Y"],
                    latest_id["SBN_10Y"],
                    latest_id["SBN_20Y"],
                ]
            }).set_index("Tenor")
            st.line_chart(curve_df)

        with col_sim:
            st.subheader("🎛️ What-If Simulator: Spread & FFPI")
            sim_sbn10 = st.slider("Simulasi Yield SBN 10Y (%)", 5.50, 10.50, float(latest_id["SBN_10Y"]), 0.05)
            sim_ust10 = st.slider("Simulasi Yield UST 10Y (%)", 3.00, 6.50, 4.99, 0.05)
            sim_dxy = st.slider("Simulasi Indeks DXY", 95.0, 135.0, 125.2, 0.5)

            sim_spread = round((sim_sbn10 - sim_ust10) * 100, 1)
            sim_score = 35.0 + (22.0 if sim_spread < 250 else (12.0 if sim_spread < 325 else -5.0))
            sim_score += 18.0 if sim_dxy >= 122.0 else (10.0 if sim_dxy >= 115.0 else 0.0)
            sim_score += 25.0  # Baseline stres Simpul A & ML State 4
            sim_ffpi = max(0.0, min(100.0, sim_score))

            st.metric("Simulasi Spread SBN10Y - UST10Y", f"{sim_spread:+.1f} bps")
            st.metric("Simulasi FFPI Score", f"{sim_ffpi:.1f} / 100")
else:
    st.info("Data Modul 5 (`indonesia_mirror_daily.csv`) belum tersedia. Jalankan workflow GitHub Actions terlebih dahulu.")
