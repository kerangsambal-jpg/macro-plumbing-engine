import os
import glob
import calendar
from datetime import datetime
import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px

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

    for enc in ["utf-8-sig", "utf-8", "latin1"]:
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
# ================= AKHIR BAGIAN 1 (LANJUT TEMPEL BAGIAN 2 DI BAWAH BARIS INI) =================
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
    "🤖 ML Regime (Modul 6)",
    "🧪 Simulator & Kalender (Modul 7)",
    "📊 Backtest Lead-Lag",
    "📈 Eksplorasi Seri",
    "📚 Kamus A-B-C",
    "🧭 Matriks SOP"
])

with tab1:
    st.markdown("### 🤖 Deteksi Mutasi Rezim Laten (Gaussian Mixture Model)")
    if not df_ml.empty:
        c_ml1, c_ml2, c_ml3 = st.columns(3)
        c_ml1.metric("Klaster ML Hari Ini", df_ml["ML_Regime_Label"].iloc[-1].split(":")[0], f"Confidence: {df_ml['ML_Confidence_Pct'].iloc[-1]}%")
        c_ml2.metric("Peluang Rezim Stres Laten", f"{df_ml['ML_Stress_Regime_Prob_Pct'].iloc[-1]}%", "Waspada jika > 60%")
        c_ml3.info(f"**Status Transisi:** {df_ml['ML_Regime_Shift'].iloc[-1]}")

        d_ml_col = df_ml.columns[0]
        df_ml[d_ml_col] = pd.to_datetime(df_ml[d_ml_col], errors="coerce")
        fig_ml = px.area(
            df_ml.tail(250),
            x=d_ml_col,
            y="ML_Stress_Regime_Prob_Pct",
            title="Evolusi Probabilitas Rezim Stres Laten (250 Hari Bursa Terakhir)"
        )
        fig_ml.add_hline(y=60, line_dash="dash", line_color="red")
        fig_ml.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_ml, use_container_width=True)
        st.dataframe(df_ml.tail(10), use_container_width=True)
    else:
        st.info("Data `ml_regime_states.csv` akan otomatis muncul setelah workflow harian dijalankan.")

with tab2:
    st.markdown("### 🗓️ Radar Katup Likuiditas AS (35 Hari ke Depan)")
    df_cal = get_calendar_table(days_ahead=35)
    if not df_cal.empty:
        st.dataframe(df_cal, use_container_width=True, hide_index=True)

    st.markdown("### 🧪 Simulator What-If Stress Test Pipa Moneter")
    base_res = float(df_regime["Reserves_RRP_Pct"].dropna().iloc[-1]) if (not df_regime.empty and "Reserves_RRP_Pct" in df_regime.columns) else 11.47
    base_sofr = float(df_regime["SOFR_IORB_bps"].dropna().iloc[-1]) if (not df_regime.empty and "SOFR_IORB_bps" in df_regime.columns) else 2.0
    base_bank_assets = float(df_raw["Total_Bank_Assets"].dropna().iloc[-1]) if (not df_raw.empty and "Total_Bank_Assets" in df_raw.columns) else 24000.0

    preset = st.selectbox("Pilih Preset Skenario Cepat:", [
        "Custom (Geser Manual)",
        "Skenario 1: Tutup Buku Tahun / G-SIB Year-End (TGA +$120B, SOFR +8 bps)",
        "Skenario 2: Tagihan Pajak Korporasi Besar (TGA +$250B, SOFR +4 bps)",
        "Skenario 3: Injeksi Likuiditas / Penurunan TGA (TGA -$200B, SOFR -2 bps)"
    ])

    def_tga, def_sofr, def_dxy, def_hy = 0, 0.0, 0.0, 0.0
    if "Skenario 1" in preset:
        def_tga, def_sofr, def_dxy, def_hy = 120, 8.0, 1.0, 0.6
    elif "Skenario 2" in preset:
        def_tga, def_sofr, def_dxy, def_hy = 250, 4.0, 0.8, 0.4
    elif "Skenario 3" in preset:
        def_tga, def_sofr, def_dxy, def_hy = -200, -2.0, -1.2, -0.5

    c1, c2 = st.columns(2)
    with c1:
        delta_tga = st.slider("Perubahan Saldo TGA ($ Miliar)", -400, 400, def_tga, step=10)
        delta_sofr = st.slider("Lonjakan Spread SOFR-IORB (bps)", -5.0, 20.0, float(def_sofr), step=0.5)
    with c2:
        delta_dxy_z = st.slider("Guncangan DXY (Z-Score)", -2.0, 2.0, float(def_dxy), step=0.1)
        delta_hy_z = st.slider("Guncangan HY Credit Spread (Z-Score)", -1.5, 2.5, float(def_hy), step=0.1)

    sim_buffer = base_res - ((delta_tga / base_bank_assets) * 100.0)
    sim_sofr = base_sofr + delta_sofr
    sim_z_liq = 1.83 - (delta_tga / 150.0)
    sim_z_dxy = 1.29 + delta_dxy_z

    veto_plumb = -1.5 if sim_buffer <= 11.0 else (-0.5 if sim_buffer <= 11.8 else 0.2)
    veto_cred = -0.8 if (0.5 + delta_hy_z) >= 1.5 else 0.0
    sim_sp500 = round(safe_sigmoid((0.48 * sim_z_liq) - (0.32 * sim_z_dxy) + veto_plumb + veto_cred - 0.15) * 100.0, 1)
    repo_boost = 1.8 if (sim_buffer <= 10.5 or sim_sofr >= 10.0 or (0.5 + delta_hy_z) >= 2.0) else 0.0
    sim_fed_cut = round(safe_sigmoid((-0.57 * 1.84) + (0.39 * -0.3) + repo_boost) * 100.0, 1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Simulasi Cadangan Bank", f"{sim_buffer:.2f}%", f"{sim_buffer - base_res:+.2f}%", delta_color="normal")
    m2.metric("Simulasi SOFR-IORB", f"{sim_sofr:+.1f} bps", f"{delta_sofr:+.1f} bps", delta_color="inverse")
    m3.metric("Simulasi Prob. S&P 500", f"{sim_sp500}%", "BULLISH" if sim_sp500 >= 55 else "DEFENSIVE")
    m4.metric("Simulasi Prob. Fed Cut", f"{sim_fed_cut}%", "PIVOT RESCUE" if sim_fed_cut >= 55 else "HOLD / TIGHT")

    if sim_buffer <= 11.0 or sim_sofr >= 8.0:
        st.error("🚨 **HASIL SIMULASI: PLUMBING BREAK!** Rasio cadangan tembus ambang kritis <= 11.0% atau Repo macet. Memicu intervensi darurat RMP / SRF The Fed.")
    elif sim_buffer <= 11.8:
        st.warning("⚠️ **HASIL SIMULASI: ZONA AMBER WARNING.** Penyangga cadangan tipis (11.0% - 11.8%), rentan terhadap guncangan lelang obligasi.")
    else:
        st.success("✅ **HASIL SIMULASI: ZONA AMAN.** Penyangga likuiditas sistemik kembali di atas 11.8%.")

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
        {"Rezim Sistem": "1. Liquidity Squeeze & Stagflation Lite", "Kondisi Simpul A-B-C": "A: MERAH, B: MERAH, C: HIJAU (Cadangan ~11.4%, HY > 3.8%)", "Sinyal Modul 3": "S&P 500 < 35%, Fed Cut < 30%, Core PCE > 70%", "Fokus Alokasi Aset": "Defensif & lindung nilai inflasi: kurangi leverage ekuitas, pegang kas berbunga tinggi (T-Bills/SRBI) & komoditas/emas, hindari long-duration."},
        {"Rezim Sistem": "2. Plumbing Break & Fed Rescue (RMP / Pivot)", "Kondisi Simpul A-B-C": "A: MERAH EKSTREM (Cadangan <= 11.0%, SOFR-IORB >= +8 bps), B: MERAH", "Sinyal Modul 3": "Fed Cut > 60% (Repo Veto / US Labor Trigger >= 0.50%)", "Fokus Alokasi Aset": "Akumulasi bertahap obligasi pemerintah tenor menengah-panjang (UST/SUN) dan emas menjelang injeksi likuiditas darurat RMP/SRF."},
        {"Rezim Sistem": "3. Goldilocks / Liquidity Expansion", "Kondisi Simpul A-B-C": "A: HIJAU, B: HIJAU, C: HIJAU (Cadangan > 12%, Net Liq naik)", "Sinyal Modul 3": "S&P 500 > 60%, Core PCE < 50%", "Fokus Alokasi Aset": "Risk-On penuh: perbesar alokasi pada ekuitas pertumbuhan (growth/tech), aset berisiko global, dan pasar berkembang (EM/IHSG)."},
        {"Rezim Sistem": "4. Recessionary De-leveraging", "Kondisi Simpul A-B-C": "A: KUNING/HIJAU, B: MERAH (HY > 4.5%, VIX > 25), C: MERAH (Labor >= 0.50%)", "Sinyal Modul 3": "S&P 500 < 35%, Fed Cut > 70%", "Fokus Alokasi Aset": "Keluar dari saham siklikal & obligasi korporasi berisiko; parkirkan modal pada obligasi negara kualitas tinggi & kas."}
    ])
    st.dataframe(sop_table, use_container_width=True)
