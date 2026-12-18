import os
import glob
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Macro Plumbing Cockpit (A-B-C)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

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

st.title("🏦 Macro Plumbing & Liquidity Cockpit")
st.caption("Siklus Tertutup: Simpul A (Pipa Moneter) → Simpul B (Harga Aset) → Simpul C (Makro Riil) → Feedback Loop")

if st.button("🔄 Refresh Data Terbaru"):
    st.cache_data.clear()
    st.rerun()

df_forecast = load_csv("data/output/macro_forecast_signals.csv")
df_regime = load_csv("data/output/regime_scores_daily.csv")
df_raw = load_csv("data/output/raw_macro_series.csv")
df_backtest = load_csv("data/output/backtest_lead_lag_results.csv")

# --- BAGIAN 1: RADAR PROBABILITAS MODUL 3 ---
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

# --- BAGIAN 2: SKOR REZIM LIKUIDITAS & PLUMBING (SIMPUL A) ---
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
else:
    st.info("Data `regime_scores_daily.csv` sedang dimuat atau kosong.")

# --- BAGIAN 3: VALIDASI LEAD-LAG HISTORIS (MODUL 2) & KAMUS DATA ---
tab1, tab2, tab3 = st.tabs(["📊 Hasil Backtest Lead-Lag", "📈 Eksplorasi Seri Mentah", "📚 Kamus A-B-C"])

with tab1:
    if not df_backtest.empty:
        st.dataframe(df_backtest, use_container_width=True)
    else:
        st.write("Data backtest belum ditemukan.")

with tab2:
    if not df_raw.empty:
        num_cols = df_raw.select_dtypes(include="number").columns.tolist()
        selected_series = st.multiselect(
            "Pilih Seri Indikator:",
            num_cols,
            default=num_cols[:2] if len(num_cols) >= 2 else num_cols
        )
        if selected_series:
            d_col = df_raw.columns[0]
            fig_raw = px.line(df_raw.tail(250), x=d_col, y=selected_series, title="Pergerakan Historis Seri Terpilih")
            fig_raw.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_raw, use_container_width=True)

with tab3:
    pilihan_kamus = st.selectbox(
        "Pilih Kamus Data:",
        ["Simpul A (96 Mekanisme Pipa)", "Simpul B (24 Aset Global)", "Simpul C (24 Makro & Feedback)"]
    )
        file_map = {
        "Simpul A (96 Mekanisme Pipa)": "data/dictionary/Kamus_Data_Conks_Simpul_A_Clean.csv",
        "Simpul B (24 Aset Global)": "data/dictionary/Kamus_Data_Simpul_B_Clean.csv",
        "Simpul C (24 Makro & Feedback)": "data/dictionary/Kamus_Data_Simpul_C_Clean_25_Baris.csv",
    }

    df_dict = load_csv(file_map[pilihan_kamus])
    if not df_dict.empty:
        st.dataframe(df_dict, use_container_width=True)
    else:
        available_csvs = glob.glob("data/**/*.csv", recursive=True)
        st.warning(f"Tabel kamus tidak terbaca. File CSV yang terdeteksi di folder data: {available_csvs}")
