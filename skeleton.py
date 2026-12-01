import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="PAIP Water Loss Analytics", layout="wide")

# Load cleaned dataset
@st.cache_data
def load_data():
    return pd.read_csv("PAIP_cleaned.csv")

df = load_data()

st.title("PAIP Infrastructure & Non-Revenue Water (NRW) Analytics")
st.markdown("**ESG Alignment:** Environmental Water Conservation & Utility Governance in Pahang")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Project & ESG Overview",
    "2. Exploratory Data Analysis",
    "3. Live NRW Prediction",
    "4. Model Comparison"
])

with tab1:
    st.subheader("Key Operational Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Average NRW (%)", f"{df['NRW_Peratus'].mean():.2f}%")
    col2.metric("Avg Capacity Utilization", f"{df['Penggunaan_Kapasiti_pct'].mean():.2f}%")
    col3.metric("Total Customer Accounts", f"{int(df['Akaun_Pelanggan'].sum()):,}")
    st.dataframe(df.head(), use_container_width=True)

with tab2:
    st.subheader("Interactive Data Exploration")
    # Placeholder chart — update once Data Analyst finalizes key EDA findings
    fig = px.scatter(
        df,
        x="Penggunaan_Kapasiti_pct",
        y="NRW_Peratus",
        title="Capacity Utilization (%) vs. Non-Revenue Water (%)",
        labels={"Penggunaan_Kapasiti_pct": "Capacity Utilization (%)", "NRW_Peratus": "NRW (%)"}
    )
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Predict Non-Revenue Water (NRW %)")
    with st.form("prediction_form"):
        kapasiti = st.number_input("Plant Capacity (m3/day)", value=float(df["Kapasiti_Loji_m3_hari"].median()))
        populasi = st.number_input("Population Served", value=float(df["Populasi_Dilayan"].median()))
        akaun = st.number_input("Customer Accounts", value=float(df["Akaun_Pelanggan"].median()))
        utilisasi = st.slider("Capacity Utilization (%)", 0.0, 100.0, float(df["Penggunaan_Kapasiti_pct"].median()))
        submitted = st.form_submit_button("Predict NRW")

    if submitted:
        # TODO: Replace this dummy output with model.predict(input_df) once ML Engineer finishes
        dummy_prediction = df["NRW_Peratus"].mean()
        st.info(f"Placeholder Prediction: {dummy_prediction:.2f}% (Waiting for ML Engineer's .joblib model)")

with tab4:
    st.subheader("Model Evaluation & Benchmark")
    st.write("Awaiting benchmark metrics, runtime table, and evaluation plots from the Machine Learning Engineer.")