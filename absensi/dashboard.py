import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

st.set_page_config(
    page_title="Face Attendance Expert Dashboard",
    layout="wide",
    page_icon="🧠"
)

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

df = pd.read_excel("attendance.xlsx", sheet_name="Raw_Data")
df["Tanggal"] = pd.to_datetime(df["Tanggal"])

st.title("🧠 Face Recognition Attendance System")
st.caption("Expert Level Dashboard – Real Time Analytics")

col1, col2, col3 = st.columns(3)

today = datetime.now().date()

with col1:
    st.metric("📅 Total Kehadiran", len(df))

with col2:
    st.metric("👤 Orang Unik", df["Nama"].nunique())

with col3:
    st.metric(
        "⏱ Hadir Hari Ini",
        len(df[df["Tanggal"].dt.date == today])
    )

st.divider()

st.sidebar.header("🔎 Filter Data")

nama = st.sidebar.multiselect(
    "Pilih Nama",
    options=df["Nama"].unique(),
    default=df["Nama"].unique()
)

bulan = st.sidebar.multiselect(
    "Pilih Bulan",
    options=df["Tanggal"].dt.to_period("M").astype(str).unique()
)

filtered_df = df[df["Nama"].isin(nama)]

if bulan:
    filtered_df = filtered_df[
        filtered_df["Tanggal"].dt.to_period("M").astype(str).isin(bulan)
    ]

st.subheader("📋 Data Absensi")
st.dataframe(filtered_df, width="stretch")

st.subheader("📈 Kehadiran per Hari")

daily = (
    filtered_df
    .groupby(filtered_df["Tanggal"].dt.date)
    .size()
)

fig1, ax1 = plt.subplots()
daily.plot(ax=ax1)
ax1.set_ylabel("Jumlah Hadir")
ax1.set_xlabel("Tanggal")
st.pyplot(fig1)

st.subheader("👤 Kehadiran per Orang")

per_person = filtered_df.groupby("Nama").size()

fig2, ax2 = plt.subplots()
per_person.plot(kind="bar", ax=ax2)
ax2.set_ylabel("Total Hadir")
st.pyplot(fig2)
