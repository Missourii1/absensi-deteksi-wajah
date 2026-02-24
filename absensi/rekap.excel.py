import pandas as pd

df = pd.read_excel("attendance.xlsx", sheet_name="Sheet1")

rekap_harian = (
    df.groupby(["Tanggal", "Nama"])
    .size()
    .reset_index(name="Hadir")
)

df["Bulan"] = pd.to_datetime(df["Tanggal"]).dt.to_period("M").astype(str)

rekap_bulanan = (
    df.groupby(["Bulan", "Nama"])
    .size()
    .reset_index(name="Total Hadir")
)

with pd.ExcelWriter("attendance.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
    df.to_excel(writer, sheet_name="Raw_Data", index=False)
    rekap_harian.to_excel(writer, sheet_name="Rekap_Harian", index=False)
    rekap_bulanan.to_excel(writer, sheet_name="Rekap_Bulanan", index=False)

print("Rekap absensi berhasil dibuat!")
