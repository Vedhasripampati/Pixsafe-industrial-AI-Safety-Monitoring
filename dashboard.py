from pathlib import Path

import pandas as pd
import streamlit as st

st.title("PixSafe Safety Dashboard")
st.button("Refresh")

log = Path("violations.csv")
data = pd.read_csv(log) if log.exists() else pd.DataFrame()

if data.empty:
    st.info("No violations recorded yet. Run detect.py first.")
    st.stop()

st.metric("Total violations", len(data))
st.bar_chart(data["type"].value_counts())
st.dataframe(data.iloc[::-1], hide_index=True)

st.subheader("Latest snapshots")
for row in data.tail(5).iloc[::-1].itertuples():
    if Path(row.image).exists():
        st.image(row.image, caption=f"{row.time} - {row.type}")