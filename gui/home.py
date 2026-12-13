
import streamlit as st


st.title("ML Project")
st.subheader("Machine Learning")


st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Numerical")
    st.write("Numerical Data Analysis")

with col2:
    st.subheader("Image")
    st.write("Image Processing and Classification")

with col3:
    st.subheader("Text")
    st.write("Text Analysis and Sentiment Classification")
