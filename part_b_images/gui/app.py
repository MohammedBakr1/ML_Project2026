
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from image_tab import render

try:
    st.set_page_config(page_title="Banknote classifier", layout="wide")
except st.errors.StreamlitAPIException:
    pass
render()
