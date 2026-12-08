
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from image_tab import render

st.set_page_config(page_title="Banknote classifier", layout="centered")
render()
