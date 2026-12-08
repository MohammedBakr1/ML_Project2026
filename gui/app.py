
import streamlit as st

st.set_page_config(
    page_title="ML Project",
    layout="wide"
)

numerical_page = st.Page(
    "../part_a_numerical/gui/app.py",
    title="Numerical",
    url_path="numerical",
    default=False
)

image_page = st.Page(
    "../part_b_images/gui/app.py",
    title="Image",
    url_path="image",
    default=False
)

text_page = st.Page(
    "../part_c_text/gui/app.py",
    title="Text",
    url_path="text",
    default=False
)

home_page = st.Page(
    "home.py",
    title="Home",
    default=True
)

pages = {
    "Main": [home_page],
    "Projects": [
        numerical_page,
        image_page,
        text_page
    ]
}

navigation = st.navigation(pages)

navigation.run()
