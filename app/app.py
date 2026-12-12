"""Student Advisor app. Run from the repository root: streamlit run app/app.py"""
import streamlit as st

from core import Advisor  # import first: it makes src/ importable for wording
from wording import TEXT

st.set_page_config(page_title=TEXT['app']['title'], layout='wide')


@st.cache_resource
def advisor():
    return Advisor()


adv = advisor()
st.title(TEXT['app']['title'])
st.caption(TEXT['app']['subtitle'])
