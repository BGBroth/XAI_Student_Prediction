"""Student Advisor app. Run from the repository root: streamlit run app/app.py"""
import tomllib
from pathlib import Path

import streamlit as st

TEXT = tomllib.loads((Path(__file__).parent / 'texts.toml').read_text(encoding='utf-8'))

st.set_page_config(page_title=TEXT['app']['title'], layout='wide')
st.title(TEXT['app']['title'])
st.caption(TEXT['app']['subtitle'])
