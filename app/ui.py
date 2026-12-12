"""Small Streamlit helpers shared by the pages."""
import streamlit as st

from charts import RISK_COLOR, RISKS, ZONE_TINT
from wording import risk_label

BADGE_COLOR = {'high': 'red', 'medium': 'orange', 'low': 'green'}


def go(**params):
    """Open another page. The page is kept in the URL (?risk=high&student=380), so reload keeps it."""
    st.query_params.clear()
    st.query_params.update({k: str(v) for k, v in params.items() if v is not None})


def link_button(label, **params):
    st.button(label, on_click=go, kwargs=params, type='tertiary')


def risk_badge(level):
    st.badge(risk_label(level), color=BADGE_COLOR[level])


def plot(fig):
    st.plotly_chart(fig, config={'displayModeBar': False})


def risk_colors():
    """Colour the risk cards and buttons. Streamlit gives every element with key=... the CSS class
    st-key-<key>, so a container with key='card_high' and a button with key='open_high' get styled here."""
    css = ''
    for r in RISKS:
        text = '#1e293b' if r == 'medium' else 'white'
        css += f'''
        .st-key-card_{r} {{ background: {ZONE_TINT[r]}; border-radius: 12px; padding: 4px 20px 20px; }}
        .st-key-open_{r} button {{ background: {RISK_COLOR[r]}; color: {text}; border: none; }}
        .st-key-open_{r} button:hover {{ filter: brightness(0.92); color: {text}; }}'''
    st.html(f'<style>{css}</style>')
